# SPDX-License-Identifier: Apache-2.0
"""Adapt the upstream worker output transport (``vllm_omni.diffusion.ipc``) to Neuron.

- ``install`` (worker): copy each Neuron output to the host before the upstream
  BF16-to-NumPy packing. A registered shared-memory output (``allocate_shared_output``)
  goes to the engine in its own segment, with no copy. Each other large value goes into a
  new segment as in upstream, but the segment gets all of its pages before the copy. When
  ``/dev/shm`` has no room for a tensor, the tensor goes in the result message. The
  handle of a registered output sets ``borrow_on_unpack``, so the upstream unpack of the
  engine maps the segment with no copy.
- The POSIX shared-memory helpers of the LTX-2 tile decode and of the output transport.

Example::

    install()  # in the worker
"""

from __future__ import annotations

import atexit
import errno
import functools
import logging
import math
import mmap
import os
import secrets
import sys
import weakref
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)

_installed = False

#: The name prefix of the output segments of ``allocate_shared_output``. The exit hook and
#: ``remove_stale_segments`` find the output segments by this prefix.
OUTPUT_SEGMENT_PREFIX = "omni_neuron_out_"
#: The directory of the POSIX shared-memory segments on Linux.
SHM_DIR = "/dev/shm"
#: The mask that keeps each identity value in the range of int64. The tile decode broadcasts
#: these values in an int64 tensor.
_INT63 = (1 << 63) - 1
#: The flags of the actions that run one time in this process.
_ONCE = {"exit_hook": False, "inline_warning": False, "untrack_warning": False}


def _host_copy(tensor: torch.Tensor, d2h_stream: torch.Stream | None) -> torch.Tensor:
    """Copy *tensor* to host memory without changing its dtype."""
    if d2h_stream is None:
        return tensor.detach().cpu().contiguous()

    old_stream = torch.accelerator.current_stream()
    torch.accelerator.set_stream(d2h_stream)
    try:
        src = tensor.detach()
        try:
            host = torch.empty(src.shape, dtype=src.dtype, pin_memory=True)
        except (RuntimeError, NotImplementedError):
            # Pinned host memory is an accelerator capability, not a guarantee.
            # Falling back to a pageable buffer keeps the side-stream copy
            # working on a backend that cannot pin.
            host = torch.empty(src.shape, dtype=src.dtype)
        host.copy_(src, non_blocking=True)
    finally:
        torch.accelerator.set_stream(old_stream)
    d2h_stream.synchronize()
    return host


# --- POSIX shared memory --------------------------------------------------------------


def _shared_memory(name: str, create: bool, size: int = 0) -> Any:
    """Create or open the segment ``name`` with no entry in the resource tracker.

    The tracker unlinks a tracked segment when its process stops, also when another process
    still uses it. In this module, the owner of each segment unlinks it. Python 3.13 and
    later take ``track=False``. On an older Python, remove the entry that the constructor
    adds.
    """
    from multiprocessing import shared_memory

    if sys.version_info >= (3, 13):
        return shared_memory.SharedMemory(name=name, create=create, size=size, track=False)
    shm = shared_memory.SharedMemory(name=name, create=create, size=size)
    try:
        from multiprocessing import resource_tracker

        resource_tracker.unregister(shm._name, "shared_memory")
    except Exception as exc:  # noqa: BLE001 - the tracker then unlinks the segment only at exit
        if not _ONCE["untrack_warning"]:
            _ONCE["untrack_warning"] = True
            logger.warning(
                "This process could not remove the resource-tracker entry of the segment %s "
                "(%s). The tracker unlinks the segment when this process stops, and it reports "
                "the segment as leaked. Use Python 3.13 or later, which makes the segments with "
                "no tracker entry.",
                name,
                exc,
            )
    return shm


def _map(shm: Any, nbytes: int) -> mmap.mmap:
    """Map the first ``nbytes`` bytes of ``shm``, then close ``shm``.

    The caller owns the returned mapping. A tensor from ``torch.frombuffer(mapping)`` keeps
    the mapping until the tensor dies. A close of the mapping makes each such tensor point
    to unmapped memory, so do not close the mapping. ``shm.close()`` closes only the mapping
    of ``shm``.
    """
    fd = getattr(shm, "_fd", -1)
    try:
        if fd < 0:
            raise OSError(
                errno.ENOTSUP,
                "This Python does not give the file descriptor of a shared-memory segment.",
            )
        # Python 3.13 and later: keep no duplicate of the descriptor in the mapping.
        extra = {"trackfd": False} if sys.version_info >= (3, 13) else {}
        return mmap.mmap(fd, nbytes, **extra)
    finally:
        shm.close()


def _reserve_pages(shm: Any, nbytes: int) -> None:
    """Allocate all pages of the new segment ``shm`` now.

    A full ``/dev/shm`` then gives ``OSError`` (ENOSPC) here. Without this call, the
    segment is sparse. A write to a page that ``/dev/shm`` has no room for then gives a
    SIGBUS, or the process hangs.
    """
    fd = getattr(shm, "_fd", -1)
    if fd < 0:
        return
    try:
        os.posix_fallocate(fd, 0, nbytes)
    except OSError as exc:
        if exc.errno not in (errno.EOPNOTSUPP, errno.EINVAL, errno.ENOSYS):
            raise


def create_shared_segment(name: str, nbytes: int) -> mmap.mmap:
    """Create the POSIX shared-memory segment ``name`` of ``nbytes`` bytes, and map it.

    The call reserves all pages of the segment. Thus a full ``/dev/shm`` gives an
    ``OSError`` here, and not a SIGBUS at the first write. The caller owns the segment and
    must unlink it (``unlink_shared_segment``). An existing segment with the same name
    gives ``FileExistsError``.

    Example::

        mapping = create_shared_segment("omni_neuron_vae_x", 1 << 20)
        view = torch.frombuffer(mapping, dtype=torch.uint8)
    """
    shm = _shared_memory(name, create=True, size=nbytes)
    try:
        _reserve_pages(shm, nbytes)
        return _map(shm, nbytes)
    except BaseException:
        shm.close()
        unlink_shared_segment(name)
        raise


def open_shared_segment(name: str, nbytes: int) -> mmap.mmap:
    """Map the first ``nbytes`` bytes of the existing segment ``name``.

    The call does not unlink the segment.

    Example::

        view = torch.frombuffer(open_shared_segment(name, nbytes), dtype=torch.uint8)
    """
    return _map(_shared_memory(name, create=False), nbytes)


def unlink_shared_segment(name: str) -> None:
    """Remove the name of the segment ``name``. A mapping keeps its memory until it closes.

    Example::

        unlink_shared_segment("omni_neuron_vae_x")
    """
    try:
        # The call of SharedMemory.unlink, with no tracker entry to remove (see _shared_memory).
        import _posixshmem

        _posixshmem.shm_unlink("/" + name)
    except (FileNotFoundError, ImportError):
        pass


def shm_free_bytes() -> int | None:
    """Return the free bytes of ``/dev/shm``, or None if this process cannot get them.

    Example::

        free = shm_free_bytes()
    """
    try:
        st = os.statvfs(SHM_DIR)
    except OSError:
        return None
    return st.f_bavail * st.f_frsize


def shm_identity() -> tuple[int, int, int]:
    """Return the identity of ``/dev/shm`` of this process: the boot ID, the device, the inode.

    Two processes with the same identity see the same segments. Two hosts have different
    boot IDs. Each tmpfs of a host has its own device number. A value that this process
    cannot get is 0.

    Example::

        same = shm_identity() == identity_of_rank_0
    """
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as f:
            boot = int(f.read().strip().replace("-", "")[:15], 16)
    except (OSError, ValueError):
        boot = 0
    try:
        st = os.stat(SHM_DIR)
    except OSError:
        return boot, 0, 0
    return boot, st.st_dev & _INT63, st.st_ino & _INT63


@functools.lru_cache(maxsize=1)
def pid_namespace() -> int:
    """Return the inode of the PID namespace of this process, or 0 if it is not known.

    Example::

        namespace = pid_namespace()
    """
    try:
        return os.stat("/proc/self/ns/pid").st_ino & _INT63
    except OSError:
        return 0


def segment_name(prefix: str, pid: int, rest: str) -> str:
    """Return the segment name ``<prefix><PID namespace>_<pid>_<rest>``.

    ``pid`` is the process that owns the segment, or that owns the run of the segment.
    After that process stops, ``remove_stale_segments`` can remove the segment.

    Example::

        name = segment_name(OUTPUT_SEGMENT_PREFIX, os.getpid(), "1f2e3d")
    """
    return f"{prefix}{pid_namespace():x}_{pid}_{rest}"


def _process_alive(pid: int) -> bool:
    """Tell if the process ``pid`` of this PID namespace runs.

    A PID that ``os.kill`` does not accept (for example, a PID that is too large for a C
    int) counts as a process that runs. Thus the caller keeps the segment of that PID.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (OSError, OverflowError, ValueError):
        # For example PermissionError: the process runs as another user.
        return True
    return True


def remove_stale_segments(prefixes: tuple[str, ...]) -> list[str]:
    """Unlink each segment of ``segment_name`` whose process stopped, and return the names.

    A process that stops with SIGKILL cannot unlink its segments. This call finds them in
    ``/dev/shm``. It removes only a segment of this PID namespace, because a PID has a
    meaning only in its namespace. A segment of a process that runs stays. The cleanup is
    best effort. It skips a segment that it cannot remove. If this user is not root, it
    also keeps a segment of another user. The sticky ``/dev/shm`` does not let this user
    remove that segment.

    Example::

        removed = remove_stale_segments(("omni_neuron_vae_", OUTPUT_SEGMENT_PREFIX))
    """
    namespace = pid_namespace()
    if not namespace:
        return []
    try:
        names = os.listdir(SHM_DIR)
    except OSError:
        return []
    euid = os.geteuid()
    removed = []
    for name in names:
        prefix = next((p for p in prefixes if name.startswith(p)), None)
        if prefix is None:
            continue
        parts = name[len(prefix) :].split("_", 2)
        try:
            owner_namespace, pid = int(parts[0], 16), int(parts[1])
        except (IndexError, ValueError):
            continue
        if len(parts) != 3 or owner_namespace != namespace or pid <= 0 or pid == os.getpid():
            continue
        try:
            if euid != 0 and os.stat(os.path.join(SHM_DIR, name)).st_uid != euid:
                continue
            if _process_alive(pid):
                continue
            unlink_shared_segment(name)
        except OSError as exc:
            # One rank runs the cleanup alone, so an error must not stop that rank.
            logger.debug("The cleanup skips the segment %s in /dev/shm: %s", name, exc)
            continue
        removed.append(name)
    return removed


# --- Zero-copy output transport --------------------------------------------------------


@dataclass
class _SharedOutput:
    """A registered output segment that the worker did not give to the engine yet."""

    ptr: int
    nbytes: int
    mapping: weakref.ref


# The registry of the outputs. Each change to these two containers is one dict or set
# operation, which is atomic. There is no lock, because the garbage collector can call
# _release_unsent_output in any thread. It can call it also in a thread that changes the
# registry at that time. If that thread holds a lock, the callback waits for the lock, and
# the thread never continues.
#
#: The registered outputs, by segment name.
_SHARED_OUTPUTS: dict[str, _SharedOutput] = {}
#: The names of the output segments that went to the engine. The engine unlinks each
#: segment when it unpacks the output. At exit, the worker unlinks each name that is still
#: in ``/dev/shm``, as the resource tracker does for the upstream segments.
_GIVEN_OUTPUTS: set[str] = set()


def _release_unsent_output(name: str) -> None:
    """Unlink the segment of an output that died before the transport took it."""
    try:
        # The mapping is gone. Thus a new output can have the same address, but not the
        # same name.
        if _SHARED_OUTPUTS.pop(name, None) is not None:
            unlink_shared_segment(name)
    except OSError as exc:
        # The registry does not hold the name now, so the exit hook does not unlink it.
        logger.warning(
            "The worker could not unlink the output segment %s (%s). The segment keeps its "
            "memory in /dev/shm. Remove the old omni_neuron_* files from /dev/shm.",
            name,
            exc,
        )
    except Exception:  # noqa: BLE001 - this runs in a weakref callback, also at exit
        pass


def _unlink_outputs_at_exit() -> None:
    """Unlink the output segments that no other process unlinks after this process stops.

    A child of ``fork`` gets a copy of the registry. It unlinks only its own segments.
    """
    own = segment_name(OUTPUT_SEGMENT_PREFIX, os.getpid(), "")
    names = [*_SHARED_OUTPUTS.copy(), *_GIVEN_OUTPUTS.copy()]
    _SHARED_OUTPUTS.clear()
    _GIVEN_OUTPUTS.clear()
    for name in names:
        if name.startswith(own):
            unlink_shared_segment(name)


def _forget_unpacked_outputs() -> None:
    """Drop the names of the given segments that the engine unlinked."""
    for name in _GIVEN_OUTPUTS.copy():
        if not os.path.exists(os.path.join(SHM_DIR, name)):
            _GIVEN_OUTPUTS.discard(name)


def allocate_shared_output(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Return a new tensor in a new POSIX shared-memory segment, for the output transport.

    When the worker gives this tensor to ``vllm_omni.diffusion.ipc._tensor_to_shm`` (see
    ``install``), the transport gives its segment to the engine with no copy. The engine
    process unlinks the segment. A tensor that dies before the transport takes it unlinks
    its segment. At exit, this process unlinks each segment that is still there.

    Raises:
        OSError: The call cannot make the segment, for example when ``/dev/shm`` is full.
        ValueError: A dimension of ``shape`` is 0.

    Example::

        frames = allocate_shared_output((1, 121, 1088, 1920, 3), torch.uint8)
    """
    numel = math.prod(shape)
    nbytes = numel * torch.empty((), dtype=dtype).element_size()
    _forget_unpacked_outputs()
    for _ in range(8):
        name = segment_name(OUTPUT_SEGMENT_PREFIX, os.getpid(), secrets.token_hex(6))
        try:
            mapping = create_shared_segment(name, nbytes)
            break
        except FileExistsError:
            continue
    else:
        raise FileExistsError(
            errno.EEXIST, "Each new output segment name exists. Remove old segments in /dev/shm."
        )
    try:
        tensor = torch.frombuffer(mapping, dtype=dtype, count=numel).view(shape)
    except BaseException:
        unlink_shared_segment(name)
        raise
    if not _ONCE["exit_hook"]:
        _ONCE["exit_hook"] = True
        atexit.register(_unlink_outputs_at_exit)
    ref = weakref.ref(mapping, lambda _ref, n=name: _release_unsent_output(n))
    _SHARED_OUTPUTS[name] = _SharedOutput(tensor.data_ptr(), nbytes, ref)
    return tensor


def shared_output_handle(tensor: torch.Tensor) -> dict[str, Any] | None:
    """Return the upstream shared-memory handle of a registered output, with no copy.

    The handle has the keys of ``vllm_omni.diffusion.ipc._tensor_to_shm``, and
    ``borrow_on_unpack``: the upstream ``_array_from_shm`` of the engine then maps the
    segment with no copy and unlinks it at once. The call removes the registration, so the
    engine owns the segment. Each other tensor gives None.
    The tensor keeps its mapping until it dies. The worker unlinks a given segment only at
    exit, if the engine did not unpack it.

    Example::

        handle = shared_output_handle(frames)  # {"name": ..., "__tensor_shm__": True, ...}
    """
    if tensor.device.type != "cpu" or not tensor.is_contiguous():
        return None
    ptr, nbytes = tensor.data_ptr(), tensor.numel() * tensor.element_size()
    for name, entry in _SHARED_OUTPUTS.copy().items():
        # Hold the mapping, so that its address stays valid in this call.
        mapping = entry.mapping()
        if mapping is None or entry.ptr != ptr or entry.nbytes != nbytes:
            continue
        try:
            numpy_dtype = str(tensor.detach().numpy().dtype)
        except TypeError:
            return None  # NumPy has no such dtype. The upstream path converts it.
        if _SHARED_OUTPUTS.pop(name, None) is None:
            return None
        _GIVEN_OUTPUTS.add(name)
        return {
            "name": name,
            "shape": list(tensor.shape),
            "numpy_dtype": numpy_dtype,
            "nbytes": nbytes,
            "__tensor_shm__": True,
            "torch_dtype": str(tensor.dtype),
            "borrow_on_unpack": True,
        }
    return None


def _array_to_shm_reserved(array: np.ndarray) -> dict[str, Any]:
    """Copy ``array`` into a new shared-memory segment, as upstream ``_array_to_shm`` does.

    The handle and the segment are the same as in upstream, and the resource tracker owns
    the segment. The difference: the segment gets all of its pages before the copy. Thus a
    full ``/dev/shm`` gives ``OSError`` (ENOSPC). The upstream copy writes into a sparse
    segment, and a full ``/dev/shm`` then gives a SIGBUS, or the process hangs.
    """
    from multiprocessing import shared_memory

    if array.dtype.hasobject:
        raise TypeError("NumPy object arrays cannot be transferred through raw shared memory")
    array = np.ascontiguousarray(array)
    nbytes = array.nbytes
    shm = shared_memory.SharedMemory(create=True, size=nbytes)
    try:
        _reserve_pages(shm, nbytes)
        # Use only a temporary view, because shm.close() unmaps the segment.
        np.copyto(np.ndarray(array.shape, dtype=array.dtype, buffer=shm.buf[:nbytes]), array)
    except BaseException:
        shm.close()
        shm.unlink()
        raise
    handle = {
        "name": shm.name,
        "shape": list(array.shape),
        "numpy_dtype": str(array.dtype),
        "nbytes": nbytes,
    }
    shm.close()
    return handle


def install() -> None:
    """Install the host-copy adapter once before worker output packing.

    With ``VLLM_OMNI_NEURON_LTX2_ZERO_COPY_OUTPUT`` (default on), a registered output
    (``allocate_shared_output``) goes to the engine in its segment, with no copy. Each other
    large value goes through the upstream copy, into a segment that gets its pages first.
    When ``/dev/shm`` has no room for a tensor, the tensor goes in the result message. This
    is slower, but the request does not fail.

    Example::

        install()
    """
    global _installed
    if _installed:
        return

    from vllm_omni.diffusion import ipc

    from vllm_omni_neuron import envs

    original_tensor_to_shm = ipc._tensor_to_shm

    def _neuron_tensor_to_shm(
        tensor: torch.Tensor,
        d2h_stream: torch.Stream | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> dict[str, Any] | torch.Tensor:
        # Forward the other arguments unchanged. vLLM-Omni 0.32 adds ``created``, the list of
        # the segments that it removes after a failure, and ``enable_registered_shm``, which
        # applies only to CUDA tensors. A registered output is not in ``created``, because
        # this module controls the life of its segment.
        if envs.VLLM_OMNI_NEURON_LTX2_ZERO_COPY_OUTPUT:
            handle = shared_output_handle(tensor)
            if handle is not None:
                return handle
        host = _host_copy(tensor, d2h_stream)
        try:
            return original_tensor_to_shm(host, None, *args, **kwargs)
        except OSError as exc:
            if exc.errno != errno.ENOSPC:
                raise
            # The unpack of upstream passes a value that is not a handle through.
            if not _ONCE["inline_warning"]:
                _ONCE["inline_warning"] = True
                logger.warning(
                    "/dev/shm has no room for an output tensor of %d bytes (%s). The worker "
                    "sends the tensor in the result message, which is slower. Make /dev/shm "
                    "larger.",
                    host.numel() * host.element_size(),
                    exc,
                )
            return host

    ipc._tensor_to_shm = _neuron_tensor_to_shm
    ipc._array_to_shm = _array_to_shm_reserved
    _installed = True
