# Vendored NKI kernels (`vllm_omni_neuron/kernels`)

This plugin carries its NKI kernels in-tree, with one folder for each model:

```
kernels/
  kernel_choice.py     record_kernel_choice(): NKI-vs-torch decision logging (framework, not a kernel)
  nki_hop_compat.py    Lite NKI HOP patches (framework, not a kernel)
  mac_count_fix.py     double_row MAC-count correction (framework, not a kernel)
  hf_ffn.py            LTX-2 head-first FFN kernels and their torch wrappers (see "Exceptions")
  wan2_2/              nkilib/ (ring, AdaLN, qkv_cte, mlp_cte MX, neurotile), qkv_shim.py
  minimax_h3/          nkilib/: ring, AdaLN and qkv_cte, cloned from wan2_2, plus fgcc; qkv_shim.py
  flux/                nkilib/: ring and AdaLN, cloned from wan2_2; ring_attention.py,
                       gather_attention.py, group_norm.py
  flux3_action/        nkilib/: ring, AdaLN and qkv_cte, cloned from wan2_2; qkv_shim.py,
                       neighborhood_attention.py, na_tiling.py, fp8_mlp.py
  lingbot_world/       nkilib/: AdaLN and qkv_cte, cloned from wan2_2, plus fa2; qkv_shim.py
  hunyuan_video_1_5/   nkilib/: the *_hunyuan attention kernels and hunyuan_1_5/, plus the utils
                       and neurotile they import, cloned from wan2_2
  ltx2/                nkilib_ltx2/ (the NKI Library's LTX-2 attention kernels) and nkilib/ (ring,
                       cloned from wan2_2)
```

The kernel design docs are in [`docs/model-dev/kernels/`](../../docs/model-dev/kernels/index.md).

## Rules

1. **One folder per model.** A model's code takes its kernels from its own folder only.
2. **Clone a kernel that several models use into each folder.** Model folders never import each
   other. An edit to one model's copy cannot change the numerics of another model. A fix that
   every model needs must land in every copy.
3. **Put logic that is really shared upstream in the NKI Library.** This repository has no shared
   or general kernels. After a kernel is upstream, a model re-vendors it or imports it from the
   installed `nkilib`. Do not make a shared in-tree folder.
4. **Do not vendor an unchanged module.** Import it from the installed `nkilib` with an absolute
   `from nkilib...`. This also keeps its classes identical to the installed ones. Files vendored
   together import each other relatively.
5. **A model folder imports standalone.** It may import the stdlib, `numpy`, `torch`, `nki`,
   `neuronxcc`, `nkilib`, the dtype packages `ml_dtypes` and `neuron_dtypes` (torch references
   use them), and its own files. It imports nothing else, so a kernel test can import a model
   folder without the rest of the plugin. The `__init__.py` files of the model folders import
   nothing.

Unit tests enforce rules 2 and 5, the import-free `__init__.py` files, and the relative imports
inside a folder. An absolute self-import still points at the source folder after a clone.
A unit test also fails when a clone differs from its `wan2_2/` original, unless the test lists
that copy as one that differs on purpose. Add the copy to that list in the PR that changes it.

### Exceptions

- `hf_ffn.py` holds LTX-2's head-first FFN kernels together with their torch wrappers, which
  import `nki_hop_compat`. Rule 5 does not allow that import in a model folder, so the file stays
  at the top level until its kernels and its wrappers are split.
- `ltx2/` has two trees. `nkilib_ltx2/` comes from a different NKI Library revision than the ring
  kernel's tree, and its `common_types.py` and `kernel_helpers.py` differ, so the two cannot merge.
- Rule 4 is not met yet. Some vendored files are identical to the installed `nkilib`, for example
  `core/utils/allocator.py`, `core/utils/logging.py` and the NeuroTile modules, and which files
  match depends on the base image. The vendored kernels import them relatively, so importing them
  from `nkilib` edits those kernels and needs a device run.

## Calling a vendored kernel

Use the first case that applies:

1. **The kernel is unchanged from the installed `nkilib`.** Import it from `nkilib`. Do not vendor
   it, and do not write a loader. `diffusion/attention/cp_attention.py` does this for
   `attention_cte`.
2. **Only the code of your model calls it.** Use a static import from `kernels/<model>/` inside
   the function, on the kernel path. No loader is necessary. Examples: Wan2.2's `mlp_cte`
   (`row_mx_kernels.py`), FLUX's ring and gather attention (`flux_transformer.py`), LTX-2's ring
   attention (`ltx2_attention.py`), LingBot-World's paged FA2 attention (`paged_attention.py`) and
   MiniMax-H3's FGCC kernels.
3. **A shared function calls it.** Today these are `cp_self_attention`, `adaln_modulate` and
   `row_mx_qkv_proj`. The shared function takes a required `load_kernel`. Each calling model
   defines a `_load_<kernel>_kernel()` that statically imports the module of its own copy and
   returns it:

   ```python
   # wan2_2_transformer.py
   def _load_adaln_kernel():
       from vllm_omni_neuron.kernels.wan2_2.nkilib.experimental.norm import adaln_quant

       return adaln_quant


   hidden = adaln_modulate(hidden, mul, add, eps=eps, load_kernel=_load_adaln_kernel)
   ```

Write a shared function only when the models share the torch-side wrapper: dispatch, fallback and
reshaping. If only the kernel math is shared, each model writes its own wrapper with a case 2
import, and the copies can diverge. For example, LingBot-World has its own `_bf16_fused_qkv` over
its own `qkv_shim`. It shares only the kernel-free capability gate with Wan2.2.

For case 3:

- **Return the module, not the kernel function.** The shared function then takes the args classes
  and the enums from the same copy. This is necessary because NKI kernels compare enums with `in`
  and `is`.
- **Call `load_kernel` only after the capability check.** The torch fallback then never imports a
  vendored module. On a host without the Neuron SDK, `nki` is a mock and no vendored module
  imports.
- **Keep the import static.** The shared functions run in a `fullgraph=True` Dynamo trace. Dynamo
  traces a static import, but `importlib.import_module` fails ("Attempted to call function marked
  as skipped"). A resolver that looks up submodules in `sys.modules` also fails: Dynamo snapshots
  `sys.modules` on first use in a trace, and the lookup raises `ObservedKeyError`.
- **Add a unit test for each new loader.** It checks that the loader returns the copy of its own
  model, and that the kernel branch traces under `fullgraph=True`.

`load_kernel` only selects whose copy runs. The capability check still selects the kernel or the
torch fallback.

### Launchers

Some kernels need a launcher (`wrap_nki_kernel(kernel, ...)`) that is built once, at import,
before the compile (see the launcher note in `cp_attention.py`). A launcher imports
`vllm_omni_neuron.lite_compat`, so rule 5 keeps it out of the model folder. Build it in the
torch-side module of the model, over that model's copy. Examples: `_bf16_qkv_launch` in
`wan2_2_transformer.py` and in `lingbot_transformer.py`. Each of these modules imports its own
`qkv_shim` at import for this reason.

## Re-vendoring a kernel from the NKI Library

1. **Snapshot commit.** Copy the upstream files over the copy of the model byte for byte, with no
   edits. Put the upstream revision in the commit message. Copy every file of the kernel's
   closure, not only the files that you expect to differ.
2. **Edit commit.** Apply again the in-tree changes that the snapshot dropped, as a separate
   commit, so that `git show` of it is exactly the in-tree delta.
3. Re-vendoring for one model does not touch the other copies. To move all of them, do the
   procedure again for each model folder, or clone from the re-vendored copy.
4. Run the kernel tests (simulation and compile-only on CPU, then on a Neuron host) and the
   module tests of the model.

The first run after a copy moves can compile cold, because the NKI compile cache can key on the
module path of the kernel.
