# SPDX-License-Identifier: Apache-2.0
"""Use the plugin's hardware-test fixtures: core allocation, per-test Neuron and distributed
cleanup, and worker-pool shutdown at session end (without it the MPExecutor worker pool
keeps pytest from exiting)."""

from test.neuron.conftest import (  # noqa: F401 — fixtures are registered by import
    _allocate_neuron_cores_for_xdist,
    _isolate_compile_caches,
    _release_cores_at_session_end,
    _set_neuron_test_defaults,
    _worker_pool_cleanup,
    neuron_cleanup,
    require_neuron_device,
)
