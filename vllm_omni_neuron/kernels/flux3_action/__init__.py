# SPDX-License-Identifier: Apache-2.0
"""FLUX.3 Action's NKI kernels: const-max ring attention, fused AdaLN and the QKV CTE kernel, vendored, and the
VAE encoder's neighborhood attention and the DiT's FP8 MLP.

See ``vllm_omni_neuron/kernels/README.md`` for the per-model layout rules. Import
nothing here: a kernel test imports this package without the rest of the plugin.
"""
