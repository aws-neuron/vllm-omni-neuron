# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3's vendored NKI kernels: const-max ring attention, fused AdaLN, the QKV CTE
and the FGCC collective kernels.

See ``vllm_omni_neuron/kernels/README.md`` for the per-model layout rules. Import
nothing here: a kernel test imports this package without the rest of the plugin.
"""
