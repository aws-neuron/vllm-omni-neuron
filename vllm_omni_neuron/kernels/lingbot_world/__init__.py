# SPDX-License-Identifier: Apache-2.0
"""LingBot-World's vendored NKI kernels: the BF16 QKV CTE, fused AdaLN and the paged FA2
cache attention.

See ``vllm_omni_neuron/kernels/README.md`` for the per-model layout rules. Import
nothing here: a kernel test imports this package without the rest of the plugin.
"""
