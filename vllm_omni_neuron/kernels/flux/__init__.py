# SPDX-License-Identifier: Apache-2.0
"""FLUX.1-dev's vendored NKI kernels: its query-row-split ring attention, the fused
gather attention and VAE GroupNorm, plus the const-max ring and fused AdaLN kernels
they build on.

See ``vllm_omni_neuron/kernels/README.md`` for the per-model layout rules. Import
nothing here: a kernel test imports this package without the rest of the plugin.
"""
