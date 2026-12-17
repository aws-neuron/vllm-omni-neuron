# SPDX-License-Identifier: Apache-2.0
"""HunyuanVideo-1.5's vendored NKI kernels: its const-max attention and ring attention
variants, the fused post-attention kernel and the VAE channel norm.

See ``vllm_omni_neuron/kernels/README.md`` for the per-model layout rules. Import
nothing here: a kernel test imports this package without the rest of the plugin.
"""
