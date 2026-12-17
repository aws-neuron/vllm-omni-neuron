# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A copy of the LTX-2 attention kernels of the NKI Library and of their import closure.

Source: ``src/nkilib_src/nkilib`` of KaenaNeuronKernelLibrary at commit ``70ae99416``. The copy
holds ``experimental/attention/attention_ltx2.py``,
``experimental/attention/audio_cross_attention_ltx2.py``,
``core/output_projection/output_projection_cte`` and the modules that they import. The
reference torch files (``*_torch.py``) are not in the copy.

Thirteen files are not verbatim copies: this ``__init__.py``, ``core/qkv/qkv.py``,
``core/qkv/qkv_cte.py``, ``core/qkv/qkv_cte_utils.py``, ``core/utils/common_types.py``,
``core/utils/kernel_helpers.py``, ``experimental/attention/attention_ltx2.py``,
``experimental/attention/audio_cross_attention_ltx2.py``,
``experimental/attention/sqsum_sbuf_helper.py``, and four files of
``core/output_projection/output_projection_cte``: ``output_projection_cte.py``,
``output_projection_cte_float.py``, ``output_projection_cte_parameters.py`` and
``output_projection_cte_tensor_io.py``. In ``common_types.py``, ``kernel_helpers.py``,
``attention_ltx2.py`` and ``sqsum_sbuf_helper.py``, only the comments and docstrings change
(update step 5). ``qkv.py`` does not import ``qkv_tkg``, and its TKG
branch is a ``kernel_assert``, as in ``vllm_omni_neuron.kernels.wan2_2.nkilib``. Each LTX-2 call of
``qkv()`` passes ``output_hbm`` or ``output_sbuf``, so it takes ``qkv_cte``. Thus the copy does
not hold the modules that only ``qkv_tkg`` imports (``qkv_tkg*``, ``core/mlp``,
``core/quantization``, ``core/subkernels``, ``interleave_copy`` and ``tiled_range``).

``qkv_cte.py`` and ``qkv_cte_utils.py`` do not hold six paths that the LTX-2 calls of ``qkv()``
cannot reach. These calls use the quantization type NONE or STATIC, and the norm type NO_NORM or
RMS_NORM. They pass no KV cache, no ``strided_input_config``, no ``fused_rope`` and no QK-norm
config. Thus the copy has no MX path, no KV-cache write, no strided input, no fused RoPE, no
QK-norm and no LAYER_NORM statistics. Each branch of kept code that called a removed function is
now a ``kernel_assert``. Its message contains "This copy of qkv_cte has no". Other branches that
the LTX-2 calls cannot reach stay in the copy, because they call no removed function. The
signatures of ``qkv()`` and ``qkv_cte()`` do not change.

The output projection copy holds only the float path with the BSNd attention layout. The one
LTX-2 call (``ltx2_fused_oproj.fused_output_projection``) passes ``attention_layout=BSNd``,
``bias`` and ``out_gate``. Each other argument keeps its default: the quantization type NONE,
no ``head_gate`` and no ``out``. Thus the copy has no quantized path, no BNdS or BNSd loader and
no ``head_gate`` fold, and ``output_projection_cte_quantization.py`` is not in the copy. Each
branch of kept code that called a removed function is now a ``kernel_assert``. Its message
contains "This copy of output_projection_cte has no". Other branches that the LTX-2 call cannot
reach stay in the copy, because they call no removed function. The signature of
``output_projection_cte()`` does not change.

``audio_cross_attention_ltx2.py`` does not hold the ``audio_cross_kv_prologue`` kernel. Nothing
in the plugin calls it. The plugin loads only ``audio_cross_attention_ltx2`` from this module.

The kernels need a newer ``core/qkv`` than ``vllm_omni_neuron.kernels.wan2_2.nkilib`` has
(``fp32_output_tile``, ``skip_output_core_barrier`` and the RMS-norm beta). Other kernels of
this plugin use that older copy. This package keeps the two copies apart, so that a change to
one copy does not change the other copy. Edit these files only with the update steps below.

To update the copy from a newer library commit:

1. Copy the import closure of the three kernels from the new commit.
2. Apply the ``qkv.py`` change again. Delete the ``qkv_tkg`` import, and replace the
   ``qkv_tkg`` call with the ``kernel_assert`` branch.
3. Apply the trim of ``qkv_cte.py``, ``qkv_cte_utils.py`` and the output projection again.
   Find each ``kernel_assert`` of the old copy whose message contains "This copy of qkv_cte
   has no" or "This copy of output_projection_cte has no". In the new copy, replace the same
   branch with this ``kernel_assert``. If kept code calls a removed function from another
   branch, replace that branch with a ``kernel_assert`` too. Then delete each top-level
   definition that no kept code uses, and the imports that become unused. Add the note at
   the end of each module docstring again.
4. Delete ``audio_cross_kv_prologue`` from ``audio_cross_attention_ltx2.py`` again. Add the
   note at the end of the module docstring again.
5. Correct the comments of the files of steps 2 to 4 again. Also correct the comments of
   ``attention_ltx2.py``, ``sqsum_sbuf_helper.py``, ``common_types.py`` and
   ``kernel_helpers.py``. Remove the text that refers to removed code and each measured
   speed gain. Correct each comment that is false for this copy or for the toolchain of the
   plugin CI image.
6. Trace the import closure again. Delete each module that the kernels do not import.
7. Change the commit above.

The kernels read their ``LTX2_*`` variables from the environment at import time.
``env_profiles.ltx2_kernel_ring_env`` holds the values of the ring variables.
``ltx2_precision.set_kernel_ring_env`` writes them before that import.
"""
