# SPDX-License-Identifier: Apache-2.0
"""Stage topologies for checkpoints vllm-omni's own pipeline registry misses.

``StageConfigFactory.create_from_model`` matches a checkpoint's
``model_index.json`` ``_class_name`` against the registered
``diffusers_class_name`` values. When nothing matches, config resolution falls
through to the generic diffusion path, which synthesizes its own single-rank
stage list and **never reads the deploy YAML** — the requested TP/CP/CFG sizes
are silently dropped and the whole pipeline is loaded unsharded onto one core.

The registration has to happen before the engine resolves stage configs, which
rules out the ``vllm_omni.general_plugins`` hook (that runs later, in the engine
process). ``vllm_omni_neuron`` therefore registers these at platform-plugin
activation; see ``vllm_omni_neuron.register_pipeline_topologies``.

This module is deliberately data-only: it holds the topology away from the
pipeline module that implements the model, whose imports (torch, transformers,
``vllm_omni.diffusion``, the Neuron mixins) are far too heavy to pull in while
``vllm_omni.platforms`` is still resolving the current platform — anything in
that chain reading ``current_omni_platform`` would re-enter that resolution.
``vllm_omni.config.stage_config`` is the one dependency, and it is already on the
config-resolution path that follows.
"""

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)

# Topology for the Wan 2.2 I2V checkpoint. vllm-omni ships only ``wan2_2_ti2v``,
# whose ``diffusers_class_name`` matches the T2V checkpoint's ``WanPipeline``;
# the I2V checkpoint reports ``WanImageToVideoPipeline`` and so matches nothing.
WAN2_2_I2V_PIPELINE = PipelineConfig(
    model_type="wan2_2_i2v",
    model_arch="Wan22I2VPipeline",
    diffusers_class_name="WanImageToVideoPipeline",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="dit",
            execution_type=StageExecutionType.DIFFUSION,
            input_sources=(),
            final_output=True,
            final_output_type="video",
            model_arch="Wan22I2VPipeline",
        ),
    ),
)

# Topology for FLUX.1-dev. vllm-omni ships no topology whose ``diffusers_class_name`` is
# ``FluxPipeline``, so without it the deploy YAML is ignored.
FLUX1_PIPELINE = PipelineConfig(
    model_type="flux1",
    model_arch="Flux1Pipeline",
    diffusers_class_name="FluxPipeline",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="dit",
            execution_type=StageExecutionType.DIFFUSION,
            input_sources=(),
            final_output=True,
            final_output_type="image",
            model_arch="Flux1Pipeline",
        ),
    ),
)

# Topology for MiniMax-H3. vllm-omni ships only ``minimax_h3_disaggregated``, which runs the
# Qwen3-VL conditioner as its own ``llm_ar`` stage and declares no ``diffusers_class_name``.
# The Neuron pipeline runs the conditioner itself, so its topology is one diffusion stage.
MINIMAX_H3_PIPELINE = PipelineConfig(
    model_type="minimax_h3",
    model_arch="MiniMaxH3ModularPipeline",
    diffusers_class_name="MiniMaxH3ModularPipeline",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="dit",
            execution_type=StageExecutionType.DIFFUSION,
            input_sources=(),
            final_output=True,
            final_output_type="video",
            model_arch="MiniMaxH3ModularPipeline",
        ),
    ),
)

# Topology for the FLUX.3 Action robot policy: no ``diffusers_class_name``, selected by ``pipeline: flux3_action``.
FLUX3_ACTION_PIPELINE = PipelineConfig(
    model_type="flux3_action",
    model_arch="Flux3ActionPipeline",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="dit",
            execution_type=StageExecutionType.DIFFUSION,
            input_sources=(),
            final_output=True,
            final_output_type="action",
            model_arch="Flux3ActionPipeline",
        ),
    ),
)

# Topology for YuE2-3B text-to-music on Neuron, selected by ``pipeline: yue2_neuron``.
# vllm-omni's own ``yue2`` pipeline is one AR stage that also runs the NAR flow matching and
# the VAE with CUDA graphs. Here the AR stack is a vLLM-Neuron stage (the checkpoint's AR
# branch is a plain Qwen3 decoder) and NAR + VAE are a diffusion stage fed with its tokens.
# Stage 0 is also a final text stage so that the ABC score, which the client edits or
# passes back in the semantic prompt, can be requested on its own.
YUE2_NEURON_PIPELINE = PipelineConfig(
    model_type="yue2_neuron",
    model_arch="Qwen3ForCausalLM",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="ar",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            model_arch="Qwen3ForCausalLM",
            engine_output_type="token_ids",
            sampling_constraints={"detokenize": False},
            # vLLM-Neuron's runner reads fields that only its own scheduler produces.
            scheduler_cls="vllm_neuron.vllm.core.scheduler.NeuronScheduler",
        ),
        StagePipelineConfig(
            stage_id=1,
            model_stage="dit",
            execution_type=StageExecutionType.DIFFUSION,
            input_sources=(0,),
            final_output=True,
            final_output_type="audio",
            model_arch="NeuronYue2AcousticPipeline",
            custom_process_input_func="vllm_omni_neuron.diffusion.models.yue2.stage_input.ar2acoustic",
        ),
    ),
)
