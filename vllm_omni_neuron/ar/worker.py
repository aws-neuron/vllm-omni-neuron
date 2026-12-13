# SPDX-License-Identifier: Apache-2.0
"""Worker for the ``llm_ar`` stages of a vLLM-Omni pipeline on Neuron.

An AR stage is a vLLM engine, so on Neuron it is served by vLLM-Neuron: its worker, its
model runner and its model classes (``vllm_neuron.model``). This class is that worker, under
a name the plugin owns, so that AR-stage behaviour can be added here.

What an AR stage gets is token generation: the stage's output is the generated token ids,
which a stage input processor hands to the next stage. vLLM-Omni's GPU AR runner offers
more, none of which this worker provides: a model-owned sampler (``model.sample``),
per-step ``prepare_runner_inputs`` hooks, multimodal outputs written by the AR model
(``make_omni_output``), and hidden-state hand-off to the next stage. A pipeline that needs
those cannot use this worker as is.

The stage must also run vLLM-Neuron's scheduler: its runner reads fields
(``num_scheduled_tokens_padded``) that vLLM-Omni's AR scheduler does not produce. The
scheduler belongs to the stage topology, so a pipeline sets it there::

    StagePipelineConfig(..., execution_type=StageExecutionType.LLM_AR,
                        scheduler_cls="vllm_neuron.vllm.core.scheduler.NeuronScheduler")
"""

from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker


class NeuronARWorker(NeuronWorker):
    """vLLM-Neuron's worker, serving an ``llm_ar`` stage."""
