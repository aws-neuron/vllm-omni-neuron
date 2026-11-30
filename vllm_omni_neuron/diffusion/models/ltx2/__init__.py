# SPDX-License-Identifier: Apache-2.0
"""The Neuron LTX-2 audio-video diffusion pipelines (one-stage and two-stage).

``vllm_omni_neuron._register_pipelines`` imports this package, not its modules. It
registers each ``PIPELINE_REGISTRY`` entry with ``module_name`` set to this package.
Thus this package must export each name that an entry gives as a string.
"""

from vllm_omni_neuron.diffusion.models.ltx2.pipeline_ltx2 import (
    PIPELINE_REGISTRY as _ONE_STAGE_REGISTRY,
)
from vllm_omni_neuron.diffusion.models.ltx2.pipeline_ltx2 import (
    NeuronLTX2Pipeline,
    get_ltx2_post_process_func,
)
from vllm_omni_neuron.diffusion.models.ltx2.pipeline_ltx2_two_stage import (
    PIPELINE_REGISTRY as _TWO_STAGE_REGISTRY,
)
from vllm_omni_neuron.diffusion.models.ltx2.pipeline_ltx2_two_stage import (
    NeuronLTX2TwoStagePipeline,
)

PIPELINE_REGISTRY = [*_ONE_STAGE_REGISTRY, *_TWO_STAGE_REGISTRY]

__all__ = [
    "PIPELINE_REGISTRY",
    "NeuronLTX2Pipeline",
    "NeuronLTX2TwoStagePipeline",
    "get_ltx2_post_process_func",
]
