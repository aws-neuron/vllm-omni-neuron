# SPDX-License-Identifier: Apache-2.0
"""Neuron implementation of YuE2-3B's acoustic stage (NAR flow matching + VAE decoder)."""

from .pipeline_yue2 import (
    PIPELINE_REGISTRY,
    NeuronYue2AcousticPipeline,
    get_yue2_post_process_func,
)

__all__ = [
    "PIPELINE_REGISTRY",
    "NeuronYue2AcousticPipeline",
    "get_yue2_post_process_func",
]
