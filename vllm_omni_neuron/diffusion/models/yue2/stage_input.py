# SPDX-License-Identifier: Apache-2.0
"""Hand-off from YuE2's AR stage to its acoustic stage, and the token layout both share.

Kept free of torch and pipeline imports: vLLM-Omni's orchestrator imports this module to
call `ar2acoustic` between the stages.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

EOD = 151643
ABC_START, ABC_END = 151847, 151848
MUSIC_START, MUSIC_END = 151851, 151852
CODEC_OFFSET, CODEC_SIZE = 151853, 32768
# Keys of the payload `ar2acoustic` builds for the acoustic stage.
KEY_PREFIX, KEY_CODEC = "yue2_prefix_ids", "yue2_codec"


def _as_dict(prompt: Any) -> dict:
    if isinstance(prompt, dict):
        return prompt
    if hasattr(prompt, "_asdict"):
        return prompt._asdict()
    return dict(vars(prompt)) if hasattr(prompt, "__dict__") else {}


def ar2acoustic(
    source_outputs: list[Any],
    prompt: Any = None,
    requires_multimodal_data: bool = False,
    streaming_context: Any | None = None,
) -> dict[str, Any] | None:
    """Stage input processor: build the acoustic request from the AR stage's output.

    The AR prompt is ``[EOD] text [ABC_START] abc [ABC_END] [MUSIC_START]`` and the AR
    output is the song's codec tokens. The NAR needs both: it attends to the whole AR
    sequence.
    """
    del requires_multimodal_data, streaming_context
    if not source_outputs:
        return None
    output = source_outputs[0].outputs[0]
    generated = [
        int(token) for token in (getattr(output, "cumulative_token_ids", None) or output.token_ids)
    ]
    if generated and generated[-1] == MUSIC_END:
        generated.pop()
    codec = [token - CODEC_OFFSET for token in generated]
    if not codec or min(codec) < 0 or max(codec) >= CODEC_SIZE:
        logger.error(
            "[yue2] the AR stage returned %d tokens, some outside the codec range", len(codec)
        )
        return None

    original = _as_dict(prompt[0] if isinstance(prompt, list) and prompt else prompt)
    prefix = original.get("prompt_token_ids")
    if not prefix:
        prefix = getattr(source_outputs[0], "prompt_token_ids", None)
    if not prefix or int(prefix[-1]) != MUSIC_START:
        logger.error("[yue2] the semantic prompt must be token ids ending in MUSIC_START")
        return None

    request = {
        "prompt": "",
        "extra": {KEY_PREFIX: [int(token) for token in prefix], KEY_CODEC: codec},
    }
    if original.get("seed") is not None:
        request["seed"] = int(original["seed"])
    return request
