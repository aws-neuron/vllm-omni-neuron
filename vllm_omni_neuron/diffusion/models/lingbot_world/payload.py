# SPDX-License-Identifier: Apache-2.0
"""LingBot-World's encode / denoise / decode (E/G/D) payload schema.

The names follow upstream's disaggregated Wan pipeline (``prompt_embeds``,
``negative_prompt_embeds``, a model image-condition key, a conditioning-metadata key; ``latents``
from G to D), extended with the chunk index and session id an autoregressive rollout needs.
Every payload is addressed ``{request_id}_{from_stage}_{chunk}``, the key layout of upstream's
connector runtime (``OmniConnectorPayloadTransportMixin._stage_payload_recv_spec``). The prompt
payload, produced once per request, uses the chunk id :data:`PROMPT_CHUNK`.

Stage ids (the upstream stage roles, in E/G/D order): 0 encode, 1 denoise (the DiT), 2 decode.

Standard library only: the spawned role workers import it before they pin their cores.
"""

from __future__ import annotations

ENCODE_STAGE = 0
DENOISE_STAGE = 1
DECODE_STAGE = 2

#: E -> G payload keys. ``negative_prompt_embeds`` is never produced (the causal-fast DMD
#: checkpoint runs without classifier-free guidance); it is listed as an optional key, as
#: upstream's Wan schema does.
PROMPT_EMBEDS = "prompt_embeds"
NEGATIVE_PROMPT_EMBEDS = "negative_prompt_embeds"
IMAGE_CONDITION = "lingbot_image_condition"
CONDITIONING_METADATA = "lingbot_conditioning_metadata"
ENCODE_PAYLOAD_KEYS = (
    PROMPT_EMBEDS,
    NEGATIVE_PROMPT_EMBEDS,
    IMAGE_CONDITION,
    CONDITIONING_METADATA,
)
ENCODE_OPTIONAL_PAYLOAD_KEYS = (NEGATIVE_PROMPT_EMBEDS,)

#: G -> D payload keys: the chunk's de-normalized VAE latents and their metadata.
LATENTS = "latents"
LATENTS_METADATA = "lingbot_latents_metadata"
DENOISE_PAYLOAD_KEYS = (LATENTS, LATENTS_METADATA)

#: D output keys: the chunk's uint8 frames ``(F, H, W, 3)`` and their metadata.
VIDEO = "video"
VIDEO_METADATA = "lingbot_video_metadata"
DECODE_PAYLOAD_KEYS = (VIDEO, VIDEO_METADATA)

#: Chunk id of the once-per-request prompt payload.
PROMPT_CHUNK = "prompt"


def payload_key(request_id: str, from_stage: int, chunk: int | str) -> str:
    """``{request_id}_{from_stage}_{chunk}`` (upstream's connector key layout)."""
    return f"{request_id}_{int(from_stage)}_{chunk}"


def chunk_metadata(
    session_id: str, chunk: int | str, *, last: bool = False, **extra: object
) -> dict[str, object]:
    """The metadata every LingBot payload carries."""
    return {"session_id": str(session_id), "chunk_index": chunk, "last": bool(last), **extra}
