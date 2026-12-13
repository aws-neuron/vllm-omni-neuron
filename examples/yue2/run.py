# SPDX-License-Identifier: Apache-2.0
"""Generate a song with YuE2-3B on Neuron: style + lyrics in, 48 kHz stereo WAV out.

A song is two requests to the same engine, as in vLLM-Omni's own YuE2 example:

1. the ABC phase: the AR stage writes a chord-annotated ABC score (text only);
2. the semantic phase: the AR stage writes the codec frames conditioned on that score, and
   the acoustic stage (NAR flow matching + VAE) turns them into audio.

    python examples/yue2/run.py --model /models/YuE2-3B \
        --style "A melancholic lo-fi hip-hop track at 85 BPM in F minor" \
        --lyrics "[Verse]\nRain on the window" --output song.wav

The clip length is fixed by the stage config (`frames`); see yue2_stage.yaml.
"""

import argparse
import copy
import os
import time
import wave
from pathlib import Path

import numpy as np

import vllm_omni_neuron.bootstrap  # noqa: F401  isort: skip  must precede vllm imports
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.tokenizers.yue2_prompt import (
    abc_ids_from_generated,
    abc_prefix_ids,
    semantic_prefix_ids,
)
from vllm_omni.tokenizers.yue2_tokenizer import YuE2TextTokenizer

from vllm_omni_neuron.diffusion.models.yue2.stage_input import ABC_END

# The release's ABC-phase preset (yue2_generation_config.json).
ABC_SAMPLING = {"temperature": 0.7, "top_p": 0.9, "top_k": 30, "repetition_penalty": 1.005}
ABC_MIN_TOKENS, ABC_MAX_TOKENS = 32, 4096


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, help="m-a-p/YuE2-3B checkpoint directory")
    parser.add_argument("--stage-config", default=str(Path(__file__).with_name("yue2_stage.yaml")))
    parser.add_argument("--style", required=True)
    parser.add_argument("--lyrics", required=True)
    parser.add_argument("--cot", choices=["melody", "full"], default="full")
    parser.add_argument(
        "--abc-file", default=None, help="use this ABC score instead of generating one"
    )
    parser.add_argument(
        "--seed", type=int, default=831001, help="seed of the acoustic stage's noise"
    )
    parser.add_argument("--output", default="yue2_song.wav")
    args = parser.parse_args()
    lyrics = args.lyrics.replace("\\n", "\n")

    tokenizer = YuE2TextTokenizer(Path(args.model) / "qwen.tiktoken")
    engine = Omni(
        model=args.model,
        deploy_config=args.stage_config,
        stage_init_timeout=7200,
        init_timeout=7200,
    )
    defaults = engine.resolve_sampling_params_list(None)

    if args.abc_file:
        abc_ids = tokenizer.encode(Path(args.abc_file).read_text())
    else:
        prompt_ids = abc_prefix_ids(tokenizer.encode, args.style, lyrics, args.cot)
        params = copy.deepcopy(defaults)
        for key, value in ABC_SAMPLING.items():
            setattr(params[0], key, value)
        params[0].min_tokens, params[0].max_tokens = ABC_MIN_TOKENS, ABC_MAX_TOKENS
        params[0].stop_token_ids = [ABC_END]
        started = time.perf_counter()
        outputs = engine.generate(
            [{"prompt_token_ids": prompt_ids, "modalities": ["text"]}], params
        )
        abc_ids = abc_ids_from_generated(list(outputs[0].outputs[0].token_ids))
        print(f"ABC score: {len(abc_ids)} tokens in {time.perf_counter() - started:.1f} s")
        print(tokenizer.decode(abc_ids))

    prompt_ids = semantic_prefix_ids(
        tokenizer.encode, args.style, lyrics, args.cot, abc_ids=abc_ids
    )
    params = copy.deepcopy(defaults)
    params[1].seed = args.seed
    started = time.perf_counter()
    outputs = engine.generate([{"prompt_token_ids": prompt_ids, "modalities": ["audio"]}], params)
    result = next(output for output in outputs if output.final_output_type == "audio")
    audio = np.asarray(result.multimodal_output["audio"], dtype=np.float32).reshape(2, -1)
    rate = int(result.multimodal_output.get("audio_sample_rate", 48000))
    print(f"song: {audio.shape[1] / rate:.1f} s of audio in {time.perf_counter() - started:.1f} s")

    samples = (np.clip(audio.T, -1.0, 1.0) * 32767.0).round().astype(np.int16)
    with wave.open(args.output, "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.tobytes())
    print(f"wrote {os.path.abspath(args.output)}")
    engine.close()


if __name__ == "__main__":
    main()
