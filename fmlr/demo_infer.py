"""Quickstart single-image adaptive latent inference demo for FMLR-8B."""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageOps
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from fmlr.device_utils import get_device
from fmlr.latent_policy import LatentActor, LatentPolicyConfig
from fmlr.scoring import extract_lenient_answer


def main() -> int:
    parser = argparse.ArgumentParser(description="Run adaptive latent reasoning on a single image.")
    parser.add_argument(
        "--model-path",
        type=str,
        default="tinnel123/FMLR-8B",
        help="HuggingFace Hub model ID or local checkpoint directory.",
    )
    parser.add_argument("--image", type=Path, required=True, help="Path to input image.")
    parser.add_argument("--question", type=str, required=True, help="Question about the image.")
    parser.add_argument("--min-latent-steps", type=int, default=1)
    parser.add_argument("--max-latent-steps", type=int, default=8)
    parser.add_argument("--max-answer-tokens", type=int, default=64)
    parser.add_argument("--continue-logit-bias", type=float, default=3.82)
    parser.add_argument("--min-pixels", type=int, default=2408448)
    parser.add_argument("--max-pixels", type=int, default=16777216)
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    device = get_device(0)

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        trust_remote_code=False,
    )
    tokenizer = processor.tokenizer

    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()

    token_ids = {}
    for key, token_str in (
        ("latent_start_id", "<latent_start>"),
        ("latent_token_id", "<latent>"),
        ("latent_end_id", "</latent_end>"),
    ):
        pieces = tokenizer.encode(token_str, add_special_tokens=False)
        if len(pieces) != 1:
            raise ValueError(f"Model tokenizer is missing special token {token_str}")
        token_ids[key] = pieces[0]

    answer_prefix = "\n<answer>"
    policy_cfg = LatentPolicyConfig(
        **token_ids,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        answer_prefix_ids=tuple(tokenizer.encode(answer_prefix, add_special_tokens=False)),
        sigma=0.35,
        min_latent_steps=args.min_latent_steps,
        max_latent_steps=args.max_latent_steps,
        max_answer_tokens=args.max_answer_tokens,
        use_cache=True,
        continue_logit_bias=args.continue_logit_bias,
    )
    actor = LatentActor(model, policy_cfg)

    with Image.open(args.image) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": args.question.strip()}]},
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[rgb], return_tensors="pt")
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

    traj = actor.rollout(inputs, num_generations=1, deterministic=True)[0]
    raw_output = (answer_prefix + tokenizer.decode(traj.answer_ids, skip_special_tokens=False)).strip()
    final_answer = extract_lenient_answer(raw_output)

    print(f"Latent Steps Executed (K): {traj.latent_steps}")
    print(f"Raw Output: {raw_output}")
    print(f"Answer: {final_answer}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
