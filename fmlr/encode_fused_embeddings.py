"""Encode interleaved <box>...</box><think>...</think> SFT traces into 4096-D fused embeddings.

Reads explicit region-grounded reasoning traces (e.g., `FMLR-400K-SFT`), crops each
step's bounding box `[x1, y1, x2, y2]` (normalized `[0, 1000]` or pixel coordinates),
fuses `(cropped_image, step_rationale)` via `Qwen/Qwen3-VL-Embedding-8B`, and writes
Stage-1 fused-latent training records (`latent_targets` in float16 base64).
"""
from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import AutoModel, AutoProcessor

from fmlr.device_utils import get_device

STEP_PATTERN = re.compile(
    r"<box>\s*([0-9.,\s]+)\s*</box>\s*<think>\s*(.*?)\s*</think>",
    flags=re.DOTALL | re.IGNORECASE,
)
ANSWER_PATTERN = re.compile(
    r"<answer>\s*(.*?)\s*</answer>",
    flags=re.DOTALL | re.IGNORECASE,
)


def crop_region(image: Image.Image, box_text: str) -> Image.Image:
    nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", box_text)]
    if len(nums) != 4:
        return image
    w, h = image.size
    x1, y1, x2, y2 = nums
    if max(nums) <= 1.0:
        x1, x2 = x1 * w, x2 * w
        y1, y2 = y1 * h, y2 * h
    elif max(nums) <= 1000.0:
        x1, x2 = x1 * w / 1000.0, x2 * w / 1000.0
        y1, y2 = y1 * h / 1000.0, y2 * h / 1000.0
    left = max(0, min(w - 1, int(round(min(x1, x2)))))
    right = max(left + 1, min(w, int(round(max(x1, x2)))))
    top = max(0, min(h - 1, int(round(min(y1, y2)))))
    bottom = max(top + 1, min(h, int(round(max(y1, y2)))))
    return image.crop((left, top, right, bottom))


def encode_f16_base64(vec: torch.Tensor) -> str:
    arr = vec.detach().cpu().to(torch.float16).numpy().astype("<f2", copy=False)
    return base64.b64encode(arr.tobytes()).decode("ascii")


@torch.no_grad()
def embed_step(model, processor, device: torch.device, crop: Image.Image, text: str) -> torch.Tensor:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": crop},
                {"type": "text", "text": text.strip()[:1024]},
            ],
        }
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[crop], return_tensors="pt")
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    outputs = model(**inputs, output_hidden_states=True, return_dict=True)
    hidden = outputs.hidden_states[-1][0, -1].float()
    return F.normalize(hidden, p=2, dim=-1)


def load_records(path: Path) -> list[dict]:
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Encode fused 4096-D multimodal latent targets.")
    parser.add_argument("--input", type=Path, required=True, help="Input SFT JSON or JSONL file.")
    parser.add_argument("--image-root", type=Path, required=True, help="Root folder for relative image paths.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL file with latent_targets.")
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="Qwen/Qwen3-VL-Embedding-8B",
        help="Multimodal embedding model ID or local path.",
    )
    parser.add_argument("--max-steps-per-sample", type=int, default=8)
    args = parser.parse_args()

    device = get_device(0)
    processor = AutoProcessor.from_pretrained(args.embedding_model, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        args.embedding_model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    records = load_records(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    kept = 0

    with args.output.open("w", encoding="utf-8") as writer:
        for rec in records:
            convs = rec.get("conversations") or []
            if len(convs) < 2:
                continue
            user_text = str(convs[0].get("value", "")).strip()
            assistant_text = str(convs[1].get("value", "")).strip()
            steps = STEP_PATTERN.findall(assistant_text)[: args.max_steps_per_sample]
            ans_match = ANSWER_PATTERN.search(assistant_text)
            if not steps or not ans_match:
                continue
            answer_text = ans_match.group(1).strip()

            raw_imgs = rec.get("images") or rec.get("image")
            if isinstance(raw_imgs, str):
                raw_imgs = [raw_imgs]
            if not raw_imgs:
                continue
            rel_img = str(raw_imgs[0])
            img_path = Path(rel_img) if Path(rel_img).is_absolute() else (args.image_root / rel_img)
            if not img_path.is_file():
                continue

            with Image.open(img_path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                targets, dtypes, dims = [], [], []
                for box_str, rationale in steps:
                    crop = crop_region(rgb, box_str)
                    vec = embed_step(model, processor, device, crop, rationale)
                    targets.append(encode_f16_base64(vec))
                    dtypes.append("float16")
                    dims.append(int(vec.numel()))

            clean_user = re.sub(
                r"\s*Please solve this by iterative visual reasoning\..*$",
                "",
                user_text,
                flags=re.DOTALL | re.IGNORECASE,
            ).strip()
            if "<image>" not in clean_user:
                clean_user = f"<image>\n{clean_user}"
            latent_seq = "<latent>" * len(targets)
            out_row = {
                "id": rec.get("id"),
                "image": [rel_img],
                "conversations": [
                    {"from": "human", "value": clean_user},
                    {
                        "from": "gpt",
                        "value": f"<latent_start>{latent_seq}</latent_end>\n<answer>{answer_text}</answer>",
                    },
                ],
                "latent_targets": targets,
                "latent_dtypes": dtypes,
                "latent_dims": dims,
            }
            writer.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            kept += 1

    print(f"Encoded {kept}/{len(records)} fused-latent trajectories -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
