"""Multi-GPU adaptive latent rollout and evaluation for FMLR.

Supports:
  - `--mode eval`: deterministic adaptive latent rollout (`K in [min_latent_steps, max_latent_steps]`)
    across benchmark manifests or a custom JSONL file, followed by automatic scoring.
  - `--mode passk`: stochastic `G`-trajectory rollout for non-flat Stage-2 RL prompt mining.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import time

from PIL import Image, ImageOps
import torch
import torch.distributed as dist
from transformers import AutoModelForImageTextToText, AutoProcessor

from fmlr.device_utils import init_distributed, synchronize_device
from fmlr.latent_policy import LatentActor, LatentPolicyConfig
from fmlr.scoring import DEFAULT_DATASETS, extract_lenient_answer, score_evaluation_directory

Image.MAX_IMAGE_PIXELS = None


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def load_eval_items(
    manifest_dir: Path | None,
    input_jsonl: Path | None,
    image_root: Path | None,
) -> list[dict]:
    if (manifest_dir is None) == (input_jsonl is None):
        raise ValueError("Specify exactly one of --manifest-dir or --input-jsonl")

    raw_items = []
    if input_jsonl is not None:
        for idx, line in enumerate(input_jsonl.read_text(encoding="utf-8").splitlines()):
            if line.strip():
                r = json.loads(line)
                ds = r.get("dataset") or r.get("source") or "custom"
                rid = str(r.get("id") or f"row_{idx}")
                imgs = r.get("images") or ([r["image"]] if isinstance(r.get("image"), str) else r.get("image")) or []
                raw_items.append({"uid": f"{ds}::{rid}", "dataset": ds, "id": rid, "question": r["question"], "images": imgs})
    else:
        for ds in DEFAULT_DATASETS:
            p = manifest_dir / f"{ds}.jsonl"
            if not p.is_file():
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    raw_items.append({
                        "uid": f"{ds}::{r['id']}",
                        "dataset": ds,
                        "id": str(r["id"]),
                        "question": r["question"],
                        "images": r["images"],
                    })

    for item in raw_items:
        resolved = []
        for im in item["images"]:
            im_str = str(im)
            if image_root is not None and not os.path.isabs(im_str):
                im_str = str(image_root / im_str)
            resolved.append(im_str)
        item["images"] = resolved
    return raw_items


def load_done_uids(shard_path: Path) -> set[str]:
    done = set()
    if not shard_path.is_file():
        return done
    for line in shard_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.strip():
            try:
                rec = json.loads(line)
                if rec.get("uid") and not rec.get("error"):
                    done.add(rec["uid"])
            except Exception:
                continue
    return done


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate FMLR checkpoints with adaptive latent rollout.")
    parser.add_argument("--model-path", type=str, required=True, help="HuggingFace model ID or local checkpoint directory.")
    parser.add_argument("--adapter-path", type=Path, default=None, help="Optional PEFT LoRA adapter directory.")
    parser.add_argument("--manifest-dir", type=Path, default=None, help="Directory containing <benchmark>.jsonl files.")
    parser.add_argument("--input-jsonl", type=Path, default=None, help="Single evaluation or screening JSONL file.")
    parser.add_argument("--image-root", type=Path, default=None, help="Root directory for relative image paths.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["eval", "passk"], default="eval")
    parser.add_argument("--min-latent-steps", type=int, default=1)
    parser.add_argument("--max-latent-steps", type=int, default=8)
    parser.add_argument("--max-answer-tokens", type=int, default=64)
    parser.add_argument("--min-pixels", type=int, default=128 * 28 * 28)
    parser.add_argument("--max-pixels", type=int, default=12800 * 28 * 28)
    parser.add_argument("--answer-prefix", type=str, default="\n<answer>")
    parser.add_argument("--system-message", type=str, default="You are a helpful assistant.")
    parser.add_argument("--num-generations", type=int, default=8, help="Rollouts per item in --mode passk.")
    parser.add_argument("--sigma", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--sync-timing", action="store_true", help="Synchronize device around each sample.")
    parser.add_argument("--judge-api-base", type=str, default=None)
    parser.add_argument("--judge-api-key", type=str, default="")
    parser.add_argument("--judge-model", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rank, _local_rank, world_size, device = init_distributed()
    torch.set_grad_enabled(False)

    shard_dir = args.output_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_file = shard_dir / f"rank_{rank:03d}.jsonl"

    all_items = load_eval_items(args.manifest_dir, args.input_jsonl, args.image_root)
    my_items = all_items[rank::world_size]
    done_uids = load_done_uids(shard_file)
    todo = [it for it in my_items if it["uid"] not in done_uids]

    proc_source = str(args.adapter_path if args.adapter_path and (args.adapter_path / "tokenizer_config.json").is_file() else args.model_path)
    processor = AutoProcessor.from_pretrained(
        proc_source,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        trust_remote_code=False,
    )
    tokenizer = processor.tokenizer

    model = AutoModelForImageTextToText.from_pretrained(
        str(args.model_path),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    )
    if args.adapter_path is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.adapter_path))
        model = model.merge_and_unload()
    model.to(device)
    model.eval()

    token_ids = {}
    for key, token_str in (
        ("latent_start_id", "<latent_start>"),
        ("latent_token_id", "<latent>"),
        ("latent_end_id", "</latent_end>"),
    ):
        pieces = tokenizer.encode(token_str, add_special_tokens=False)
        if len(pieces) != 1:
            raise ValueError(f"Checkpoint tokenizer is missing single-token {token_str}")
        token_ids[key] = pieces[0]

    policy_cfg = LatentPolicyConfig(
        **token_ids,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        answer_prefix_ids=tuple(tokenizer.encode(args.answer_prefix, add_special_tokens=False)),
        sigma=args.sigma,
        min_latent_steps=args.min_latent_steps,
        max_latent_steps=args.max_latent_steps,
        max_answer_tokens=args.max_answer_tokens,
        temperature=args.temperature,
        stop_temperature=1.0,
        use_cache=True,
    )
    actor = LatentActor(model, policy_cfg)
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed * 101 + rank)

    def build_inputs(item: dict):
        images = []
        content = []
        for img_path in item["images"]:
            with Image.open(img_path) as im:
                images.append(ImageOps.exif_transpose(im).convert("RGB"))
            content.append({"type": "image"})
        q_clean = item["question"].replace("<image>\n", "").replace("<image>", "").strip()
        content.append({"type": "text", "text": q_clean})
        messages = [
            {"role": "system", "content": args.system_message},
            {"role": "user", "content": content},
        ]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inp = processor(text=[prompt], images=images, return_tensors="pt")
        return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inp.items()}

    t_start = time.monotonic()
    with shard_file.open("a", encoding="utf-8", buffering=1) as writer:
        for idx, item in enumerate(todo, start=1):
            if args.sync_timing:
                synchronize_device()
            t_item = time.perf_counter()
            try:
                inp = build_inputs(item)
                if args.mode == "passk":
                    trajs = actor.rollout(inp, num_generations=args.num_generations, deterministic=False, generator=gen)
                    if args.sync_timing:
                        synchronize_device()
                    rec = {
                        "uid": item["uid"],
                        "dataset": item["dataset"],
                        "id": item["id"],
                        "rollout_answers": [
                            (args.answer_prefix + tokenizer.decode(tr.answer_ids, skip_special_tokens=False)).strip()
                            for tr in trajs
                        ],
                        "latent_counts": [tr.latent_steps for tr in trajs],
                        "latency_s": round(time.perf_counter() - t_item, 4),
                    }
                else:
                    tr = actor.rollout(inp, num_generations=1, deterministic=True)[0]
                    ans = (args.answer_prefix + tokenizer.decode(tr.answer_ids, skip_special_tokens=False)).strip()
                    if args.sync_timing:
                        synchronize_device()
                    clean_a = extract_lenient_answer(ans)
                    ext_toks = len(tokenizer.encode(clean_a, add_special_tokens=False)) if clean_a else 0
                    rec = {
                        "uid": item["uid"],
                        "dataset": item["dataset"],
                        "id": item["id"],
                        "answer": ans,
                        "latent_count": tr.latent_steps,
                        "answer_tokens": ext_toks,
                        "generated_sequence_tokens": int(tr.completion_ids.numel()),
                        "latency_s": round(time.perf_counter() - t_item, 4),
                    }
                del inp
            except Exception as exc:
                rec = {
                    "uid": item["uid"],
                    "dataset": item["dataset"],
                    "id": item["id"],
                    "answer": "",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            writer.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if idx % 50 == 0 or idx == len(todo):
                elapsed = max(1e-3, time.monotonic() - t_start)
                print(f"[{utc_now()}] rank={rank} {idx}/{len(todo)} ({idx / elapsed:.2f} it/s)", flush=True)

    if world_size > 1:
        dist.barrier()

    if rank == 0 and args.mode == "eval":
        scorecard = score_evaluation_directory(
            pred_dir=args.output_dir,
            manifest_dir=args.manifest_dir,
            input_jsonl=args.input_jsonl,
            judge_api_base=args.judge_api_base,
            judge_api_key=args.judge_api_key,
            judge_model=args.judge_model,
        )
        (args.output_dir / "scorecard.json").write_text(
            json.dumps(scorecard, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(scorecard, ensure_ascii=False, indent=2), flush=True)

    if world_size > 1:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
