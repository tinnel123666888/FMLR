"""Stage-1 Fused-Latent Alignment Trainer for FMLR.

Jointly optimizes:
  1) Autoregressive latent alignment (`L_lat`) matching emitted continuous hidden
     states against 4096-D fused visual-semantic step embeddings.
  2) Calibrated binary stopping supervision (`L_stop`) over `[<latent>, </latent_end>]`
     at each latent step boundary.
  3) Final answer token cross-entropy (`L_ans`) conditioned on the rolled-out
     continuous latent trajectory.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import sys
import time

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.optim import ZeroRedundancyOptimizer
from transformers import AutoModelForImageTextToText, AutoProcessor

from fmlr.device_utils import init_distributed
from fmlr.latent_policy import LatentActor, LatentPolicyConfig

Image.MAX_IMAGE_PIXELS = None


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def decode_b64_vec(b64_str: str, dtype_str: str = "float16") -> np.ndarray:
    pad = "=" * ((4 - len(b64_str) % 4) % 4)
    raw = base64.b64decode((b64_str + pad).encode("ascii"))
    return np.frombuffer(raw, dtype=np.dtype(dtype_str)).astype(np.float32, copy=True)


def extract_clean_answer(gpt_val: str) -> str:
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", gpt_val, flags=re.DOTALL | re.IGNORECASE)
    ans = match.group(1).strip() if match else gpt_val.strip()
    opt = re.fullmatch(r"(?:the\s+)?(?:correct\s+)?(?:option|answer)\s*(?:is|:)\s*\(?([A-H])\)?", ans, re.I)
    return opt.group(1).upper() if opt else ans


def resolve_path(raw_path: str | Path, base_dir: Path | None) -> Path:
    p = Path(raw_path)
    if p.is_absolute() or base_dir is None:
        return p
    return base_dir / p


def load_training_rows(
    dataset_config: Path | None,
    train_jsonl: Path | None,
    image_root: Path | None,
    seed: int,
) -> list[dict]:
    if (dataset_config is None) == (train_jsonl is None):
        raise ValueError("Provide exactly one of --dataset-config or --train-jsonl")

    specs = []
    if dataset_config is not None:
        cfg_base = dataset_config.resolve().parent
        cfg = json.loads(dataset_config.read_text(encoding="utf-8"))
        for entry in cfg["datasets"]:
            ds_path = resolve_path(entry["path"], image_root or cfg_base)
            folder = entry.get("image_folder")
            ds_img_root = resolve_path(folder, image_root or cfg_base) if folder else image_root
            specs.append((entry.get("name", ds_path.stem), ds_path, ds_img_root, float(entry.get("repeat", 1.0))))
    else:
        specs.append((train_jsonl.stem, train_jsonl, image_root, 1.0))

    all_rows = []
    for name, path, img_folder, repeat in specs:
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                obj = json.loads(line)
                imgs = obj.get("image") or obj.get("images")
                if isinstance(imgs, str):
                    imgs = [imgs]
                if not imgs:
                    continue
                first_img = str(imgs[0])
                if img_folder is not None and not os.path.isabs(first_img):
                    first_img = str(img_folder / first_img)
                obj["image"] = [first_img]
                rows.append(obj)
        if repeat != 1.0 and rows:
            n_target = int(round(len(rows) * repeat))
            rng_local = random.Random(seed + len(all_rows))
            rng_local.shuffle(rows)
            rows = rows * (n_target // len(rows)) + rows[: n_target % len(rows)]
        all_rows.extend(rows)
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[{utc_now()}] Loaded {name}: {len(rows)} samples", flush=True)

    rng = random.Random(seed)
    rng.shuffle(all_rows)
    return all_rows


def allreduce_gradients_bucketed(params: list[torch.nn.Parameter], world_size: int, bucket_bytes: int = 128 * 1024 * 1024) -> None:
    if world_size <= 1:
        return
    bucket = []
    cur_bytes = 0
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        g = p.grad.data
        nb = g.numel() * g.element_size()
        if bucket and cur_bytes + nb > bucket_bytes:
            flat = torch.cat([t.reshape(-1) for t in bucket])
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            flat.div_(float(world_size))
            offset = 0
            for t in bucket:
                n = t.numel()
                t.copy_(flat[offset : offset + n].view_as(t))
                offset += n
            del flat
            bucket = []
            cur_bytes = 0
        bucket.append(g)
        cur_bytes += nb
    if bucket:
        flat = torch.cat([t.reshape(-1) for t in bucket])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.div_(float(world_size))
        offset = 0
        for t in bucket:
            n = t.numel()
            t.copy_(flat[offset : offset + n].view_as(t))
            offset += n
        del flat


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage-1 Fused-Latent Alignment training.")
    parser.add_argument("--init-model", type=Path, required=True, help="Initialized VLM with latent special tokens.")
    parser.add_argument("--dataset-config", type=Path, default=None, help="JSON config listing Stage-1 JSONL splits.")
    parser.add_argument("--train-jsonl", type=Path, default=None, help="Single Stage-1 JSONL file.")
    parser.add_argument("--image-root", type=Path, default=None, help="Base folder for resolving relative image paths.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--save-steps", type=int, default=125)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=8e-6)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=25)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lambda-lat", type=float, default=0.15, help="Weight on fused-latent alignment loss.")
    parser.add_argument("--cos-weight", type=float, default=0.25, help="Cosine distance weight inside L_lat.")
    parser.add_argument("--lambda-stop", type=float, default=0.15, help="Weight on binary stop boundary loss.")
    parser.add_argument("--max-latent-steps", type=int, default=6)
    parser.add_argument("--min-pixels", type=int, default=128 * 28 * 28)
    parser.add_argument("--max-pixels", type=int, default=4096 * 28 * 28)
    parser.add_argument("--max-prompt-tokens", type=int, default=3584)
    parser.add_argument("--unfreeze-merger", action="store_true", help="Also train visual projector/merger parameters.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rank, _local_rank, world_size, device = init_distributed()
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stop_flag = False

    def _on_sig(_signum, _frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    rows = load_training_rows(args.dataset_config, args.train_jsonl, args.image_root, args.seed)
    if len(rows) < world_size * args.grad_accum:
        raise ValueError(f"Dataset size ({len(rows)}) smaller than global batch ({world_size * args.grad_accum})")

    processor = AutoProcessor.from_pretrained(
        str(args.init_model),
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        trust_remote_code=False,
    )
    processor_low = AutoProcessor.from_pretrained(
        str(args.init_model),
        min_pixels=args.min_pixels,
        max_pixels=max(args.min_pixels, args.max_pixels // 2),
        trust_remote_code=False,
    )
    tokenizer = processor.tokenizer

    model = AutoModelForImageTextToText.from_pretrained(
        str(args.init_model),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    )

    vis = getattr(model, "visual", None) or getattr(getattr(model, "model", None), "visual", None)
    if vis is None:
        raise ValueError("Could not locate visual encoder module on VLM")
    for p in model.parameters():
        p.requires_grad = True
    for p in vis.parameters():
        p.requires_grad = False
    if args.unfreeze_merger and hasattr(vis, "merger"):
        for p in vis.merger.parameters():
            p.requires_grad = True

    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.to(device)
    model.train()

    token_ids = {}
    for key, token_str in (
        ("latent_start_id", "<latent_start>"),
        ("latent_token_id", "<latent>"),
        ("latent_end_id", "</latent_end>"),
    ):
        pieces = tokenizer.encode(token_str, add_special_tokens=False)
        if len(pieces) != 1 or pieces[0] == tokenizer.unk_token_id:
            raise ValueError(f"Special token {token_str} missing; run fmlr/init_special_tokens.py first")
        token_ids[key] = pieces[0]

    ans_prefix_ids = tuple(tokenizer.encode("\n<answer>", add_special_tokens=False))
    policy_cfg = LatentPolicyConfig(
        **token_ids,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        answer_prefix_ids=ans_prefix_ids,
        sigma=0.5,
        min_latent_steps=1,
        max_latent_steps=args.max_latent_steps,
        max_answer_tokens=64,
    )
    actor = LatentActor(model, policy_cfg)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    if rank == 0:
        print(f"[{utc_now()}] Stage-1 Ready: world={world_size} trainable_params={n_trainable:,} rows={len(rows)}", flush=True)

    if world_size > 1:
        optimizer = ZeroRedundancyOptimizer(
            trainable_params,
            optimizer_class=torch.optim.AdamW,
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.95),
        )
    else:
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.95),
        )

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        prog = min(1.0, float(step - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps)))
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def build_sample_inputs(row: dict):
        q_txt = row["conversations"][0]["value"].replace("<image>\n", "").replace("<image>", "").strip()
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q_txt}]},
        ]
        im_path = row["image"][0]
        with Image.open(im_path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inp = processor(text=[prompt], images=[rgb], return_tensors="pt")
            if inp["input_ids"].shape[1] > args.max_prompt_tokens:
                prompt_low = processor_low.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inp = processor_low(text=[prompt_low], images=[rgb], return_tensors="pt")
        if inp["input_ids"].shape[1] > args.max_prompt_tokens + 512:
            return None
        return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inp.items()}

    def compute_sample_loss(row: dict):
        inp = build_sample_inputs(row)
        if inp is None:
            return None
        gpt_val = row["conversations"][1]["value"]
        ans_clean = extract_clean_answer(gpt_val)
        gold_ids = tokenizer.encode(ans_clean + "</answer>", add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(gold_ids) > 96:
            gold_ids = gold_ids[:95] + [tokenizer.eos_token_id]

        raw_targets = row["latent_targets"]
        raw_dtypes = row.get("latent_dtypes") or ["float16"] * len(raw_targets)
        k = min(len(raw_targets), args.max_latent_steps)
        if k < 1:
            return None
        z_targets = torch.stack([
            torch.from_numpy(decode_b64_vec(raw_targets[i], raw_dtypes[i])) for i in range(k)
        ]).to(device=device, dtype=torch.float32)

        original, tok_ids, mask, _ = actor._initial_context(inp)
        p0 = tok_ids.shape[1] - 1

        if k == 1:
            init_in = actor._complete_inputs(original, tok_ids, mask)
            init_in["use_cache"] = False
            _, hid0, _ = actor._forward_model(init_in, logits_to_keep=1)
            z_actions = hid0[0, -1:].float()
        else:
            with torch.no_grad():
                prev_mode = model.training
                model.eval()
                try:
                    c_ids = tok_ids.clone()
                    c_mask = mask.clone()
                    c_init = actor._complete_inputs(original, c_ids, c_mask)
                    c_init["use_cache"] = True
                    _, c_hid, cache = actor._forward_model(c_init, logits_to_keep=1)
                    collected = [c_hid[0, -1].float()]
                    for _ in range(k - 1):
                        c_ids = torch.cat((c_ids, c_ids.new_tensor([[policy_cfg.latent_token_id]])), dim=1)
                        c_mask = torch.cat((c_mask, c_mask.new_ones((1, 1))), dim=1)
                        step_in = actor._cached_model_inputs(original, c_ids, c_mask, cache)
                        _, c_hid, cache = actor._forward_model(
                            step_in,
                            latent_positions=c_ids.new_tensor([0]),
                            latent_actions=collected[-1].unsqueeze(0),
                            logits_to_keep=1,
                        )
                        collected.append(c_hid[0, -1].float())
                    z_actions = torch.stack(collected, dim=0)
                    del c_ids, c_mask, c_init, cache, c_hid
                finally:
                    model.train(prev_mode)

        suffix = (
            [policy_cfg.latent_token_id] * k
            + [policy_cfg.latent_end_id]
            + list(ans_prefix_ids)
            + gold_ids[:-1]
        )
        full_ids = torch.cat((tok_ids, tok_ids.new_tensor([suffix])), dim=1)
        full_mask = torch.cat((mask, mask.new_ones((1, len(suffix)))), dim=1)
        lat_pos = torch.arange(p0 + 1, p0 + 1 + k, device=device, dtype=torch.long)

        keep_len = 1 + len(suffix)
        full_in = actor._complete_inputs(original, full_ids, full_mask)
        full_in["use_cache"] = False
        logits, hidden, _ = actor._forward_model(
            full_in,
            latent_positions=lat_pos,
            latent_actions=z_actions,
            logits_to_keep=keep_len,
        )

        pred_latents = hidden[0, :k].float()
        mse_loss = F.mse_loss(pred_latents, z_targets, reduction="none").mean(dim=-1).mean()
        cos_loss = (1.0 - F.cosine_similarity(pred_latents, z_targets, dim=-1)).mean()
        loss_lat = mse_loss + args.cos_weight * cos_loss

        bin_logits = logits[0, 1 : k + 1][:, [policy_cfg.latent_token_id, policy_cfg.latent_end_id]].float()
        stop_targets = torch.zeros(k, dtype=torch.long, device=device)
        stop_targets[-1] = 1
        loss_stop = F.cross_entropy(bin_logits, stop_targets)

        ans_logits = logits[0, -len(gold_ids) :].float()
        gold_tensor = torch.tensor(gold_ids, dtype=torch.long, device=device)
        loss_ans = F.cross_entropy(ans_logits, gold_tensor)

        total_loss = loss_ans + args.lambda_lat * loss_lat + args.lambda_stop * loss_stop
        return total_loss, float(loss_ans.detach()), float(loss_lat.detach()), float(loss_stop.detach()), k

    def save_hf_checkpoint(step: int):
        if world_size > 1:
            dist.barrier()
        ckpt_dir = args.output_dir / f"checkpoint-{step}"
        if rank == 0:
            tmp_dir = args.output_dir / f"checkpoint-{step}_tmp"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            model.config.use_cache = True
            if hasattr(model.config, "text_config"):
                model.config.text_config.use_cache = True
            model.save_pretrained(str(tmp_dir), safe_serialization=True)
            processor.save_pretrained(str(tmp_dir))
            if ckpt_dir.exists():
                shutil.rmtree(ckpt_dir)
            os.replace(tmp_dir, ckpt_dir)
            print(f"[{utc_now()}] Saved Stage-1 checkpoint -> {ckpt_dir}", flush=True)
        if world_size > 1:
            dist.barrier()

    metrics_file = (args.output_dir / "metrics.jsonl").open("a", encoding="utf-8", buffering=1) if rank == 0 else None
    my_rows = rows[rank::world_size]
    cursor = 0
    t_start = time.monotonic()

    for step in range(1, args.max_steps + 1):
        if stop_flag:
            break
        optimizer.zero_grad(set_to_none=True)
        step_ans = step_lat = step_stop = step_k = 0.0
        valid_micro = 0

        for _ in range(args.grad_accum):
            out = None
            for _ in range(5):
                row = my_rows[cursor % len(my_rows)]
                cursor += 1
                try:
                    out = compute_sample_loss(row)
                    if out is not None and torch.isfinite(out[0]):
                        break
                except Exception as exc:
                    print(f"[{utc_now()}] WARN rank={rank} sample skip: {type(exc).__name__}: {exc}", flush=True)
                    out = None
            if out is None:
                continue

            loss, l_ans, l_lat, l_stop, k_used = out
            (loss / float(args.grad_accum)).backward()
            step_ans += l_ans
            step_lat += l_lat
            step_stop += l_stop
            step_k += k_used
            valid_micro += 1

        allreduce_gradients_bucketed(trainable_params, world_size)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0))
        optimizer.step()
        scheduler.step()

        stats = torch.tensor([step_ans, step_lat, step_stop, step_k, float(valid_micro)], dtype=torch.float32, device=device)
        if world_size > 1:
            dist.all_reduce(stats)
        tot_valid = max(1.0, float(stats[4].item()))
        if rank == 0 and (step == 1 or step % 5 == 0 or step % args.save_steps == 0):
            rec = {
                "utc": utc_now(),
                "step": step,
                "max_steps": args.max_steps,
                "lr": round(scheduler.get_last_lr()[0], 9),
                "loss_ans": round(float(stats[0].item()) / tot_valid, 4),
                "loss_lat": round(float(stats[1].item()) / tot_valid, 4),
                "loss_stop": round(float(stats[2].item()) / tot_valid, 4),
                "mean_k": round(float(stats[3].item()) / tot_valid, 2),
                "grad_norm": round(grad_norm, 4),
                "elapsed_s": round(time.monotonic() - t_start, 1),
            }
            print("STAGE1_STEP " + json.dumps(rec, ensure_ascii=False), flush=True)
            metrics_file.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if step % args.save_steps == 0 or step == args.max_steps:
            save_hf_checkpoint(step)

    if metrics_file:
        metrics_file.close()
    if world_size > 1:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
