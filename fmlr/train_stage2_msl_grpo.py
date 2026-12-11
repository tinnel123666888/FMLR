"""Stage-2 Minimum Sufficient Latent GRPO (MSL-GRPO) Trainer for FMLR.

Jointly optimizes continuous Gaussian latent actions, binary `<latent>` / `</latent_end>`
stopping decisions, and discrete `<answer>` tokens under the composite MSL-GRPO reward (Eq. 5):
  R_i = C_i * (1 + lambda_suf * S_i) - lambda_len * ((O_i - 1) / B) - gamma_abs * E_i
with KL regularization against the frozen Stage-1 policy via `model.disable_adapter()`
and optional Best-of-G positive-trajectory anchoring (`--pos-sft-weight`).
"""
from __future__ import annotations

import argparse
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
from peft import LoraConfig, get_peft_model
from PIL import Image, ImageOps
import torch
import torch.distributed as dist
from transformers import AutoModelForImageTextToText, AutoProcessor

from fmlr.device_utils import empty_cache, init_distributed
from fmlr.latent_policy import (
    LatentActor,
    LatentPolicyConfig,
    bernoulli_kl,
    categorical_kl,
    gaussian_kl,
)

Image.MAX_IMAGE_PIXELS = None


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def normalize_answer(raw: str) -> str:
    text = re.sub(r"(?:(?:<\|im_end\|>|<\|endoftext\|>)\s*)+$", "", str(raw or "").strip()).strip()
    if re.search(r"</?answer\b", text, flags=re.I):
        if len(re.findall(r"<answer>", text, flags=re.I)) != 1 or len(re.findall(r"</answer>", text, flags=re.I)) != 1:
            return ""
        match = re.fullmatch(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.S | re.I)
        if not match:
            return ""
        text = match.group(1).strip()
    if not text or re.search(r"<\|[^>]*>|</?(?:answer|latent|think)\b", text, flags=re.I):
        return ""
    text = text.rstrip(".。").strip()
    opt = re.fullmatch(r"(?:\(([A-F])\)|\[([A-F])\]|([A-F])[.):]?)", text, flags=re.I)
    if opt:
        return next(g.upper() for g in opt.groups() if g)
    return re.sub(r"\s+", " ", text).casefold()


ABSTAIN_OPTION_RE = re.compile(
    r"\b(?:none of the above|none of these|not present|not shown|not visible|"
    r"cannot be determined|can't be determined|unanswerable|insufficient information|"
    r"not in the image|no such|not applicable|n/a|unknown|neither)\b",
    flags=re.I,
)


def parse_question_option_texts(question: str) -> dict[str, str]:
    found = re.findall(r"(?:^|\n|\s{2,})\s*(?:\(([A-F])\)|([A-F])[.):]\s+)([^\n]+)", question, flags=re.I)
    out: dict[str, str] = {}
    for g1, g2, txt in found:
        letter = (g1 or g2).upper()
        norm_txt = re.sub(r"\s+", " ", txt.strip().rstrip(".。")).casefold()
        if norm_txt:
            out[letter] = norm_txt
    return out


def option_e_is_abstention(question: str) -> bool:
    e_txt = parse_question_option_texts(question).get("E", "")
    return bool(e_txt and ABSTAIN_OPTION_RE.search(e_txt))


def resolve_predicted_choice_letter(pred_raw: str, question: str = "") -> str:
    p = normalize_answer(pred_raw)
    if len(p) == 1 and p in "ABCDEF":
        return p
    if question and len(p) >= 1:
        opt_map = parse_question_option_texts(question)
        matched = [ch for ch, otxt in opt_map.items() if p == otxt]
        if len(matched) == 1:
            return matched[0]
    return ""


def is_correct_train(pred_raw: str, gold_raw: str, question: str = "") -> bool:
    p = normalize_answer(pred_raw)
    g = normalize_answer(gold_raw)
    if not p or not g:
        return False
    if p == g:
        return True
    if question and len(g) == 1 and g in "ABCDEF":
        if resolve_predicted_choice_letter(pred_raw, question) == g:
            return True
    return False


def extract_mcq_choices(question: str, gold: str, tokenizer) -> dict[str, tuple[int, ...]] | None:
    g = gold.strip().upper().strip("(). ")
    if len(g) != 1 or g not in "ABCDEF":
        return None
    found = sorted(set(re.findall(r"(?:^|\n|\s)(?:\(([A-F])\)|([A-F])[.)]\s)", question)))
    letters = sorted({x for pair in found for x in pair if x})
    if len(letters) < 2 or g not in letters:
        letters = ["A", "B", "C", "D"] if g in "ABCD" else ["A", "B", "C", "D", "E"]
    out = {}
    for ch in letters:
        ids = tokenizer.encode(ch, add_special_tokens=False)
        if len(ids) != 1:
            return None
        out[ch] = (int(ids[0]),)
    return out if len(set(out.values())) == len(out) else None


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
            off = 0
            for t in bucket:
                n = t.numel()
                t.copy_(flat[off : off + n].view_as(t))
                off += n
            del flat
            bucket = []
            cur_bytes = 0
        bucket.append(g)
        cur_bytes += nb
    if bucket:
        flat = torch.cat([t.reshape(-1) for t in bucket])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.div_(float(world_size))
        off = 0
        for t in bucket:
            n = t.numel()
            t.copy_(flat[off : offset_end(off, n)].view_as(t))
            off += n
        del flat


def offset_end(off: int, n: int) -> int:
    return off + n


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage-2 MSL-GRPO reinforcement learning.")
    parser.add_argument("--base-model", type=Path, required=True, help="Stage-1 FMLR checkpoint.")
    parser.add_argument("--train-jsonl", type=Path, required=True, help="Stage-2 non-flat RL prompt JSONL.")
    parser.add_argument("--image-root", type=Path, default=None, help="Base folder for relative image paths.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=240)
    parser.add_argument("--save-steps", type=int, default=60)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--num-generations", type=int, default=8, help="Group size G.")
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-merger", action="store_true", help="Also adapt visual merger linear layers.")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup-steps", type=int, default=15)
    parser.add_argument("--beta-kl", type=float, default=0.04)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--sigma", type=float, default=0.35)
    parser.add_argument("--tau-suf", type=float, default=0.70, help="Sufficiency confidence threshold tau.")
    parser.add_argument("--lambda-suf", type=float, default=0.30, help="Minimum sufficient latent bonus weight.")
    parser.add_argument("--lambda-len", type=float, default=0.05, help="Per-unit latent step cost weight.")
    parser.add_argument("--false-abstain-penalty", type=float, default=0.40, help="Penalty gamma_abs for spurious option-E abstention on 5-choice items.")
    parser.add_argument("--pos-sft-weight", type=float, default=0.12, help="Best-of-G positive-trajectory anchor weight lambda_pos.")
    parser.add_argument("--continue-logit-bias", type=float, default=3.82, help="Calibrated early continuation shift b_cont for k < 3.")
    parser.add_argument("--rollout-temp", type=float, default=1.0)
    parser.add_argument("--min-latent-steps", type=int, default=1)
    parser.add_argument("--max-latent-steps", type=int, default=8)
    parser.add_argument("--min-pixels", type=int, default=128 * 28 * 28)
    parser.add_argument("--max-pixels", type=int, default=4096 * 28 * 28)
    parser.add_argument("--max-prompt-tokens", type=int, default=3584)
    parser.add_argument("--full-replay", action="store_true", help="Use full-sequence replay with gradient checkpointing.")
    parser.add_argument("--save-merged", action="store_true", help="Export standalone merged HF weights at the end.")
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

    all_rows = []
    for line in args.train_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        im_path = str(row["image"][0] if isinstance(row["image"], list) else row["image"])
        if args.image_root is not None and not os.path.isabs(im_path):
            im_path = str(args.image_root / im_path)
        row["image"] = im_path
        all_rows.append(row)

    rng = random.Random(args.seed)
    rng.shuffle(all_rows)
    my_rows = all_rows[rank::world_size]

    processor = AutoProcessor.from_pretrained(
        str(args.base_model), min_pixels=args.min_pixels, max_pixels=args.max_pixels, trust_remote_code=False
    )
    processor_low = AutoProcessor.from_pretrained(
        str(args.base_model),
        min_pixels=args.min_pixels,
        max_pixels=max(args.min_pixels, args.max_pixels // 2),
        trust_remote_code=False,
    )
    tokenizer = processor.tokenizer

    base = AutoModelForImageTextToText.from_pretrained(
        str(args.base_model),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    )
    suffixes = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    targets = [
        name for name, mod in base.named_modules()
        if (
            ("language_model" in name and name.rsplit(".", 1)[-1] in suffixes)
            or (args.lora_merger and ("visual.merger" in name or "deepstack_merger_list" in name) and isinstance(mod, torch.nn.Linear))
        )
    ]
    if not targets:
        raise ValueError("No language_model linear targets found for LoRA")

    model = get_peft_model(
        base,
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            target_modules=targets,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    if args.full_replay:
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
        if len(pieces) != 1:
            raise ValueError(f"Missing single-token {token_str}")
        token_ids[key] = pieces[0]

    ans_pref = "\n<answer>"
    policy_cfg = LatentPolicyConfig(
        **token_ids,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        answer_prefix_ids=tuple(tokenizer.encode(ans_pref, add_special_tokens=False)),
        sigma=args.sigma,
        min_latent_steps=args.min_latent_steps,
        max_latent_steps=args.max_latent_steps,
        max_answer_tokens=48,
        temperature=args.rollout_temp,
        stop_temperature=1.0,
        use_cache=True,
        replay_mode="full" if args.full_replay else "sequential",
        continue_logit_bias=args.continue_logit_bias,
    )
    actor = LatentActor(model, policy_cfg)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if world_size > 1:
        for p in trainable_params:
            dist.broadcast(p.data, src=0)
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    def lr_scale(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        prog = min(1.0, float(step - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed * 101 + rank)

    def build_inputs(row: dict):
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": row["question"]}]},
        ]
        with Image.open(row["image"]) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inp = processor(text=[prompt], images=[rgb], return_tensors="pt")
            if inp["input_ids"].shape[1] > args.max_prompt_tokens:
                prompt_low = processor_low.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inp = processor_low(text=[prompt_low], images=[rgb], return_tensors="pt")
        if inp["input_ids"].shape[1] > args.max_prompt_tokens + 512:
            return None
        return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inp.items()}

    def compute_group_rewards(row: dict, trajs: list) -> tuple[list[float], list[bool]]:
        gold = str(row["answer"]).strip()
        q_text = str(row["question"])
        choice_ids = extract_mcq_choices(q_text, gold, tokenizer)
        gold_letter = gold.upper().strip("(). ")
        has_e_opt = option_e_is_abstention(q_text)
        budget = float(max(args.max_latent_steps, 1))
        rewards, corrects = [], []

        for tr in trajs:
            ans_txt = ans_pref + tokenizer.decode(tr.answer_ids, skip_special_tokens=False)
            ok = is_correct_train(ans_txt, gold, q_text)
            corrects.append(ok)
            k = tr.latent_steps
            k_star = None

            if ok and choice_ids is not None and gold_letter in choice_ids and k >= 1 and args.lambda_suf > 0:
                try:
                    probs_by_prefix = actor.probe_prefix_options(tr, choice_ids)
                    suf_steps = [idx + 1 for idx, d in enumerate(probs_by_prefix) if d.get(gold_letter, 0.0) >= args.tau_suf]
                    if suf_steps:
                        k_star = suf_steps[0]
                except Exception:
                    k_star = None

            suf_bonus = (1.0 - abs(k - k_star) / budget) if (ok and k_star is not None) else 0.0
            false_abstain = 0.0
            if (not ok) and args.false_abstain_penalty > 0 and has_e_opt and gold_letter in ("A", "B", "C", "D"):
                if resolve_predicted_choice_letter(ans_txt, q_text) == "E":
                    false_abstain = 1.0

            r = (
                (1.0 if ok else 0.0) * (1.0 + args.lambda_suf * suf_bonus)
                - args.lambda_len * (float(max(0, k - 1)) / budget)
                - args.false_abstain_penalty * false_abstain
            )
            rewards.append(r)

        return rewards, corrects

    def save_checkpoint(step: int):
        if world_size > 1:
            dist.barrier()
        if rank == 0:
            ckpt = args.output_dir / f"checkpoint-{step}"
            ckpt.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ckpt / "adapter"), safe_serialization=True)
            processor.save_pretrained(str(ckpt / "adapter"))
            print(f"[{utc_now()}] Saved Stage-2 adapter -> {ckpt / 'adapter'}", flush=True)
        if world_size > 1:
            dist.barrier()

    metrics_fh = (args.output_dir / "metrics.jsonl").open("a", encoding="utf-8", buffering=1) if rank == 0 else None
    cursor = 0
    t_start = time.monotonic()
    hidden_dim = int(model.get_input_embeddings().weight.shape[1])

    for step in range(1, args.max_steps + 1):
        if stop_flag:
            break
        optimizer.zero_grad(set_to_none=True)
        step_acc = step_rew = step_kl = step_k = step_nonflat = 0.0
        valid_groups = 0

        for _ in range(args.grad_accum):
            chosen = None
            for _ in range(3):
                row = my_rows[cursor % len(my_rows)]
                cursor += 1
                try:
                    inp = build_inputs(row)
                    if inp is None:
                        continue
                    trajs = actor.rollout(inp, num_generations=args.num_generations, deterministic=False, generator=gen)
                    rewards, corrects = compute_group_rewards(row, trajs)
                    del inp
                    rew_t = torch.tensor(rewards, dtype=torch.float32)
                    chosen = (row, trajs, rew_t, corrects)
                    if any(corrects) and float(rew_t.std().item()) > 1e-4:
                        break
                except Exception as exc:
                    print(f"[{utc_now()}] WARN rank={rank} rollout skip: {type(exc).__name__}: {exc}", flush=True)

            if chosen is None:
                continue

            row, trajs, rew_t, corrects = chosen
            std = float(rew_t.std().item())
            nonflat = 1.0 if (any(corrects) and std > 1e-4) else 0.0
            advs = ((rew_t - rew_t.mean()) / (std + 1e-5)).tolist() if nonflat else [0.0] * len(trajs)
            best_pos_idx = (
                max((i for i, ok in enumerate(corrects) if ok), key=lambda i: float(rew_t[i].item()))
                if (args.pos_sft_weight > 0 and any(corrects))
                else -1
            )

            group_kl = 0.0
            n_g = len(trajs)
            mean_group_k = sum(tr.latent_steps for tr in trajs) / float(n_g)
            oom_hit = False

            for g_idx, (tr, adv) in enumerate(zip(trajs, advs)):
                try:
                    if args.full_replay:
                        with torch.no_grad(), model.disable_adapter():
                            model.eval()
                            ref_scores = actor.score_full(tr)
                        with torch.no_grad():
                            model.eval()
                            old = actor.score_full(tr).detached_cpu()
                        model.train()
                        cur_scores = actor.score_full(tr)
                    else:
                        with torch.no_grad(), model.disable_adapter():
                            ref_scores = actor.score_sequential(tr)
                        cur_scores = actor(tr)
                        old = tr.old_scores

                    ref_lat_means = ref_scores.latent_means.detach()
                    ref_stop_probs = ref_scores.stop_probs.detach()
                    ref_ans_logits = ref_scores.answer_logits.detach() if ref_scores.answer_logits is not None else None
                    del ref_scores

                    pg_terms = []
                    if cur_scores.latent_logps.numel() > 0:
                        dim_scale = 1.0 / math.sqrt(float(hidden_dim))
                        lr_lat = ((cur_scores.latent_logps - old.latent_logps.to(device)) * dim_scale).clamp(-5.0, 5.0).exp()
                        pg_lat = torch.minimum(lr_lat * adv, lr_lat.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv)
                        pg_terms.append(pg_lat.mean())
                    if cur_scores.stop_logps.numel() > 0:
                        lr_stop = (cur_scores.stop_logps - old.stop_logps.to(device)).clamp(-5.0, 5.0).exp()
                        pg_stop = torch.minimum(lr_stop * adv, lr_stop.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv)
                        pg_terms.append(pg_stop.mean())
                    if cur_scores.answer_logps.numel() > 0:
                        lr_ans = (cur_scores.answer_logps - old.answer_logps.to(device)).clamp(-5.0, 5.0).exp()
                        pg_ans = torch.minimum(lr_ans * adv, lr_ans.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv)
                        pg_terms.append(pg_ans.mean())

                    pg_loss = -torch.stack(pg_terms).mean() if pg_terms else (cur_scores.answer_logps.sum() * 0.0)

                    kl_terms = []
                    if cur_scores.latent_means.numel() > 0:
                        kl_terms.append(gaussian_kl(cur_scores.latent_means, ref_lat_means, args.sigma).mean() / float(hidden_dim))
                    if cur_scores.stop_probs.numel() > 0:
                        kl_terms.append(bernoulli_kl(cur_scores.stop_probs, ref_stop_probs).mean())
                    if cur_scores.answer_logits is not None and ref_ans_logits is not None:
                        kl_terms.append(categorical_kl(cur_scores.answer_logits, ref_ans_logits).mean())
                    kl_val = torch.stack(kl_terms).mean() if kl_terms else torch.tensor(0.0, device=device)

                    traj_loss = pg_loss + args.beta_kl * kl_val
                    if g_idx == best_pos_idx and args.pos_sft_weight > 0:
                        sft_term = -cur_scores.answer_logps.mean()
                        if cur_scores.stop_logps.numel() > 0:
                            sft_term = sft_term - 0.25 * cur_scores.stop_logps.mean()
                        traj_loss = traj_loss + args.pos_sft_weight * sft_term
                    (traj_loss / float(args.grad_accum * n_g)).backward()
                    group_kl += float(kl_val.detach().item())
                    del cur_scores, ref_lat_means, ref_stop_probs, ref_ans_logits, pg_loss, kl_val, traj_loss
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower():
                        print(f"[{utc_now()}] WARN rank={rank} OOM at g_idx={g_idx}, clearing cache", flush=True)
                        oom_hit = True
                        empty_cache()
                        break
                    raise
            del trajs
            empty_cache()
            if oom_hit:
                continue

            step_acc += sum(corrects) / float(n_g)
            step_rew += float(rew_t.mean().item())
            step_kl += group_kl / float(n_g)
            step_k += mean_group_k
            step_nonflat += nonflat
            valid_groups += 1

        allreduce_gradients_bucketed(trainable_params, world_size)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0))
        optimizer.step()
        scheduler.step()

        st = torch.tensor(
            [step_acc, step_rew, step_kl, step_k, step_nonflat, float(valid_groups)],
            dtype=torch.float32,
            device=device,
        )
        if world_size > 1:
            dist.all_reduce(st)
        denom = max(1.0, float(st[5].item()))
        if rank == 0 and (step == 1 or step % 5 == 0 or step % args.save_steps == 0):
            rec = {
                "utc": utc_now(),
                "step": step,
                "max_steps": args.max_steps,
                "lr": round(scheduler.get_last_lr()[0], 9),
                "rollout_acc": round(float(st[0].item()) / denom, 4),
                "mean_reward": round(float(st[1].item()) / denom, 4),
                "mean_kl": round(float(st[2].item()) / denom, 5),
                "mean_latent_k": round(float(st[3].item()) / denom, 3),
                "nonflat_rate": round(float(st[4].item()) / denom, 3),
                "grad_norm": round(grad_norm, 4),
                "elapsed_s": round(time.monotonic() - t_start, 1),
            }
            print("STAGE2_STEP " + json.dumps(rec, ensure_ascii=False), flush=True)
            metrics_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if step % args.save_steps == 0 or step == args.max_steps:
            save_checkpoint(step)

    if metrics_fh:
        metrics_fh.close()

    if args.save_merged:
        if world_size > 1:
            dist.barrier()
        if rank == 0:
            merged_dir = args.output_dir / "merged"
            if merged_dir.exists():
                shutil.rmtree(merged_dir)
            merged_dir.mkdir(parents=True, exist_ok=True)
            merged_model = model.merge_and_unload()
            merged_model.config.use_cache = True
            if hasattr(merged_model.config, "text_config"):
                merged_model.config.text_config.use_cache = True
            merged_model.save_pretrained(str(merged_dir), safe_serialization=True)
            processor.save_pretrained(str(merged_dir))
            print(f"[{utc_now()}] Exported standalone merged model -> {merged_dir}", flush=True)
        if world_size > 1:
            dist.barrier()

    if world_size > 1:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
