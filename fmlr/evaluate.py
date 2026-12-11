"""Multi-GPU adaptive latent rollout and evaluation for FMLR.

Supports:
  - `--eval-preset main_highres` (default): Paper Table 1/2/3 high-resolution protocol
    (`min_pixels=2,408,448`, `max_pixels=16,777,216`, `b_cont=3.82`, and uncertainty-gated
    hybrid local crop re-verification at `p_max < 0.93` closed-set / `< 0.97` five-choice).
  - `--eval-preset paired_4mp`: Paper Table 4/5/12/14 matched 4MP protocol
    (`min_pixels=100,352`, `max_pixels=4,014,080`, `b_cont=3.82`, no crop zoom, synchronized timers).
  - `--mode passk`: stochastic `G`-trajectory rollout for non-flat Stage-2 RL prompt mining.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import re
import sys
import time

from PIL import Image, ImageOps
import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoProcessor

from fmlr.device_utils import init_distributed, synchronize_device
from fmlr.latent_policy import LatentActor, LatentPolicyConfig
from fmlr.scoring import DEFAULT_DATASETS, extract_lenient_answer, score_evaluation_directory

Image.MAX_IMAGE_PIXELS = None

_ABSTAIN_KEYWORDS = (
    "does not feature",
    "doesn't feature",
    "none of the above",
    "all the above answers are wrong",
    "cannot be determined",
    "not visible",
    "not shown",
    "unable to determine",
    "not present",
)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def load_eval_items(
    manifest_dir: Path | None,
    input_jsonl: Path | None,
    image_root: Path | None,
    datasets: tuple[str, ...] = DEFAULT_DATASETS,
    allow_partial_benchmarks: bool = False,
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
        missing = [ds for ds in datasets if not (manifest_dir / f"{ds}.jsonl").is_file()]
        if missing and not allow_partial_benchmarks:
            raise FileNotFoundError(
                f"Missing benchmark manifests in {manifest_dir}: {missing}. "
                "Pass --allow-partial-benchmarks to evaluate a subset."
            )
        for ds in datasets:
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


def maybe_hybrid_crop_reverify(
    *,
    actor: LatentActor,
    model,
    processor,
    proc_zoom,
    tokenizer,
    token_ids: dict[str, int],
    ans_pref_ids: tuple[int, ...],
    item: dict,
    inp: dict,
    traj,
    ans_raw: str,
    answer_prefix: str,
    system_message: str,
    device: torch.device,
    zoom_mode: str,
    open5_gate: float,
    open5_weight: float,
    closed_gate: float,
    closed_weight: float,
    zoom_min_pixels: int,
) -> str:
    """Uncertainty-gated hybrid local crop re-verification (Appendix E, Table 13)."""
    if zoom_mode == "none" or open5_gate <= 0 or len(item["images"]) != 1:
        return ans_raw

    q_clean = item["question"].replace("<image>\n", "").replace("<image>", "").strip()
    found_opts = re.findall(r"(?:^|\n|\s{2,})\s*(?:\(([A-Fa-f])\)|([A-Fa-f])\s*[.):]\s*)([^\n]*)", q_clean)
    opt_texts = {(g1 or g2).upper(): otxt.strip().lower() for g1, g2, otxt in found_opts}
    letters = sorted(opt_texts.keys())
    if len(letters) < 2:
        return ans_raw

    p_top1 = float(traj.old_scores.answer_logps[0].exp().item()) if traj.old_scores.answer_logps.numel() > 0 else 1.0
    abstain_set = {ch for ch, txt in opt_texts.items() if any(kw in txt for kw in _ABSTAIN_KEYWORDS)}
    ans_m = re.search(r"<answer>\s*[\(\[]?([A-Fa-f])\b", ans_raw, re.I)
    pred_init = ans_m.group(1).upper() if ans_m else ""
    is_open5 = (len(letters) >= 5) or (len(abstain_set) > 0)
    is_af = (zoom_mode == "attn_fine") or (zoom_mode == "hybrid" and is_open5)
    eff_gate = closed_gate if (zoom_mode == "hybrid" and not is_open5 and closed_gate >= 0) else open5_gate
    eff_lam = closed_weight if (zoom_mode == "hybrid" and not is_open5 and closed_weight >= 0) else open5_weight

    if not ((p_top1 < eff_gate) or (is_af and pred_init in abstain_set)):
        return ans_raw

    opt_tok_ids = [tokenizer.encode(ch, add_special_tokens=False)[0] for ch in letters]

    def _latent_opt_probs(pil_rgb, is_subcrop: bool = False, precomputed_inp: dict | None = None, capture_attn: bool = False):
        if precomputed_inp is not None:
            v_inp = precomputed_inp
        else:
            p_use = proc_zoom if (is_subcrop and proc_zoom is not None) else processor
            msgs = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q_clean}]},
            ]
            pr = p_use.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            v_inp = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in p_use(text=[pr], images=[pil_rgb], return_tensors="pt").items()}

        orig, t_ids, t_mask, _ = actor._initial_context(v_inp)
        c_in = actor._complete_inputs(orig, t_ids, t_mask)
        c_in["use_cache"] = True
        _, hid, cache = actor._forward_model(c_in, logits_to_keep=1)
        last_h = hid[0, -1].float()

        hmap_2d = None
        vis_idx = None
        h_grid = w_grid = 0
        if capture_attn and "image_grid_thw" in v_inp:
            thw = v_inp["image_grid_thw"][0].tolist()
            m_sz = int(getattr(getattr(model.config, "vision_config", None), "spatial_merge_size", 2))
            h_grid, w_grid = int(thw[1]) // m_sz, int(thw[2]) // m_sz
            img_tok_id = int(getattr(model.config, "image_token_id", 151655))
            vis_idx = (v_inp["input_ids"][0] == img_tok_id).nonzero(as_tuple=False).squeeze(-1)
            if int(thw[0]) != 1 or vis_idx.numel() != h_grid * w_grid or h_grid < 4 or w_grid < 4:
                vis_idx = None

        orig_sdpa = F.scaled_dot_product_attention
        attn_acc = torch.zeros((vis_idx.numel(),), device=device, dtype=torch.float32) if vis_idx is not None else None
        n_layers = int(getattr(getattr(model.config, "text_config", model.config), "num_hidden_layers", 36))
        l_lo, l_hi = max(0, n_layers // 2 - 2), min(n_layers - 1, (3 * n_layers) // 4 + 2)
        layer_cnt = [0]

        def _wrapped_sdpa(q_t, k_t, v_t, *s_args, **s_kwargs):
            li = layer_cnt[0]
            layer_cnt[0] += 1
            if attn_acc is not None and l_lo <= li <= l_hi and q_t.ndim == 4 and q_t.shape[-2] == 1 and k_t.shape[-2] > int(vis_idx[-1].item()):
                qf = q_t[:, :, -1:, :].float()
                kv = k_t[:, :, vis_idx, :].float()
                if qf.shape[1] != kv.shape[1] and kv.shape[1] > 0:
                    kv = kv.repeat_interleave(qf.shape[1] // kv.shape[1], dim=1)
                sc = s_kwargs.get("scale") or (qf.shape[-1] ** -0.5)
                aw = torch.softmax(torch.matmul(qf, kv.transpose(-2, -1)) * sc, dim=-1)
                attn_acc.add_(aw.mean(dim=1).reshape(-1))
            return orig_sdpa(q_t, k_t, v_t, *s_args, **s_kwargs)

        sdpa_mod = sys.modules.get("transformers.integrations.sdpa_attention")
        orig_mod_sdpa = getattr(sdpa_mod, "scaled_dot_product_attention", None) if sdpa_mod is not None else None
        try:
            if attn_acc is not None:
                F.scaled_dot_product_attention = _wrapped_sdpa
                if orig_mod_sdpa is not None:
                    setattr(sdpa_mod, "scaled_dot_product_attention", _wrapped_sdpa)
            c_ids = torch.cat((t_ids, t_ids.new_tensor([[token_ids["latent_token_id"]]])), dim=1)
            c_mask = torch.cat((t_mask, t_mask.new_ones((1, 1))), dim=1)
            s_in = actor._cached_model_inputs(orig, c_ids, c_mask, cache)
            layer_cnt[0] = 0
            _, _, cache = actor._forward_model(s_in, latent_positions=c_ids.new_tensor([0]), latent_actions=last_h.unsqueeze(0), logits_to_keep=1)
            tail = [token_ids["latent_end_id"], *ans_pref_ids]
            lgt = None
            for tk_i, tk in enumerate(tail):
                c_ids = torch.cat((c_ids, c_ids.new_tensor([[tk]])), dim=1)
                c_mask = torch.cat((c_mask, c_mask.new_ones((1, 1))), dim=1)
                s_in = actor._cached_model_inputs(orig, c_ids, c_mask, cache)
                layer_cnt[0] = 0 if tk_i == len(tail) - 1 else 9999
                lgt, _, cache = actor._forward_model(s_in, logits_to_keep=1)
        finally:
            F.scaled_dot_product_attention = orig_sdpa
            if orig_mod_sdpa is not None:
                setattr(sdpa_mod, "scaled_dot_product_attention", orig_mod_sdpa)

        if attn_acc is not None and float(attn_acc.sum().item()) > 0:
            hmap_2d = attn_acc.detach().reshape(1, 1, h_grid, w_grid)
        probs = F.softmax(lgt[0, -1, opt_tok_ids].float(), dim=-1).cpu().tolist()
        return dict(zip(letters, probs)), hmap_2d

    def _peak_crop_box(hm_2d, frac: float, w_px: int, h_px: int):
        hg, wg = hm_2d.shape[-2], hm_2d.shape[-1]
        kh = max(1, min(hg, int(round(hg * frac))))
        kw = max(1, min(wg, int(round(wg * frac))))
        pooled = F.avg_pool2d(hm_2d, kernel_size=(kh, kw), stride=1)
        flat_idx = int(pooled.reshape(-1).argmax().item())
        iy, ix = divmod(flat_idx, int(pooled.shape[-1]))
        cy = (iy + 0.5 * kh) / float(hg) * h_px
        cx = (ix + 0.5 * kw) / float(wg) * w_px
        bw = max(min(w_px, 336), int(round(w_px * frac)))
        bh = max(min(h_px, 336), int(round(h_px * frac)))
        x0 = max(0, min(w_px - bw, int(round(cx - 0.5 * bw))))
        y0 = max(0, min(h_px - bh, int(round(cy - 0.5 * bh))))
        return (x0, y0, x0 + bw, y0 + bh), iy, ix, kh, kw

    with Image.open(item["images"][0]) as im0:
        rgb0 = ImageOps.exif_transpose(im0).convert("RGB")
        w0, h0 = rgb0.size
        if w0 * h0 < zoom_min_pixels:
            return ans_raw
        p_full, hmap0 = _latent_opt_probs(rgb0, is_subcrop=False, precomputed_inp=inp, capture_attn=is_af)
        cw, ch_h = int(w0 * 0.62), int(h0 * 0.62)
        five_crop = [
            (0, 0, cw, ch_h),
            (w0 - cw, 0, w0, ch_h),
            (0, h0 - ch_h, cw, h0),
            (w0 - cw, h0 - ch_h, w0, h0),
            ((w0 - cw) // 2, (h0 - ch_h) // 2, (w0 + cw) // 2, (h0 + ch_h) // 2),
        ]
        if is_af:
            boxes = []
            if hmap0 is not None:
                b1, iy1, ix1, kh1, kw1 = _peak_crop_box(hmap0, 0.28, w0, h0)
                boxes.append(b1)
                hm2 = hmap0.clone()
                hm2[:, :, max(0, iy1 - kh1 // 2) : min(hm2.shape[-2], iy1 + kh1 + kh1 // 2), max(0, ix1 - kw1 // 2) : min(hm2.shape[-1], ix1 + kw1 + kw1 // 2)] = 0.0
                if float(hm2.sum().item()) > 0:
                    b2, *_ = _peak_crop_box(hm2, 0.28, w0, h0)
                    boxes.append(b2)
                cov_boxes = five_crop
            else:
                tw, th = int(w0 * 0.42), int(h0 * 0.42)
                xs = [0, (w0 - tw) // 2, w0 - tw]
                ys = [0, (h0 - th) // 2, h0 - th]
                cov_boxes = [(x, y, x + tw, y + th) for y in ys for x in xs]
            for cb in cov_boxes:
                if cb not in boxes:
                    boxes.append(cb)
        else:
            boxes = five_crop

        crop_ps = [_latent_opt_probs(rgb0.crop(bx), is_subcrop=True)[0] for bx in boxes]
        lam = float(eff_lam)
        scores_opt = {}
        for ch in letters:
            if ch in abstain_set and is_af:
                scores_opt[ch] = (1.0 - lam) * p_full[ch] + lam * min(cp[ch] for cp in crop_ps)
            elif ch in abstain_set:
                scores_opt[ch] = p_full[ch]
            else:
                scores_opt[ch] = (1.0 - lam) * p_full[ch] + lam * max(cp[ch] for cp in crop_ps)
        best_ch = max(letters, key=lambda c: scores_opt[c])
        return f"{answer_prefix.strip()}{best_ch}</answer><|im_end|>"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate FMLR checkpoints with adaptive latent rollout.")
    parser.add_argument("--model-path", type=str, required=True, help="HuggingFace model ID or local checkpoint directory.")
    parser.add_argument("--adapter-path", type=Path, default=None, help="Optional PEFT LoRA adapter directory.")
    parser.add_argument("--manifest-dir", type=Path, default=None, help="Directory containing <benchmark>.jsonl files.")
    parser.add_argument("--input-jsonl", type=Path, default=None, help="Single evaluation or screening JSONL file.")
    parser.add_argument("--image-root", type=Path, default=None, help="Root directory for relative image paths.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["eval", "passk"], default="eval")
    parser.add_argument(
        "--eval-preset",
        choices=["main_highres", "paired_4mp", "custom"],
        default="main_highres",
        help="Paper inference preset: 'main_highres' (Tables 1-3) or 'paired_4mp' (Tables 4-5, 12, 14).",
    )
    parser.add_argument("--min-latent-steps", type=int, default=1)
    parser.add_argument("--max-latent-steps", type=int, default=8)
    parser.add_argument("--max-answer-tokens", type=int, default=64)
    parser.add_argument("--continue-logit-bias", type=float, default=None, help="Early continuation logit shift b_cont (default 3.82).")
    parser.add_argument("--min-pixels", type=int, default=None)
    parser.add_argument("--max-pixels", type=int, default=None)
    parser.add_argument("--latent-zoom-mode", choices=["none", "hybrid", "attn_fine"], default=None)
    parser.add_argument("--latent-zoom-gate", type=float, default=None, help="Five-choice uncertainty gate (default 0.97 in main_highres).")
    parser.add_argument("--latent-zoom-weight", type=float, default=0.50)
    parser.add_argument("--latent-zoom-closed-gate", type=float, default=None, help="Closed-set uncertainty gate (default 0.93 in main_highres).")
    parser.add_argument("--latent-zoom-closed-weight", type=float, default=0.48)
    parser.add_argument("--latent-zoom-min-pixels", type=int, default=920000)
    parser.add_argument(
        "--datasets",
        type=str,
        default=None,
        help="Comma-separated benchmark subset (default: all 8 main benchmarks; use 'mmvp,hrbench_4k,hrbench_8k,vstar' for Table 4 2,091-item timing).",
    )
    parser.add_argument("--allow-partial-benchmarks", action="store_true", help="Allow missing benchmark files or partial benchmark subsets.")
    parser.add_argument("--answer-prefix", type=str, default="\n<answer>")
    parser.add_argument("--system-message", type=str, default="You are a helpful assistant.")
    parser.add_argument("--num-generations", type=int, default=8, help="Rollouts per item in --mode passk.")
    parser.add_argument("--sigma", type=float, default=0.35)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--sync-timing", action="store_true", help="Synchronize device around each sample.")
    parser.add_argument("--judge-api-base", type=str, default=None)
    parser.add_argument("--judge-api-key", type=str, default="")
    parser.add_argument("--judge-model", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.eval_preset == "main_highres":
        if args.min_pixels is None:
            args.min_pixels = 2408448
        if args.max_pixels is None:
            args.max_pixels = 16777216
        if args.continue_logit_bias is None:
            args.continue_logit_bias = 3.82
        if args.latent_zoom_mode is None:
            args.latent_zoom_mode = "hybrid"
        if args.latent_zoom_gate is None:
            args.latent_zoom_gate = 0.97
        if args.latent_zoom_closed_gate is None:
            args.latent_zoom_closed_gate = 0.93
    elif args.eval_preset == "paired_4mp":
        if args.min_pixels is None:
            args.min_pixels = 100352
        if args.max_pixels is None:
            args.max_pixels = 4014080
        if args.continue_logit_bias is None:
            args.continue_logit_bias = 3.82
        if args.latent_zoom_mode is None:
            args.latent_zoom_mode = "none"
        if args.latent_zoom_gate is None:
            args.latent_zoom_gate = 0.0
        if args.latent_zoom_closed_gate is None:
            args.latent_zoom_closed_gate = -1.0
        args.sync_timing = True
    else:
        if args.min_pixels is None:
            args.min_pixels = 100352
        if args.max_pixels is None:
            args.max_pixels = 10035200
        if args.continue_logit_bias is None:
            args.continue_logit_bias = 3.82
        if args.latent_zoom_mode is None:
            args.latent_zoom_mode = "none"
        if args.latent_zoom_gate is None:
            args.latent_zoom_gate = 0.0
        if args.latent_zoom_closed_gate is None:
            args.latent_zoom_closed_gate = -1.0

    rank, _local_rank, world_size, device = init_distributed()
    torch.set_grad_enabled(False)

    shard_dir = args.output_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_file = shard_dir / f"rank_{rank:03d}.jsonl"

    selected_datasets = (
        tuple(x.strip() for x in args.datasets.split(",") if x.strip())
        if args.datasets
        else DEFAULT_DATASETS
    )
    all_items = load_eval_items(
        args.manifest_dir,
        args.input_jsonl,
        args.image_root,
        datasets=selected_datasets,
        allow_partial_benchmarks=args.allow_partial_benchmarks,
    )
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
    proc_zoom = (
        AutoProcessor.from_pretrained(proc_source, min_pixels=3072 * 28 * 28, max_pixels=6400 * 28 * 28, trust_remote_code=False)
        if (args.latent_zoom_mode != "none" and args.latent_zoom_gate > 0)
        else None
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

    ans_pref_ids = tuple(tokenizer.encode(args.answer_prefix, add_special_tokens=False))
    policy_cfg = LatentPolicyConfig(
        **token_ids,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        answer_prefix_ids=ans_pref_ids,
        sigma=args.sigma,
        min_latent_steps=args.min_latent_steps,
        max_latent_steps=args.max_latent_steps,
        max_answer_tokens=args.max_answer_tokens,
        temperature=args.temperature,
        stop_temperature=1.0,
        use_cache=True,
        continue_logit_bias=args.continue_logit_bias,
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
                    ans = maybe_hybrid_crop_reverify(
                        actor=actor,
                        model=model,
                        processor=processor,
                        proc_zoom=proc_zoom,
                        tokenizer=tokenizer,
                        token_ids=token_ids,
                        ans_pref_ids=ans_pref_ids,
                        item=item,
                        inp=inp,
                        traj=tr,
                        ans_raw=ans,
                        answer_prefix=args.answer_prefix,
                        system_message=args.system_message,
                        device=device,
                        zoom_mode=args.latent_zoom_mode,
                        open5_gate=args.latent_zoom_gate,
                        open5_weight=args.latent_zoom_weight,
                        closed_gate=args.latent_zoom_closed_gate,
                        closed_weight=args.latent_zoom_closed_weight,
                        zoom_min_pixels=args.latent_zoom_min_pixels,
                    )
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
                        "sampled_answer_tokens": int(tr.answer_ids.numel()),
                        "extracted_answer_tokens": ext_toks,
                        "answer_tokens": int(tr.answer_ids.numel()),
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
            datasets=(selected_datasets if args.datasets else None),
            allow_partial=args.allow_partial_benchmarks,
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
