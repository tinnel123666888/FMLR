"""Filter Stage-2 RL candidate prompts by pass@G rollout variance (0 < acc < 1).

Retains non-flat medium-difficulty prompts (`min_pass <= correct_count <= max_pass`)
from multi-sample Stage-1 screening outputs so GRPO groups provide informative
non-zero advantage signals.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re


def normalize_answer(raw: str) -> str:
    text = raw.strip()
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.S | re.I)
    if match:
        text = match.group(1).strip()
    else:
        text = re.sub(r"</?answer\b[^>]*>|<\|[^>]+\|>", "", text, flags=re.I).strip()
    text = text.rstrip(".。").strip()
    opt = re.fullmatch(r"(?:\(([A-F])\)|\[([A-F])\]|([A-F])[.):]?)", text, flags=re.I)
    if opt:
        return next(g.upper() for g in opt.groups() if g)
    return re.sub(r"\s+", " ", text).casefold()


def main() -> int:
    parser = argparse.ArgumentParser(description="Filter pass@G screening shards to retain non-flat prompts.")
    parser.add_argument("--candidates-jsonl", type=Path, required=True)
    parser.add_argument("--screen-dir", type=Path, required=True)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--min-pass", type=int, default=1)
    parser.add_argument("--max-pass", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    by_id = {}
    for line in args.candidates_jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            by_id[str(row["id"])] = row

    screened = {}
    shard_files = sorted((args.screen_dir / "shards").glob("rank_*.jsonl"))
    if not shard_files:
        shard_files = sorted(args.screen_dir.glob("*.jsonl"))
    for path in shard_files:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip():
                rec = json.loads(line)
                if "rollout_answers" in rec:
                    screened[str(rec["id"])] = rec

    kept = []
    hist = Counter()
    for rid, cand in by_id.items():
        sc = screened.get(rid)
        if not sc:
            continue
        gold = normalize_answer(str(cand["answer"]))
        answers = sc["rollout_answers"]
        n_ok = sum(1 for a in answers if normalize_answer(a) == gold)
        hist[n_ok] += 1
        if args.min_pass <= n_ok <= args.max_pass:
            kept.append(dict(cand, passk_correct=n_ok, passk_total=len(answers)))

    rng = random.Random(args.seed)
    rng.shuffle(kept)
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as fw:
        for row in kept:
            fw.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "total_candidates": len(by_id),
                "screened": len(screened),
                "kept_nonflat": len(kept),
                "passk_histogram": {str(k): hist[k] for k in sorted(hist)},
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
