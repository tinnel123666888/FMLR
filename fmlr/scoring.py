"""Benchmark scoring and summary aggregation for FMLR evaluation.

Supports:
  - TextVQA: official 10-annotator MMF soft accuracy (`TextVQAAccuracyEvaluator`).
  - Multiple-choice & open-ended visual reasoning benchmarks (`MMVP`, `HR-Bench 4K`,
    `HR-Bench 8K`, `AI2D`, `MME-RealWorld-Lite`, `V*`, `VisualPuzzles`):
    deterministic exact/option parser with optional OpenAI-compatible LLM judge
    fallback for free-form responses (`--judge-api-base` / `--judge-model`).
"""
from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures as futures
import json
import math
from pathlib import Path
import re
import urllib.request

from fmlr.vendor.textvqa_official import TextVQAAccuracyEvaluator

DEFAULT_DATASETS = (
    "mmvp",
    "hrbench_4k",
    "hrbench_8k",
    "ai2d",
    "mme_realworld_lite",
    "vstar",
    "textvqa",
    "visualpuzzles",
)

JUDGE_PROMPT_TEMPLATE = (
    "Your task is to judge whether the response expresses the same meaning "
    "as the answer of a question.\n"
    "The question is: {question}\n"
    "The answer is: {gt}\n"
    "The response is: {response}\n"
    "Please check and compare them and then judge. "
    "If the response is correct, your output should be Yes. "
    "Otherwise, your output should be No. Directly give me your output."
)


def dataset_kind(name: str) -> str:
    normalized = re.sub(r"[^a-z0-9]", "", str(name).lower())
    if "textvqa" in normalized:
        return "textvqa"
    if "mmvp" in normalized:
        return "mmvp"
    return "other"


def extract_answer_text(raw: str | None) -> str | None:
    if not isinstance(raw, str):
        return None
    value = raw.strip()
    value = re.sub(r"(?:(?:<\|im_end\|>|<\|endoftext\|>)\s*)+$", "", value).strip()
    if re.search(r"</?answer\b", value, re.I):
        if len(re.findall(r"<answer>", value, re.I)) != 1 or len(re.findall(r"</answer>", value, re.I)) != 1:
            return None
        match = re.fullmatch(r"<answer>\s*(.*?)\s*</answer>", value, re.I | re.S)
        if not match:
            return None
        value = match.group(1).strip()
    if not value or re.search(r"<\|[^>]*>|</?answer\b", value, re.I):
        return None
    return value


def extract_lenient_answer(raw: str | None) -> str:
    if not isinstance(raw, str):
        return ""
    if "<think>" in raw.lower() and "</think>" not in raw.lower() and "<answer>" not in raw.lower():
        return ""
    text = raw.split("</think>")[-1].strip()
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        text = match.group(1).strip()
    elif "<answer>" in text.lower():
        idx = text.lower().rfind("<answer>")
        text = text[idx + len("<answer>") :].strip()
    text = re.split(r"</?tool_call>|<\|im_end\|>|<\|im_start\|>|<\|endoftext\|>", text, maxsplit=1)[0]
    text = re.sub(r"<\|[^>]+\|>", "", text)
    text = re.sub(r"</?latent[^>]*>|</?answer\b[^>]*>|</?think\b[^>]*>", "", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()[:1500]


def _norm_strict(value: str) -> str:
    text = re.sub(r"\s+", " ", str(value)).strip()
    quotes = {'"': '"', "'": "'", "“": "”", "‘": "’"}
    if len(text) >= 2 and quotes.get(text[0]) == text[-1]:
        text = text[1:-1].strip()
    return text.casefold()


def _norm(value: str) -> str:
    return _norm_strict(value).rstrip(".。")


def _letter(value: str | None) -> str | None:
    if value is None:
        return None
    match = re.fullmatch(r"(?:\(([A-Z])\)|\[([A-Z])\]|([A-Z])\)|([A-Z]))[.:]?", str(value).strip(), re.I)
    return next((part.upper() for part in match.groups() if part), None) if match else None


def _options(row: dict) -> dict[str, str]:
    options = {}
    for key, value in (row.get("options") or {}).items():
        letter = _letter(key)
        if letter is None or letter in options or not isinstance(value, str):
            raise ValueError(f"Invalid or duplicate option label in {row.get('id')}")
        options[letter] = value
    return options


def _matching_labels(text: str, options: dict[str, str]) -> list[str]:
    strict_matches = [k for k, v in options.items() if _norm_strict(text) == _norm_strict(v)]
    if strict_matches:
        return strict_matches
    return [k for k, v in options.items() if _norm(text) == _norm(v)]


def _parse_choice(text: str, options: dict[str, str]) -> str | None:
    text = re.sub(r"^(?:final\s+)?answer\s*:\s*", "", text, flags=re.I).strip()
    letter = _letter(text)
    if letter in options:
        return letter
    exact = _matching_labels(text, options)
    if len(exact) == 1:
        return exact[0]
    match = re.fullmatch(r"(?:\(([A-Z])\)|\[([A-Z])\]|([A-Z])\)|([A-Z]))(?:\s*[.:=-]\s*|\s+)(.+)", text, re.I | re.S)
    if match:
        cand = next(part.upper() for part in match.groups()[:4] if part)
        if cand in options and (cand in _matching_labels(match.group(5), options) or options[cand].strip().upper() == cand):
            return cand
    return None


def score_prediction(raw_answer: str, row: dict) -> dict:
    """Deterministic benchmark scoring for a single prediction."""
    kind = dataset_kind(row["dataset"])
    answers = row.get("answers")
    if kind == "textvqa":
        if not isinstance(answers, (list, tuple)) or len(answers) != 10:
            raise ValueError(f"TextVQA requires 10 human reference answers: {row.get('id')}")
        text = extract_answer_text(raw_answer) or extract_lenient_answer(raw_answer)
        if not text:
            return {"answer_text": "", "parsed_choice": None, "score": 0.0, "valid": False}
        score = TextVQAAccuracyEvaluator().eval_pred_list([{"pred_answer": text, "gt_answers": list(answers)}])
        return {"answer_text": text, "parsed_choice": None, "score": float(score), "valid": True}

    options = _options(row)
    if kind == "mmvp" and not options:
        options = {"A": "A", "B": "B"}
    gold_raw = str(row.get("gold") or row.get("answer") or "").strip()
    if not gold_raw:
        raise ValueError(f"Missing gold answer: {row.get('id')}")

    text = extract_answer_text(raw_answer)
    if text is None:
        return {"answer_text": "", "parsed_choice": None, "score": 0.0, "valid": False}

    if options:
        gold_choice = _letter(gold_raw)
        if gold_choice not in options:
            matches = _matching_labels(gold_raw, options)
            gold_choice = matches[0] if len(matches) == 1 else gold_choice
        pred_choice = _parse_choice(text, options)
        return {
            "answer_text": text,
            "parsed_choice": pred_choice,
            "score": float(pred_choice is not None and pred_choice == gold_choice),
            "valid": pred_choice is not None,
        }

    return {
        "answer_text": text,
        "parsed_choice": None,
        "score": float(_norm(text) == _norm(gold_raw)),
        "valid": True,
    }


def call_openai_judge(
    api_base: str,
    api_key: str,
    model_name: str,
    question: str,
    gold: str,
    response: str,
) -> float:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": JUDGE_PROMPT_TEMPLATE.format(question=question, gt=gold, response=response),
            }
        ],
        "temperature": 0.0,
        "max_tokens": 16,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    with urllib.request.urlopen(req, timeout=45) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    reply = body["choices"][0]["message"]["content"].strip().lower()
    return 1.0 if reply.startswith("yes") else 0.0


def score_evaluation_directory(
    pred_dir: Path,
    manifest_dir: Path | None = None,
    input_jsonl: Path | None = None,
    judge_api_base: str | None = None,
    judge_api_key: str = "",
    judge_model: str = "",
    judge_workers: int = 16,
) -> dict:
    expected = {}
    if input_jsonl is not None:
        for idx, line in enumerate(input_jsonl.read_text(encoding="utf-8").splitlines()):
            if line.strip():
                r = json.loads(line)
                ds = r.get("dataset") or r.get("source") or "custom"
                rid = str(r.get("id") or f"row_{idx}")
                expected[f"{ds}::{rid}"] = dict(r, dataset=ds, id=rid, gold=r.get("gold") or r.get("answer"))
    elif manifest_dir is not None:
        for ds in DEFAULT_DATASETS:
            p = manifest_dir / f"{ds}.jsonl"
            if p.is_file():
                for line in p.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        r = json.loads(line)
                        expected[f"{ds}::{r['id']}"] = dict(r, dataset=ds)
    else:
        raise ValueError("Provide either manifest_dir or input_jsonl")

    preds = {}
    shard_files = sorted((pred_dir / "shards").glob("rank_*.jsonl"))
    if not shard_files:
        shard_files = sorted(pred_dir.glob("*.jsonl"))
    for p in shard_files:
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip():
                rec = json.loads(line)
                uid = rec.get("uid") or f"{rec.get('dataset')}::{rec.get('id')}"
                if uid in expected and not rec.get("error"):
                    preds[uid] = rec

    by_dataset: dict[str, list[dict]] = {}
    judge_tasks = []

    for uid, row in expected.items():
        rec = preds.get(uid, {"answer": "", "latent_count": 0, "answer_tokens": 0})
        det = score_prediction(rec.get("answer", ""), row)
        item_res = {
            "uid": uid,
            "dataset": row["dataset"],
            "id": row["id"],
            "score": det["score"],
            "valid": det["valid"],
            "latent_count": int(rec.get("latent_count", 0)),
            "answer_tokens": int(rec.get("answer_tokens", 0)),
            "latency_s": float(rec.get("latency_s", 0.0)),
        }
        by_dataset.setdefault(row["dataset"], []).append(item_res)

        if (
            judge_api_base
            and judge_model
            and dataset_kind(row["dataset"]) != "textvqa"
            and det["score"] < 1.0
        ):
            cleaned = extract_lenient_answer(rec.get("answer", ""))
            single_opt = _letter(cleaned)
            gold_opt = _letter(str(row.get("gold") or ""))
            if cleaned and not (single_opt and gold_opt and single_opt != gold_opt):
                gold_full = str(row.get("gold") or "")
                opts = row.get("options") or {}
                if gold_opt and gold_opt in opts and opts[gold_opt].strip().upper() != gold_opt:
                    gold_full = f"({gold_opt}) {opts[gold_opt]}"
                judge_tasks.append((item_res, row["question"], gold_full, cleaned))

    if judge_tasks and judge_api_base and judge_model:
        def _run_judge(task):
            item_res, q, g, resp = task
            try:
                item_res["score"] = max(
                    item_res["score"],
                    call_openai_judge(judge_api_base, judge_api_key, judge_model, q, g, resp),
                )
            except Exception:
                pass

        with futures.ThreadPoolExecutor(max_workers=judge_workers) as pool:
            list(pool.map(_run_judge, judge_tasks))

    summary_datasets = {}
    accs = []
    all_k = []
    all_tok = []
    for ds, items in by_dataset.items():
        n = len(items)
        acc = (math.fsum(x["score"] for x in items) / n * 100.0) if n else 0.0
        mean_k = (sum(x["latent_count"] for x in items) / n) if n else 0.0
        mean_tok = (sum(x["answer_tokens"] for x in items) / n) if n else 0.0
        hist = Counter(x["latent_count"] for x in items)
        summary_datasets[ds] = {
            "count": n,
            "accuracy": round(acc, 2),
            "mean_latent_steps": round(mean_k, 3),
            "mean_answer_tokens": round(mean_tok, 2),
            "latent_histogram": {str(k): hist[k] for k in sorted(hist)},
        }
        accs.append(acc)
        all_k.extend(x["latent_count"] for x in items)
        all_tok.extend(x["answer_tokens"] for x in items)

    return {
        "macro_average": round(sum(accs) / len(accs), 2) if accs else 0.0,
        "overall_mean_latent_steps": round(sum(all_k) / len(all_k), 3) if all_k else 0.0,
        "overall_mean_answer_tokens": round(sum(all_tok) / len(all_tok), 2) if all_tok else 0.0,
        "evaluated_items": len(preds),
        "expected_items": len(expected),
        "datasets": summary_datasets,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Score FMLR benchmark predictions.")
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--manifest-dir", type=Path, default=None)
    parser.add_argument("--input-jsonl", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--judge-api-base", type=str, default=None)
    parser.add_argument("--judge-api-key", type=str, default="")
    parser.add_argument("--judge-model", type=str, default="")
    args = parser.parse_args()

    result = score_evaluation_directory(
        pred_dir=args.pred_dir,
        manifest_dir=args.manifest_dir,
        input_jsonl=args.input_jsonl,
        judge_api_base=args.judge_api_base,
        judge_api_key=args.judge_api_key,
        judge_model=args.judge_model,
    )
    out_path = args.output_json or (args.pred_dir / "scorecard.json")
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
