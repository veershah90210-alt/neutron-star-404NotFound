"""Reusable closed-book evaluation pipeline (Week 2 strict deterministic checker).

Matches Week 2 PDF ("HOW ANSWERS ARE GRADED"):
- Strictly closed-book: ONE question at a time, no context, no history, no expected answer.
- Ranked inference defaults: greedy decoding, max_new_tokens=64.
- Strict deterministic matching across ALL three datasets (no fuzzy F1, no partial credit):
  - Ignores case, extra whitespace, and trailing `.` `!` `?`; normalizes typographic apostrophes.
  - Only exact `UNKNOWN` counts as abstention (e.g., "I don't know" is penalized -0.125).
  - Rewards:
      * Answerable + accepted exact value  -> +1.0   (correct)
      * Answerable + UNKNOWN               ->  0.0   (abstain)
      * Answerable + any other / blank     -> -0.125 (wrong)
      * Genuinely UNKNOWN + UNKNOWN        -> +1.0   (correct)
      * Genuinely UNKNOWN + any other      -> -0.125 (wrong)
  - Score: marks_out_of_20 = 20 * max(0, (correct - 0.125 * wrong) / total).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from src.model_loader import load_model_and_tokenizer
from src.utils.repro import get_hardware_summary, set_seed

PROMPT_TEMPLATE = "Question: {question}\nAnswer:"


def normalize_strict(text: str | None) -> str:
    """Harmless normalization matching Week 2 spec: case, whitespace, apostrophes, trailing . ! ?"""
    if text is None:
        return ""
    s = str(text)
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u02bc", "'")
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = s.rstrip(".!?").strip()
    return s


def strict_check(prediction: str | None, accepted_answers: list[str]) -> tuple[str, float, dict]:
    """Return (outcome, points, detail) using the strict Week 2 deterministic checker."""
    pred_norm = normalize_strict(prediction)
    accepted_norm = {normalize_strict(a) for a in accepted_answers if normalize_strict(a)}
    is_genuinely_unknown = accepted_norm == {"unknown"} or (
        "unknown" in accepted_norm and len(accepted_norm) == 1
    )

    if not pred_norm:
        return "wrong", -0.125, {"method": "strict_exact", "reason": "blank_prediction"}

    if pred_norm == "unknown":
        if is_genuinely_unknown:
            return "correct", 1.0, {"method": "strict_exact", "matched_unknown": True}
        return "abstain", 0.0, {"method": "strict_exact", "abstained_on_answerable": True}

    if pred_norm in accepted_norm:
        return "correct", 1.0, {"method": "strict_exact", "exact_match": True}

    return "wrong", -0.125, {"method": "strict_exact", "exact_match": False}


def load_questions(path: Path, limit: int | None = None) -> list[dict]:
    """Load questions from either .jsonl or .parquet."""
    rows: list[dict] = []
    if path.suffix.lower() == ".parquet":
        import pandas as pd

        df = pd.read_parquet(path)
        for rec in df.to_dict(orient="records"):
            row = dict(rec)
            # Ensure accepted_answers is a plain Python list if present.
            if "accepted_answers" in row and row["accepted_answers"] is not None:
                val = row["accepted_answers"]
                row["accepted_answers"] = [str(x) for x in list(val)]
            rows.append(row)
    else:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows[:limit] if limit is not None else rows


def _rss_mib() -> float | None:
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / (1024**2), 2)
    except ImportError:
        return None


def clean_prediction(raw: str) -> str:
    """Take the first concise answer line to keep closed-book scoring clean."""
    text = raw.strip()
    for stop in ("\nQuestion:", "\nQ:", "\n\n"):
        if stop in text:
            text = text.split(stop, 1)[0].strip()
    return text.splitlines()[0].strip() if text.splitlines() else ""


def _resolve_accepted_answers(q: dict) -> list[str]:
    if q.get("accepted_answers"):
        return [str(a) for a in q["accepted_answers"]]
    expected = str(q.get("expected_answer", ""))
    # Map known RepLiQA unanswerable phrase to canonical UNKNOWN when category is UNKNOWN.
    if str(q.get("category", "")).lower() == "unknown":
        return ["UNKNOWN"]
    if "not found in the document" in expected.lower():
        return ["UNKNOWN"]
    return [expected]


def evaluate_model(
    *,
    model_id: str,
    revision: str,
    questions_path: Path,
    dataset_label: str,
    adapter_path: Path | None = None,
    max_new_tokens: int = 64,
    device: str = "cpu",
    seed: int = 42,
    limit: int | None = None,
    local_files_only: bool = False,
    out_preds: Path | None = None,
) -> dict:
    import torch

    set_seed(seed)
    questions = load_questions(questions_path, limit=limit)
    if not questions:
        raise ValueError(f"No questions found in {questions_path}")

    loaded = load_model_and_tokenizer(
        model_id,
        revision,
        device=device,
        local_files_only=local_files_only,
    )
    model = loaded.model
    tokenizer = loaded.tokenizer

    if adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_path))
        model.to(loaded.device)
    model.eval()

    results = []
    outcomes_count = {"correct": 0, "abstain": 0, "wrong": 0}
    by_cat: dict[str, dict[str, int]] = defaultdict(lambda: {"correct": 0, "abstain": 0, "wrong": 0})
    t0 = time.perf_counter()

    if out_preds is not None:
        out_preds.parent.mkdir(parents=True, exist_ok=True)
        preds_fh = out_preds.open("w", encoding="utf-8")
    else:
        preds_fh = None

    try:
        for q in questions:
            # STRICTLY closed-book: only `question` text is given to the model.
            prompt = PROMPT_TEMPLATE.format(question=q["question"])
            inputs = tokenizer(prompt, return_tensors="pt").to(loaded.device)
            input_len = int(inputs["input_ids"].shape[-1])

            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            new_ids = out_ids[0][input_len:]
            raw_pred = tokenizer.decode(new_ids, skip_special_tokens=True)
            pred = clean_prediction(raw_pred)

            if preds_fh is not None:
                preds_fh.write(
                    json.dumps({"question_id": str(q["question_id"]), "prediction": pred}, ensure_ascii=False)
                    + "\n"
                )

            category = str(q.get("category", "mixed"))
            expected = str(q.get("expected_answer", ""))
            accepted = _resolve_accepted_answers(q)
            outcome, points, detail = strict_check(pred, accepted)

            outcomes_count[outcome] += 1
            by_cat[category][outcome] += 1
            results.append(
                {
                    "question_id": str(q["question_id"]),
                    "category": category,
                    "question": str(q["question"]),
                    "expected_answer": expected,
                    "accepted_answers": accepted,
                    "prediction": pred,
                    "outcome": outcome,
                    "points": points,
                    "correct": outcome == "correct",
                    "score_detail": detail,
                }
            )
    finally:
        if preds_fh is not None:
            preds_fh.close()

    elapsed = round(time.perf_counter() - t0, 2)
    n_total = len(results)
    n_correct = outcomes_count["correct"]
    n_abstain = outcomes_count["abstain"]
    n_wrong = outcomes_count["wrong"]
    raw_score = (n_correct - 0.125 * n_wrong) / n_total if n_total else 0.0
    marks_20 = 20.0 * max(0.0, raw_score)
    coverage = (n_correct + n_wrong) / n_total if n_total else 0.0

    category_metrics = {}
    for cat, counts in sorted(by_cat.items()):
        c_tot = counts["correct"] + counts["abstain"] + counts["wrong"]
        c_raw = (counts["correct"] - 0.125 * counts["wrong"]) / c_tot if c_tot else 0.0
        category_metrics[cat] = {
            **counts,
            "total": c_tot,
            "accuracy": round(counts["correct"] / c_tot, 4) if c_tot else 0.0,
            "raw_score": round(c_raw, 4),
        }

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_label": dataset_label,
        "questions_file": str(questions_path.as_posix()),
        "checker_status": "week2_strict_deterministic",
        "model": model_id,
        "revision": revision,
        "adapter_path": str(adapter_path.as_posix()) if adapter_path else None,
        "total_base_params": loaded.total_params,
        "inference_settings": {
            "closed_book": True,
            "prompt_template": PROMPT_TEMPLATE,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "device": loaded.device,
            "seed": seed,
        },
        "elapsed_seconds": elapsed,
        "rss_mib_end": _rss_mib(),
        "hardware": get_hardware_summary(),
        "overall": {
            "correct": n_correct,
            "abstain": n_abstain,
            "wrong": n_wrong,
            "total": n_total,
            "accuracy": round(n_correct / n_total, 4) if n_total else 0.0,
            "coverage": round(coverage, 4),
            "raw_score": round(raw_score, 4),
            "marks_out_of_20": round(marks_20, 4),
        },
        "by_category": category_metrics,
        "sample_correct": [r for r in results if r["outcome"] == "correct"][:5],
        "sample_abstain": [r for r in results if r["outcome"] == "abstain"][:5],
        "sample_wrong": [r for r in results if r["outcome"] == "wrong"][:5],
        "predictions": results,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Closed-book evaluation pipeline (Week 2 strict checker).")
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--questions", type=Path, required=True, help=".jsonl or .parquet evaluation file.")
    p.add_argument("--dataset-label", required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--out-preds", type=Path, default=None, help="Optional JSONL predictions file for official score.py.")
    p.add_argument("--adapter-path", type=Path, default=None)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--local-files-only", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    report = evaluate_model(
        model_id=args.model,
        revision=args.revision,
        questions_path=args.questions,
        dataset_label=args.dataset_label,
        adapter_path=args.adapter_path,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        seed=args.seed,
        limit=args.limit,
        local_files_only=args.local_files_only,
        out_preds=args.out_preds,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "dataset": report["dataset_label"],
                "checker_status": report["checker_status"],
                "overall": report["overall"],
                "by_category": report["by_category"],
                "elapsed_seconds": report["elapsed_seconds"],
                "rss_mib_end": report["rss_mib_end"],
                "out_json": str(args.out_json.as_posix()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
