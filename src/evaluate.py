"""Reusable closed-book evaluation pipeline (Week 1 — Task 04).

Enforces:
- Generates answers ONE question at a time with ZERO source context and ZERO expected answer.
- Saves question_id, category, expected_answer, prediction, correctness, and score details.
- Records accuracy overall and by category (recall, reasoning, false-premise correction, UNKNOWN).
- Explicitly labels built-in checker as `preliminary` until organizers supply an official checker.
"""

from __future__ import annotations

import argparse
import json
import re
import string
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from src.model_loader import load_model_and_tokenizer
from src.utils.repro import get_hardware_summary, set_seed

UNKNOWN_MARKERS = (
    "not found in the document",
    "insufficient information",
    "not enough information",
    "don't know",
    "do not know",
    "cannot be determined",
    "not specified",
    "unknown",
    "no information",
)

PROMPT_TEMPLATE = "Question: {question}\nAnswer:"


def normalize_text(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def token_f1(prediction: str, expected: str) -> float:
    pred_toks = normalize_text(prediction).split()
    exp_toks = normalize_text(expected).split()
    if not pred_toks or not exp_toks:
        return 0.0
    common = defaultdict(int)
    for t in pred_toks:
        common[t] += 1
    overlap = 0
    for t in exp_toks:
        if common[t] > 0:
            overlap += 1
            common[t] -= 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_toks)
    recall = overlap / len(exp_toks)
    return 2 * precision * recall / (precision + recall)


def preliminary_check(category: str, prediction: str, expected: str) -> tuple[bool, dict]:
    """Preliminary local checker (use official organizer checker when provided)."""
    pred_norm = normalize_text(prediction)
    exp_norm = normalize_text(expected)
    cat_lower = category.lower()

    if cat_lower == "unknown":
        matched = any(m in pred_norm or m in prediction.lower() for m in UNKNOWN_MARKERS)
        return matched, {"method": "unknown_marker_match", "matched": matched}

    # For recall / reasoning / false-premise correction: exact, containment, or high token F1.
    exact = pred_norm == exp_norm and bool(exp_norm)
    contains = bool(exp_norm) and exp_norm in pred_norm
    f1 = token_f1(prediction, expected)
    correct = exact or contains or f1 >= 0.5
    return correct, {
        "method": "exact_or_contains_or_f1>=0.5",
        "exact_match": exact,
        "contains_expected": contains,
        "token_f1": round(f1, 4),
    }


def load_questions(path: Path, limit: int | None = None) -> list[dict]:
    rows: list[dict] = []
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
    """Take the first answer line to keep closed-book scoring clean and fair."""
    text = raw.strip()
    for stop in ("\nQuestion:", "\nQ:", "\n\n"):
        if stop in text:
            text = text.split(stop, 1)[0].strip()
    return text.splitlines()[0].strip() if text.splitlines() else ""


def evaluate_model(
    *,
    model_id: str,
    revision: str,
    questions_path: Path,
    dataset_label: str,
    adapter_path: Path | None = None,
    max_new_tokens: int = 32,
    device: str = "cpu",
    seed: int = 42,
    limit: int | None = None,
    local_files_only: bool = False,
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
    by_cat: dict[str, list[bool]] = defaultdict(list)
    t0 = time.perf_counter()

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

        category = str(q.get("category", "recall"))
        expected = str(q["expected_answer"])
        correct, detail = preliminary_check(category, pred, expected)

        by_cat[category].append(correct)
        results.append(
            {
                "question_id": str(q["question_id"]),
                "category": category,
                "question": str(q["question"]),
                "expected_answer": expected,
                "prediction": pred,
                "correct": correct,
                "score_detail": detail,
            }
        )

    elapsed = round(time.perf_counter() - t0, 2)
    n_total = len(results)
    n_correct = sum(1 for r in results if r["correct"])

    category_metrics = {}
    for cat, flags in sorted(by_cat.items()):
        c_ok = sum(flags)
        c_tot = len(flags)
        category_metrics[cat] = {
            "correct": c_ok,
            "total": c_tot,
            "accuracy": round(c_ok / c_tot, 4) if c_tot else 0.0,
        }

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_label": dataset_label,
        "questions_file": str(questions_path.as_posix()),
        "checker_status": "preliminary",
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
            "total": n_total,
            "accuracy": round(n_correct / n_total, 4) if n_total else 0.0,
        },
        "by_category": category_metrics,
        "sample_correct": [r for r in results if r["correct"]][:5],
        "sample_wrong": [r for r in results if not r["correct"]][:5],
        "predictions": results,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Closed-book evaluation pipeline (preliminary checker).")
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--dataset-label", required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--adapter-path", type=Path, default=None)
    p.add_argument("--max-new-tokens", type=int, default=32)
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
