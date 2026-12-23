"""Prepare compact, leakage-free pilot/smoke-test splits for Datasets A and B.

Rules enforced:
- Dataset A (FictionalQA): splits QA strictly by `duplicate_root` so no exact or similar
  duplicate question leaks between train and held-out eval. Supporting facts (fictsheets /
  fictions) for the pilot events are saved separately for training.
- Dataset B (RepLiQA): creates a stratified held-out practice set of answerable (`recall`)
  and unanswerable (`UNKNOWN`) questions across distinct `document_id`s.
- Preserves all original source identifiers.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_dataset_a(
    raw_dir: Path,
    out_dir: Path,
    *,
    num_events: int = 10,
    eval_size: int = 40,
    seed: int = 42,
) -> dict:
    rng = random.Random(seed)
    base = raw_dir / "dataset_a_fictionalqa"
    fictsheets = pd.read_parquet(base / "fictsheets/train-00000-of-00001.parquet")
    fict_qa = pd.read_parquet(base / "fict_qa/train-00000-of-00001.parquet")

    # Select first N events deterministically for the compact pilot subset.
    pilot_events = sorted(fictsheets["event_id"].unique().tolist())[:num_events]
    pilot_sheets = fictsheets[fictsheets["event_id"].isin(pilot_events)].copy()
    pilot_qa = fict_qa[fict_qa["event_id"].isin(pilot_events)].copy()

    # Deduplicate to one representative row per duplicate_root to prevent exact/similar leakage.
    roots_df = (
        pilot_qa.sort_values("question_id")
        .drop_duplicates(subset=["duplicate_root"], keep="first")
        .copy()
    )

    # Pick eval_size unique duplicate_roots spread evenly across the pilot events.
    eval_roots: list[str] = []
    per_event = max(1, eval_size // num_events)
    for ev in pilot_events:
        ev_roots = roots_df[roots_df["event_id"] == ev]["duplicate_root"].tolist()
        rng.shuffle(ev_roots)
        eval_roots.extend(ev_roots[:per_event])
    if len(eval_roots) < eval_size:
        remaining = [r for r in roots_df["duplicate_root"].tolist() if r not in set(eval_roots)]
        rng.shuffle(remaining)
        eval_roots.extend(remaining[: eval_size - len(eval_roots)])
    eval_root_set = set(eval_roots[:eval_size])

    # Strictly disjoint split by duplicate_root (no exact/similar overlap).
    eval_df = roots_df[roots_df["duplicate_root"].isin(eval_root_set)].copy()
    train_qa_df = pilot_qa[~pilot_qa["duplicate_root"].isin(eval_root_set)].copy()

    overlap = set(eval_df["duplicate_root"]).intersection(set(train_qa_df["duplicate_root"]))
    assert not overlap, f"Leakage detected across duplicate_root: {overlap}"

    # Supporting facts file (for pilot training).
    sheet_rows = [
        {
            "source_id": str(r["event_id"]),
            "event_id": str(r["event_id"]),
            "text": f"Event {r['event_id']} Fact Sheet:\n{r['fictsheet']}",
        }
        for _, r in pilot_sheets.iterrows()
    ]

    # Train QA file (disjoint duplicate_root).
    train_qa_rows = [
        {
            "source_id": str(r["question_id"]),
            "event_id": str(r["event_id"]),
            "fiction_id": str(r["fiction_id"]),
            "duplicate_root": str(r["duplicate_root"]),
            "question": str(r["question"]),
            "expected_answer": str(r["natural_answer"]),
            "prompt": f"Question: {r['question']}\nAnswer:",
            "target": f" {r['natural_answer']}",
        }
        for _, r in train_qa_df.sort_values("question_id").iterrows()
    ]

    # Held-out eval QA file.
    eval_rows = [
        {
            "question_id": str(r["question_id"]),
            "event_id": str(r["event_id"]),
            "fiction_id": str(r["fiction_id"]),
            "duplicate_root": str(r["duplicate_root"]),
            "category": "recall",
            "question": str(r["question"]),
            "expected_answer": str(r["natural_answer"]),
        }
        for _, r in eval_df.sort_values("question_id").iterrows()
    ]

    write_jsonl(out_dir / "a_pilot_train_fictsheets.jsonl", sheet_rows)
    write_jsonl(out_dir / "a_pilot_train_qa.jsonl", train_qa_rows)
    write_jsonl(out_dir / "a_pilot_eval_qa.jsonl", eval_rows)

    return {
        "pilot_events": pilot_events,
        "train_fictsheets": len(sheet_rows),
        "train_qa_rows": len(train_qa_rows),
        "eval_qa_rows": len(eval_rows),
        "unique_eval_duplicate_roots": len(eval_root_set),
    }


def prepare_dataset_b(
    raw_dir: Path,
    out_dir: Path,
    *,
    recall_size: int = 30,
    unknown_size: int = 10,
    seed: int = 42,
) -> dict:
    r0 = pd.read_parquet(raw_dir / "dataset_b_repliqa/data/repliqa_0-00000-of-00001.parquet")
    unans_mask = r0["answer"].str.contains("not found in the document", case=False, na=False)

    # One question per distinct document_id for maximum topic/doc diversity.
    ans_df = (
        r0[~unans_mask]
        .drop_duplicates(subset=["document_id"], keep="first")
        .sample(n=recall_size, random_state=seed)
    )
    un_df = (
        r0[unans_mask]
        .drop_duplicates(subset=["document_id"], keep="first")
        .sample(n=unknown_size, random_state=seed + 1)
    )

    eval_rows = []
    for _, r in ans_df.iterrows():
        eval_rows.append(
            {
                "question_id": str(r["question_id"]),
                "document_id": str(r["document_id"]),
                "document_topic": str(r["document_topic"]),
                "category": "recall",
                "question": str(r["question"]),
                "expected_answer": str(r["answer"]),
            }
        )
    for _, r in un_df.iterrows():
        eval_rows.append(
            {
                "question_id": str(r["question_id"]),
                "document_id": str(r["document_id"]),
                "document_topic": str(r["document_topic"]),
                "category": "UNKNOWN",
                "question": str(r["question"]),
                "expected_answer": str(r["answer"]),
            }
        )

    write_jsonl(out_dir / "b_practice_eval_qa.jsonl", eval_rows)
    return {
        "eval_qa_rows": len(eval_rows),
        "recall_rows": len(ans_df),
        "unknown_rows": len(un_df),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create leakage-free pilot splits for A and B.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = {
        "seed": args.seed,
        "dataset_a": prepare_dataset_a(args.raw_dir, args.out_dir, seed=args.seed),
        "dataset_b": prepare_dataset_b(args.raw_dir, args.out_dir, seed=args.seed),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
