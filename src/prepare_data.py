"""Prepare clean, leakage-free training and evaluation JSONLs for all three independent datasets.

Outputs (under `data/processed/full/`, gitignored):
- Dataset A (FictionalQA):
    - a_cpt_facts.jsonl       (all 100 fictsheets + 1,500 fictions)
    - a_sft_train_qa.jsonl    (train-only QA, strictly disjoint `duplicate_root` from eval)
    - a_eval_qa.jsonl         (held-out practice QA, 1 row per unique `duplicate_root`)
- Dataset B (RepLiQA, `repliqa_0` ONLY):
    - b_cpt_docs.jsonl        (3,591 unique deduplicated `document_extracted` docs)
    - b_sft_train_qa.jsonl    (train QA with unanswerables mapped to exact `UNKNOWN`)
    - b_eval_qa.jsonl         (held-out practice QA, strictly disjoint `document_id` from train)
- Dataset C (The Elsewhere Atlas):
    - c_cpt_passages.jsonl    (all 90,111 train passages from `data/train.parquet` ONLY)
    - c_sft_train_qa.jsonl    (deterministic QA pairs parsed from structured `data/train.parquet` records ONLY)
    - Evaluation uses untouched `data/raw/dataset_c_elsewhere_atlas/data/validation.parquet`
      and official `score.py`.

Every output row preserves its original source identifier.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd

REPLIQA_UNANSWERABLE = "not found in the document"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_a(raw_dir: Path, out_dir: Path, *, eval_size: int = 200, seed: int = 42) -> dict:
    rng = random.Random(seed)
    base = raw_dir / "dataset_a_fictionalqa"
    fictsheets = pd.read_parquet(base / "fictsheets/train-00000-of-00001.parquet")
    fictions = pd.read_parquet(base / "fictions/train-00000-of-00001.parquet")
    fict_qa = pd.read_parquet(base / "fict_qa/train-00000-of-00001.parquet")

    # CPT facts: all 100 structured fictsheets + all 1,500 multi-style fictions.
    cpt_rows = [
        {"source_id": str(r["event_id"]), "kind": "fictsheet", "text": str(r["fictsheet"])}
        for _, r in fictsheets.iterrows()
    ]
    cpt_rows.extend(
        {
            "source_id": str(r["fiction_id"]),
            "event_id": str(r["event_id"]),
            "style": str(r["style"]),
            "kind": "fiction",
            "text": str(r["fiction"]),
        }
        for _, r in fictions.iterrows()
    )

    # Split QA strictly by `duplicate_root` so no exact/similar duplicate leaks.
    roots_df = fict_qa.sort_values("question_id").drop_duplicates(subset=["duplicate_root"], keep="first")
    all_roots = roots_df["duplicate_root"].tolist()
    rng.shuffle(all_roots)
    eval_root_set = set(all_roots[:eval_size])

    eval_df = roots_df[roots_df["duplicate_root"].isin(eval_root_set)].sort_values("question_id")
    # Deduplicate train QA to 1 representative per unique duplicate_root to avoid wasting steps.
    train_df = roots_df[~roots_df["duplicate_root"].isin(eval_root_set)].sort_values("question_id")

    overlap = set(eval_df["duplicate_root"]).intersection(set(train_df["duplicate_root"]))
    assert not overlap, f"Dataset A leakage detected across duplicate_root: {len(overlap)}"

    train_qa_rows = [
        {
            "source_id": str(r["question_id"]),
            "event_id": str(r["event_id"]),
            "duplicate_root": str(r["duplicate_root"]),
            "question": str(r["question"]),
            "expected_answer": str(r["natural_answer"]),
            "prompt": f"Question: {r['question']}\nAnswer:",
            "target": f" {r['natural_answer']}",
            "text": f"Question: {r['question']}\nAnswer: {r['natural_answer']}",
        }
        for _, r in train_df.iterrows()
    ]
    eval_qa_rows = [
        {
            "question_id": str(r["question_id"]),
            "event_id": str(r["event_id"]),
            "duplicate_root": str(r["duplicate_root"]),
            "category": "recall",
            "question": str(r["question"]),
            "expected_answer": str(r["natural_answer"]),
            "accepted_answers": [str(r["natural_answer"])],
        }
        for _, r in eval_df.iterrows()
    ]

    write_jsonl(out_dir / "a_cpt_facts.jsonl", cpt_rows)
    write_jsonl(out_dir / "a_sft_train_qa.jsonl", train_qa_rows)
    write_jsonl(out_dir / "a_eval_qa.jsonl", eval_qa_rows)

    return {
        "cpt_facts_rows": len(cpt_rows),
        "sft_train_qa_rows": len(train_qa_rows),
        "eval_qa_rows": len(eval_qa_rows),
        "duplicate_root_overlap": 0,
    }


def prepare_b(raw_dir: Path, out_dir: Path, *, eval_docs: int = 100, seed: int = 42) -> dict:
    rng = random.Random(seed)
    r0 = pd.read_parquet(raw_dir / "dataset_b_repliqa/data/repliqa_0-00000-of-00001.parquet")

    # CPT docs: ALL unique docs in repliqa_0 (deduplicated by document_id — no 5x repeats!).
    docs_df = r0.drop_duplicates(subset=["document_id"], keep="first").sort_values("document_id")
    cpt_rows = [
        {
            "source_id": str(r["document_id"]),
            "document_topic": str(r["document_topic"]),
            "kind": "document",
            "text": str(r["document_extracted"]),
        }
        for _, r in docs_df.iterrows()
    ]

    # Split QA strictly by document_id so held-out questions never share a doc with train QA.
    all_doc_ids = docs_df["document_id"].tolist()
    rng.shuffle(all_doc_ids)
    eval_doc_set = set(all_doc_ids[:eval_docs])

    def _map_answer(ans: str) -> tuple[str, str]:
        if REPLIQA_UNANSWERABLE in ans.lower():
            return "UNKNOWN", "UNKNOWN"
        return "recall", ans.strip()

    train_qa_rows = []
    eval_qa_rows = []
    unknown_train = 0
    unknown_eval = 0

    for _, r in r0.sort_values("question_id").iterrows():
        cat, mapped_ans = _map_answer(str(r["answer"]))
        if r["document_id"] in eval_doc_set:
            if cat == "UNKNOWN":
                unknown_eval += 1
            eval_qa_rows.append(
                {
                    "question_id": str(r["question_id"]),
                    "document_id": str(r["document_id"]),
                    "document_topic": str(r["document_topic"]),
                    "category": cat,
                    "question": str(r["question"]),
                    "expected_answer": mapped_ans,
                    "accepted_answers": [mapped_ans],
                }
            )
        else:
            if cat == "UNKNOWN":
                unknown_train += 1
            train_qa_rows.append(
                {
                    "source_id": str(r["question_id"]),
                    "document_id": str(r["document_id"]),
                    "document_topic": str(r["document_topic"]),
                    "category": cat,
                    "question": str(r["question"]),
                    "expected_answer": mapped_ans,
                    "prompt": f"Question: {r['question']}\nAnswer:",
                    "target": f" {mapped_ans}",
                    "text": f"Question: {r['question']}\nAnswer: {mapped_ans}",
                }
            )

    overlap = {x["document_id"] for x in eval_qa_rows}.intersection({x["document_id"] for x in train_qa_rows})
    assert not overlap, f"Dataset B leakage detected across document_id: {len(overlap)}"

    write_jsonl(out_dir / "b_cpt_docs.jsonl", cpt_rows)
    write_jsonl(out_dir / "b_sft_train_qa.jsonl", train_qa_rows)
    write_jsonl(out_dir / "b_eval_qa.jsonl", eval_qa_rows)

    return {
        "official_split": "repliqa_0",
        "cpt_unique_docs": len(cpt_rows),
        "sft_train_qa_rows": len(train_qa_rows),
        "sft_train_unknown_rows": unknown_train,
        "eval_qa_rows": len(eval_qa_rows),
        "eval_unknown_rows": unknown_eval,
        "document_id_overlap": 0,
    }


def prepare_c(raw_dir: Path, out_dir: Path) -> dict:
    train_df = pd.read_parquet(raw_dir / "dataset_c_elsewhere_atlas/data/train.parquet")
    cpt_rows = [
        {"source_id": str(r["id"]), "kind": "passage", "text": str(r["text"])}
        for _, r in train_df.iterrows()
    ]

    # Deterministically derive concise QA pairs ONLY from structured `Entity — k: v, ...` train records.
    sft_rows = []
    for _, r in train_df.iterrows():
        sid = str(r["id"])
        text = str(r["text"]).strip()
        if " \u2014 " not in text:
            continue
        entity, rest = text.split(" \u2014 ", 1)
        entity = entity.strip()
        rest = rest.rstrip(".").strip()
        for part in rest.split(", "):
            if ": " not in part:
                continue
            attr, val = part.split(": ", 1)
            attr = attr.strip()
            val = val.strip()
            if not entity or not attr or not val:
                continue
            q = f"What is the {attr} of {entity}?"
            sft_rows.append(
                {
                    "source_id": sid,
                    "kind": "derived_qa",
                    "question": q,
                    "expected_answer": val,
                    "prompt": f"Question: {q}\nAnswer:",
                    "target": f" {val}",
                    "text": f"Question: {q}\nAnswer: {val}",
                }
            )

    write_jsonl(out_dir / "c_cpt_passages.jsonl", cpt_rows)
    write_jsonl(out_dir / "c_sft_train_qa.jsonl", sft_rows)
    return {
        "cpt_passages": len(cpt_rows),
        "sft_train_qa_rows": len(sft_rows),
        "eval_file": "data/raw/dataset_c_elsewhere_atlas/data/validation.parquet (untouched, 500 Qs)",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare clean training and evaluation splits for A, B (repliqa_0), and C.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/full"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = {
        "seed": args.seed,
        "dataset_a": prepare_a(args.raw_dir, args.out_dir, seed=args.seed),
        "dataset_b": prepare_b(args.raw_dir, args.out_dir, seed=args.seed),
        "dataset_c": prepare_c(args.raw_dir, args.out_dir),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
