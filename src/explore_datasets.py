"""Download (parquet-only) and explore official Datasets A (FictionalQA) and B (RepLiQA).

Always pins exact commit SHAs. Never downloads raw PDFs for RepLiQA unless explicitly requested.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import snapshot_download

DATASET_A_REPO = "jwkirchenbauer/fictionalqa"
DATASET_A_SHA = "131cb74fdc3e601b5e896ed768ad9852ea35a8f9"

DATASET_B_REPO = "ServiceNow/repliqa"
DATASET_B_SHA = "bc880adc948fd3a70d5f8b2b3a1d1ee90d820dbd"


def download_datasets(raw_dir: Path, *, skip_b: bool = False) -> tuple[Path, Path | None]:
    dir_a = raw_dir / "dataset_a_fictionalqa"
    snapshot_download(
        repo_id=DATASET_A_REPO,
        repo_type="dataset",
        revision=DATASET_A_SHA,
        local_dir=str(dir_a),
        allow_patterns=["README.md", "*.parquet", "**/*.parquet"],
    )

    dir_b: Path | None = None
    if not skip_b:
        dir_b = raw_dir / "dataset_b_repliqa"
        snapshot_download(
            repo_id=DATASET_B_REPO,
            repo_type="dataset",
            revision=DATASET_B_SHA,
            local_dir=str(dir_b),
            allow_patterns=["README.md", "data/*.parquet"],
        )
    return dir_a, dir_b


def _length_stats(series: pd.Series) -> dict[str, Any]:
    lengths = series.dropna().astype(str).str.len()
    if lengths.empty:
        return {"count": 0}
    return {
        "count": int(lengths.count()),
        "min_chars": int(lengths.min()),
        "p50_chars": int(lengths.quantile(0.50)),
        "p95_chars": int(lengths.quantile(0.95)),
        "max_chars": int(lengths.max()),
        "total_chars": int(lengths.sum()),
    }


def _token_stats(series: pd.Series, tokenizer, *, max_samples: int | None = None) -> dict[str, Any]:
    texts = series.dropna().astype(str)
    if max_samples is not None and len(texts) > max_samples:
        texts = texts.iloc[:max_samples]
        sampled = True
    else:
        sampled = False
    if texts.empty:
        return {"count": 0}

    counts = [len(tokenizer.encode(t, add_special_tokens=False)) for t in texts]
    s = pd.Series(counts)
    return {
        "count": int(s.count()),
        "sampled": sampled,
        "min_tokens": int(s.min()),
        "p50_tokens": int(s.quantile(0.50)),
        "p95_tokens": int(s.quantile(0.95)),
        "max_tokens": int(s.max()),
        "total_tokens_counted": int(s.sum()),
    }


def summarize_parquet(path: Path, tokenizer=None, *, max_tok_samples: int = 2000) -> dict[str, Any]:
    df = pd.read_parquet(path)
    info: dict[str, Any] = {
        "file": str(path.as_posix()),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "null_counts": {col: int(df[col].isna().sum()) for col in df.columns},
    }

    # Char length stats for string/object columns
    text_stats: dict[str, Any] = {}
    dup_stats: dict[str, Any] = {}
    tok_stats: dict[str, Any] = {}
    for col in df.columns:
        if df[col].dtype == "object" or str(df[col].dtype).startswith("str"):
            sample_val = next((v for v in df[col].dropna().head(5)), None)
            if isinstance(sample_val, str):
                text_stats[col] = _length_stats(df[col])
                n_unique = int(df[col].nunique(dropna=True))
                n_nonnull = int(df[col].notna().sum())
                dup_stats[col] = {
                    "unique": n_unique,
                    "duplicates": n_nonnull - n_unique,
                }
                if tokenizer is not None and text_stats[col].get("p50_chars", 0) >= 20:
                    tok_stats[col] = _token_stats(df[col], tokenizer, max_samples=max_tok_samples)

    info["text_length_stats"] = text_stats
    info["uniqueness_stats"] = dup_stats
    if tok_stats:
        info["token_stats"] = tok_stats

    # One compact sample row (truncated strings)
    if len(df) > 0:
        row = df.iloc[0].to_dict()
        info["sample_row"] = {
            k: (v[:240] + "..." if isinstance(v, str) and len(v) > 240 else v)
            for k, v in row.items()
            if isinstance(v, (str, int, float, bool)) or v is None
        }
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and inspect Datasets A and B.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-json", type=Path, default=Path("results/dataset_exploration_summary.json"))
    parser.add_argument("--tokenizer", default=None, help="Optional HF tokenizer repo ID for token counts.")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-b", action="store_true")
    args = parser.parse_args()

    if not args.skip_download:
        dir_a, dir_b = download_datasets(args.raw_dir, skip_b=args.skip_b)
    else:
        dir_a = args.raw_dir / "dataset_a_fictionalqa"
        dir_b = None if args.skip_b else args.raw_dir / "dataset_b_repliqa"

    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    report: dict[str, Any] = {
        "tokenizer_used": args.tokenizer,
        "dataset_a": {
            "repo_id": DATASET_A_REPO,
            "revision": DATASET_A_SHA,
            "files": [],
        },
        "dataset_b": {
            "repo_id": DATASET_B_REPO,
            "revision": DATASET_B_SHA,
            "files": [],
        },
        "dataset_c": {"status": "pending_official_release"},
    }

    for p in sorted(dir_a.rglob("*.parquet")):
        report["dataset_a"]["files"].append(summarize_parquet(p, tokenizer=tokenizer))

    if dir_b and dir_b.exists():
        for p in sorted(dir_b.rglob("*.parquet")):
            report["dataset_b"]["files"].append(summarize_parquet(p, tokenizer=tokenizer))

        # Extra cross-split doc & QA uniqueness summary for RepLiQA
        doc_ids: Counter[str] = Counter()
        for p in sorted(dir_b.rglob("*.parquet")):
            df = pd.read_parquet(p)
            if "document_id" in df.columns:
                doc_ids.update(df["document_id"].dropna().astype(str))
        if doc_ids:
            report["dataset_b"]["unique_document_ids_total"] = len(doc_ids)
            report["dataset_b"]["qa_per_doc_min"] = min(doc_ids.values())
            report["dataset_b"]["qa_per_doc_max"] = max(doc_ids.values())

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"Wrote exploration summary to {args.out_json}")


if __name__ == "__main__":
    main()
