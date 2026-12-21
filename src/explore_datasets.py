"""Download and explore all three official datasets uniformly: A, B (repliqa_0), and C.

Always pins exact commit SHAs. Skips raw RepLiQA PDFs and non-official splits.
Writes identical output files per dataset:
  - results/A/exploration.json
  - results/B/exploration.json
  - results/C/exploration.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

DATASETS = {
    "A": {
        "repo_id": "jwkirchenbauer/fictionalqa",
        "revision": "131cb74fdc3e601b5e896ed768ad9852ea35a8f9",
        "local_dir": "dataset_a_fictionalqa",
        "allow_patterns": ["README.md", "*.parquet", "**/*.parquet"],
    },
    "B": {
        "repo_id": "ServiceNow/repliqa",
        "revision": "bc880adc948fd3a70d5f8b2b3a1d1ee90d820dbd",
        "local_dir": "dataset_b_repliqa",
        "allow_patterns": ["README.md", "data/repliqa_0-*.parquet"],
    },
    "C": {
        "repo_id": "aayush-decoder/elsewhere-atlas",
        "revision": "5d0c7feb9d05e490c20ea4d7a867ff485b6238f3",
        "local_dir": "dataset_c_elsewhere_atlas",
        "allow_patterns": ["README.md", "ANSWERS.md", "SHA256SUMS", "score.py", "data/*.parquet"],
    },
}


def summarize_parquet(path: Path, tokenizer=None, *, max_tok_samples: int = 2000) -> dict[str, Any]:
    df = pd.read_parquet(path)
    info: dict[str, Any] = {
        "file": str(path.as_posix()),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "null_counts": {col: int(df[col].isna().sum()) for col in df.columns},
        "text_stats": {},
    }

    for col in df.columns:
        nonnull = df[col].dropna()
        if nonnull.empty:
            continue
        sample = nonnull.iloc[0]
        if isinstance(sample, str):
            lens = nonnull.astype(str).str.len()
            n_uniq = int(nonnull.nunique())
            st: dict[str, Any] = {
                "unique": n_uniq,
                "duplicates": int(len(nonnull)) - n_uniq,
                "min_chars": int(lens.min()),
                "p50_chars": int(lens.quantile(0.50)),
                "p95_chars": int(lens.quantile(0.95)),
                "max_chars": int(lens.max()),
            }
            if tokenizer is not None and st["p50_chars"] >= 15:
                texts = nonnull.astype(str)
                sampled = len(texts) > max_tok_samples
                if sampled:
                    texts = texts.iloc[:max_tok_samples]
                counts = pd.Series([len(tokenizer.encode(t, add_special_tokens=False)) for t in texts])
                st["token_stats"] = {
                    "count": int(counts.count()),
                    "sampled": sampled,
                    "p50_tokens": int(counts.quantile(0.50)),
                    "p95_tokens": int(counts.quantile(0.95)),
                    "max_tokens": int(counts.max()),
                    "total_tokens": int(counts.sum()),
                }
            info["text_stats"][col] = st
        elif isinstance(sample, (list, np.ndarray)):
            arr_lens = [len(x) for x in nonnull]
            info["text_stats"][col] = {
                "type": "list/array",
                "min_len": int(min(arr_lens)),
                "max_len": int(max(arr_lens)),
            }

    if len(df) > 0:
        row = df.iloc[0].to_dict()
        info["sample_row"] = {
            k: (v[:220] + "..." if isinstance(v, str) and len(v) > 220 else (v.tolist() if isinstance(v, np.ndarray) else v))
            for k, v in row.items()
        }
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and explore official Datasets A, B (repliqa_0), and C.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--tokenizer", default=None, help="Optional HF tokenizer repo ID for token counts.")
    parser.add_argument("--datasets", nargs="+", choices=["A", "B", "C"], default=["A", "B", "C"])
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    for key in args.datasets:
        meta = DATASETS[key]
        ds_dir = args.raw_dir / meta["local_dir"]
        if not args.skip_download:
            snapshot_download(
                repo_id=meta["repo_id"],
                repo_type="dataset",
                revision=meta["revision"],
                local_dir=str(ds_dir),
                allow_patterns=meta["allow_patterns"],
            )

        parquets = sorted(ds_dir.rglob("*.parquet"))
        if key == "B":
            parquets = [p for p in parquets if "repliqa_0" in p.name]

        report = {
            "corpus": key,
            "repo_id": meta["repo_id"],
            "revision": meta["revision"],
            "official_split": "repliqa_0" if key == "B" else "all_released",
            "tokenizer_used": args.tokenizer,
            "files": [summarize_parquet(p, tokenizer=tokenizer) for p in parquets],
        }
        out_path = args.results_dir / key / "exploration.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
