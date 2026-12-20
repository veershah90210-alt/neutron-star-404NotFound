# CHECKS.md — Independent Verification Log

Requirement: **Each teammate must independently verify at least one result and record it here.**

Include: date, teammate name, what was checked, exact command run, expected vs. observed result, and pass/fail status.

| Date | Teammate | Check / Artifact | Command Run | Observed Result | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-20 | _Workspace Setup_ | Repo scaffold, hardware snapshot & Python script syntax/dry-run | `python -m src.utils.repro` & `python -m src.train --corpus A --run-id w1-dryrun-001 --model HuggingFaceTB/SmolLM2-135M --revision TBD_EXACT_COMMIT_SHA --seed 42 --dry-run` | Exit 0; env snapshot captured (`torch 2.15.0`, `transformers 5.22.1`, CPU-only); dry-run row appended to `logs/resource_usage.csv` | PASS |
| _YYYY-MM-DD_ | Veer Shah | Reproducible env & local inference run | `python -m src.infer ...` | _Fill in_ | PENDING |
| _YYYY-MM-DD_ | Vedant Chopade | Dataset stats (`A`, `B`) & tokenizer count check | _Command_ | _Fill in_ | PENDING |
| _YYYY-MM-DD_ | Dev Nandan Ajith | Evaluation baseline reproduction & resource log check | _Command_ | _Fill in_ | PENDING |
