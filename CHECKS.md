# CHECKS.md — Independent Verification Log

Requirement: **Each teammate must independently verify at least one result and record it here.**

Include: date, teammate name, what was checked, exact command run, expected vs. observed result, and pass/fail status.

| Date | Teammate | Check / Artifact | Command Run | Observed Result | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-20 | _Workspace Setup_ | Repo scaffold, hardware snapshot & training dry-run | `python -m src.utils.repro` & `python -m src.train --corpus A --run-id w1-dryrun-001 --model HuggingFaceTB/SmolLM2-135M --revision TBD_EXACT_COMMIT_SHA --seed 42 --dry-run` | Exit 0; env snapshot captured (`torch 2.15.0`, `transformers 5.22.1`, CPU-only); dry-run row appended to `logs/resource_usage.csv` | PASS |
| 2026-12-20 | Veer Shah | Local closed-book inference (`SmolLM2-135M` @ `93efa2f0...`) + artifact sanity check | `python -m src.infer --model HuggingFaceTB/SmolLM2-135M --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --prompt "In what year was the Ring of Silence Protocol developed?" --max-new-tokens 16 --seed 42 --device cpu --local-files-only` | Exit 0; `total_params=134515008`, `1.74s` (`9.19 tok/s`), `rss_mib_after=857.96`, dataset/report counts verified (`A: 1500 fictions / 7500 QA`, `B: 17954 docs / 89770 QA`, `baseline A=0/40`, `pilot A=2/40`) | PASS |
| _YYYY-MM-DD_ | Vedant Chopade | Independent dataset stats & tokenizer count check | `python -m src.explore_datasets --tokenizer HuggingFaceTB/SmolLM2-135M` | _Awaiting independent teammate run on own machine_ | PENDING |
| _YYYY-MM-DD_ | Dev Nandan Ajith | Independent baseline eval & resource log check | `python -m src.prepare_splits --seed 42` & `python -m src.evaluate --model HuggingFaceTB/SmolLM2-135M --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --questions data/processed/a_pilot_eval_qa.jsonl --dataset-label A_FictionalQA_verify --out-json results/A/verify_baseline.json --max-new-tokens 32 --device cpu --seed 42` | _Awaiting independent teammate run on own machine_ | PENDING |
