# Week 2 Log — Knowledge Acquisition (`Qwen2.5-0.5B`)

Live record of all Week 2 decisions, data splits, commits, experiments, and findings.

## 1. Confirmed Week 2 Rules & Decisions

| Item | Decision / Rule |
| :--- | :--- |
| Primary Week 2 student | **`Qwen/Qwen2.5-0.5B`** @ `060db6499f32faf8b98477b0a26969ef7d8b9987` (`494,032,768` params, `988.1 MB` fp16) |
| Param / storage safety | Only `~5.97M` params under `500M` cap → **full FT or merge LoRA** before export; **quantize** for `600 MB` limit |
| Token / GPU limits | **None** for student or teacher (still log every run to [resource_usage.csv](../logs/resource_usage.csv)) |
| Compute allowed | Colab, Kaggle, and personal/local GPUs |
| Teacher policy | Any open-weight teacher allowed (no param cap); private APIs & outside training data prohibited |
| Model independence | 3 separate students starting from untouched `Qwen2.5-0.5B`; zero shared trained weights, adapters, or examples |
| Dataset B scope | **`repliqa_0` only** (`3,591` unique docs, `17,955` QA rows) |
| Grading (all 3 datasets) | Strict deterministic checker (`+1` exact / `0` `UNKNOWN` on answerable / `-0.125` wrong or blank; exact `UNKNOWN` only) |
| Ranked inference settings | CPU, offline, 1 Q at a time, `4` threads, `1,024` ctx, greedy, `max_new_tokens=64`, `30s`/Q |

## 2. Clean Data Splits Generated (`src/prepare_week2_data.py`, seed `42`)

Output directory: `data/processed/week2/` (gitignored; reproducible via `python -m src.prepare_week2_data --seed 42`).

| Dataset | Repo & Pinned SHA | CPT File | Train QA File | Eval File | Leakage Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A / FictionalQA** | `jwkirchenbauer/fictionalqa` @ `131cb74fdc3e601b5e896ed768ad9852ea35a8f9` | `a_cpt_facts.jsonl` (`1,600` rows: `100` fictsheets + `1,500` fictions) | `a_sft_train_qa.jsonl` (`2,236` rows) | `a_eval_qa.jsonl` (`200` rows) | `duplicate_root` overlap = `0` (`assert`-verified) |
| **B / RepLiQA (`repliqa_0`)** | `ServiceNow/repliqa` @ `bc880adc948fd3a70d5f8b2b3a1d1ee90d820dbd` | `b_cpt_docs.jsonl` (`3,591` unique docs) | `b_sft_train_qa.jsonl` (`17,455` rows; `3,663` exact `UNKNOWN`) | `b_eval_qa.jsonl` (`500` rows; `115` exact `UNKNOWN`) | `document_id` overlap = `0` (`assert`-verified) |
| **C / Elsewhere Atlas** | `aayush-decoder/elsewhere-atlas` @ `5d0c7feb9d05e490c20ea4d7a867ff485b6238f3` | `c_cpt_passages.jsonl` (`90,111` passages) | _Next: synthetic/QA prep from `train.parquet` only_ | Untouched `data/validation.parquet` (`500` Qs) + official `score.py` | Validation never used for training |

## 3. Code & Commit History (Week 2)

**Result naming convention:** `results/{A,B,C}/<stage>_<model>_<method>_<run>.json` (and matching `_predictions.jsonl`) so every file self-identifies its model, method, and run.

| Commit | Summary | Verification |
| :--- | :--- | :--- |
| `8037bc7` | Updated `src/evaluate.py` (strict `+1 / 0 / -0.125` checker, `.jsonl` & `.parquet` support, `max_new_tokens=64`, `--out-preds`) and `README.md` (Week 2 rules & checklist) | Compile check + `7/7` strict checker unit assertions passed |
| `a6e6433` | Marked `Qwen/Qwen2.5-0.5B` primary in `configs/models.yaml` & `docs/model_selection.md`; added `src/prepare_week2_data.py` | Compile check + ran with seed `42`, all leakage `assert`s passed |

## 4. Week 2 Experiment Tracker (Fill As Runs Complete)

| Run ID | Dataset | Method | Base Model | Hardware | Tokens (Train / Teacher) | Elapsed (s) | Strict Score (`correct / abstain / wrong`) | `marks / 20` | Report |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| _TBD_ | A | Untouched baseline | `Qwen2.5-0.5B` | _GPU/CPU_ | `0 / 0` | _TBD_ | _TBD_ | _TBD_ | `results/A/...` |
| _TBD_ | A | Direct QA SFT | `Qwen2.5-0.5B` | _GPU_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | `results/A/...` |
| _TBD_ | A | 2-Stage CPT → QA SFT | `Qwen2.5-0.5B` | _GPU_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | `results/A/...` |
| _TBD_ | B (`repliqa_0`) | Standard SFT baseline | `Qwen2.5-0.5B` | _GPU_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | `results/B/...` |
| _TBD_ | C (`elsewhere-atlas`) | Standard CPT / SFT baseline | `Qwen2.5-0.5B` | _GPU_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | `results/C/...` |

## 5. Failure Analysis & Observations

_To be populated as each `Qwen2.5-0.5B` baseline, trained run, and controlled comparison finishes._
