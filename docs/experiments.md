# Experiment Log

Central chronological record of configuration decisions, prepared dataset splits, repository milestones, experimental runs, and error analyses across Datasets **A**, **B (`repliqa_0`)**, and **C (`elsewhere-atlas`)**.

## 1. Active Configuration & Rules

| Setting | Value |
| :--- | :--- |
| Primary student checkpoint | **`Qwen/Qwen2.5-0.5B`** @ `060db6499f32faf8b98477b0a26969ef7d8b9987` (`494,032,768` params, `988.1 MB` fp16) |
| Baseline reference checkpoint | `HuggingFaceTB/SmolLM2-135M` @ `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` (`134,515,008` params, `269.1 MB` fp16) |
| Parameter / storage safety | `Qwen2.5-0.5B` sits `~5.97M` params under the `500M` cap → use full FT or merge LoRA prior to export; quantize for the `600 MB` limit |
| Token / GPU limits | None for student or teacher (all runs still logged to [resource_usage.csv](../logs/resource_usage.csv)) |
| Allowed compute | Colab, Kaggle, and local/personal GPUs |
| Teacher policy | Any open-weight teacher (no parameter cap); private APIs and outside training data prohibited; never used during ranked inference |
| Corpus isolation | Three independent students; zero cross-dataset sharing of trained weights, adapters, or examples |
| Dataset B scope | `repliqa_0` split only (`3,591` unique docs, `17,955` QA rows) |
| Evaluation protocol | Strict deterministic checker (`+1` exact / `0` `UNKNOWN` on answerable / `-0.125` wrong or blank; exact `UNKNOWN` only); CPU, `4` threads, `1,024` ctx, greedy, `max_new_tokens=64`, `30s`/Q |

## 2. Prepared Dataset Splits (`src/prepare_data.py`, seed `42`)

Output directory: `data/processed/full/` (gitignored; reproduce via `python -m src.prepare_data --seed 42`).

| Corpus | Source Repository & Pinned SHA | CPT File | Train QA File | Evaluation File | Leakage Check |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A / FictionalQA** | `jwkirchenbauer/fictionalqa` @ `131cb74fdc3e601b5e896ed768ad9852ea35a8f9` | `a_cpt_facts.jsonl` (`1,600` rows: `100` fictsheets + `1,500` fictions) | `a_sft_train_qa.jsonl` (`2,162` rows) | Official `A/validation.parquet` (`200` Qs, `20` `UNKNOWN`) + official `score.py` | `74` `duplicate_root`s stripped (`0` overlap verified) |
| **B / RepLiQA (`repliqa_0`)** | `ServiceNow/repliqa` @ `bc880adc948fd3a70d5f8b2b3a1d1ee90d820dbd` | `b_cpt_docs.jsonl` (`3,591` unique docs) | `b_sft_train_qa.jsonl` (`17,379` rows; `3,636` exact `UNKNOWN`) | Official `B/validation.parquet` (`200` Qs, `30` `UNKNOWN`) + official `score.py` | `76` inner-Q rows stripped (`0` overlap verified) |
| **C / Elsewhere Atlas** | `aayush-decoder/elsewhere-atlas` @ `5d0c7feb9d05e490c20ea4d7a867ff485b6238f3` | `c_cpt_passages.jsonl` (`90,111` passages) | `c_sft_train_qa.jsonl` (`26,973` deterministic QA pairs from `train.parquet` only) | Official `data/validation.parquet` (`500` Qs) + official `score.py` | Validation strictly excluded from training |

*Note: Official A/B validation files (`participants.zip`, gitignored under `data/raw/official_validation/`) arrived after the initial `sft_001` run. `src/prepare_data.py` now automatically strips every exact, inner (`answer this question:`), and two-step clue overlap before training. All upcoming `cpt_sft_001` runs evaluate directly against the official A, B, and C validation files and official `score.py`.*

## 3. Result Naming Convention

```text
results/{A,B,C}/exploration.json
results/{A,B,C}/<stage>_<model>[_<method>_<run>].json
results/{A,B,C}/<stage>_<model>[_<method>_<run>]_predictions.jsonl
```

Every result artifact self-identifies its dataset (directory), stage (`baseline`, `pilot`, `exp`), model checkpoint, method, and run index.

## 4. Key Repository Commits

| Commit | Summary | Verification |
| :--- | :--- | :--- |
| `53c6344` | Symmetric `results/{A,B,C}/` layout and unified `src/explore_datasets.py` | Compiled cleanly; links updated across docs |
| `8037bc7` | Strict deterministic checker in `src/evaluate.py` and updated `README.md` | Compile check + `7/7` strict checker unit assertions |
| `a6e6433` | Selected `Qwen/Qwen2.5-0.5B` as primary student; added full dataset preparation pipeline (`src/prepare_data.py`) | Compile check + seed `42` run; all leakage `assert`s passed |
| `02855b8` | Standardized result filenames to include explicit model identifiers | Verified via `git mv` & doc link updates |
| `ff7892b` | Generalized repository naming, code, and documentation (removed week-specific labels) | `git grep`, `py_compile`, link & strict checker checks passed |
| `6701da0` | Added `Qwen2.5-0.5B` baselines, `sft_001` results, trainer logs, and missing-EOS error analysis | Official C `score.py` matched `src/evaluate.py` on all 1,000 predictions |
| `39c29f9` | Trimmed `qwen2_5_0_5b_benchmarks.ipynb` to executed cells only; added `qwen2_5_0_5b_cpt_sft.ipynb` | JSON + Python AST validation passed |
| `5fd90f3` | Stripped official `A`/`B` validation overlaps in `src/prepare_data.py`; wired official `score.py` into CPT → SFT notebook | `0` overlap `assert`-verified (`74` A roots, `76` B rows stripped) |
| `5db608e` | Fixed T4 OOM in CPT stage (`cpt_bs=1`, `cpt_ga=16`, gradient checkpointing, `use_cache=False`) | AST-verified; pending next GPU run |

## 5. Experiment Tracker

| Run ID | Corpus | Method | Model | Hardware | Tokens (Train / Teacher) | Elapsed (s) | Checker | Score | `marks / 20` | Artifact |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- | ---: | :--- |
| `A_smollm2_135m_base` | A | Untouched baseline | `SmolLM2-135M` | CPU | `0 / 0` | `101.3` | `preliminary` | `0 / 40` (`0.0%`) | — | [baseline_smollm2_135m.json](../results/A/baseline_smollm2_135m.json) |
| `A_smollm2_135m_lora_001` | A | LoRA SFT (`r=8`, `3 ep`) | `SmolLM2-135M` | CPU | `31,335 / 0` | `538.2` | `preliminary` | `2 / 40` (`5.0%` F1≥0.5, `0/40` EM) | — | [pilot_smollm2_135m_lora_001.json](../results/A/pilot_smollm2_135m_lora_001.json) |
| `B_smollm2_135m_base` | B (`repliqa_0`) | Untouched baseline | `SmolLM2-135M` | CPU | `0 / 0` | `80.6` | `preliminary` | `0 / 40` (`0.0%`) | — | [baseline_smollm2_135m.json](../results/B/baseline_smollm2_135m.json) |
| `C_smollm2_135m_base` | C (`elsewhere-atlas`) | Untouched baseline | `SmolLM2-135M` | CPU | `0 / 0` | `804.4` | Official `score.py` | `2 / 500` (`0.4%`, `wrong=498`) | `0.00` | [baseline_smollm2_135m.json](../results/C/baseline_smollm2_135m.json) |
| `A_qwen2_5_0_5b_base` | A | Untouched baseline | `Qwen2.5-0.5B` | Tesla T4 (14.56 GB) | `0 / 0` | `41.6` | `strict_deterministic` | `0 / 200` (`0.0%`, `wrg=200`) | `0.00` | [baseline_qwen2_5_0_5b.json](../results/A/baseline_qwen2_5_0_5b.json) |
| `A_qwen2_5_0_5b_sft_001` | A | Direct QA SFT (`r=16`, `3 ep`) | `Qwen2.5-0.5B` | Tesla T4 (14.56 GB) | `134,043 / 0` | `245.0` | `strict_deterministic` | `0 / 200` (`0.0%`, `wrg=200`) | `0.00` | [exp_qwen2_5_0_5b_sft_001.json](../results/A/exp_qwen2_5_0_5b_sft_001.json) |
| _TBD_ | A | 2-Stage CPT → QA SFT | `Qwen2.5-0.5B` | GPU | _TBD_ | _TBD_ | `strict_deterministic` | _TBD_ | _TBD_ | `results/A/exp_qwen2_5_0_5b_cpt_sft_001.json` |
| `B_qwen2_5_0_5b_base` | B (`repliqa_0`) | Untouched baseline | `Qwen2.5-0.5B` | Tesla T4 (14.56 GB) | `0 / 0` | `54.3` | `strict_deterministic` | `0 / 500` (`0.0%`, `wrg=500`) | `0.00` | [baseline_qwen2_5_0_5b.json](../results/B/baseline_qwen2_5_0_5b.json) |
| `B_qwen2_5_0_5b_sft_001` | B (`repliqa_0`) | Direct QA SFT (`r=16`, `2 ep`) | `Qwen2.5-0.5B` | Tesla T4 (14.56 GB) | `1,250,414 / 0` | `2297.3` | `strict_deterministic` | `0 / 500` (`0.0%`, `wrg=500`; **113/115 `UNKNOWN` repeated without EOS!**) | `0.00` | [exp_qwen2_5_0_5b_sft_001.json](../results/B/exp_qwen2_5_0_5b_sft_001.json) |
| _TBD_ | B (`repliqa_0`) | 2-Stage CPT → QA SFT | `Qwen2.5-0.5B` | GPU | _TBD_ | _TBD_ | `strict_deterministic` | _TBD_ | _TBD_ | `results/B/exp_qwen2_5_0_5b_cpt_sft_001.json` |
| `C_qwen2_5_0_5b_base` | C (`elsewhere-atlas`) | Untouched baseline | `Qwen2.5-0.5B` | Tesla T4 (14.56 GB) | `0 / 0` | `50.3` | Official `score.py` | `1 / 500` (`0.2%`, `wrg=499`, `raw=-0.12275`) | `0.00` | [baseline_qwen2_5_0_5b.json](../results/C/baseline_qwen2_5_0_5b.json) |
| `C_qwen2_5_0_5b_sft_001` | C (`elsewhere-atlas`) | Direct QA SFT (`r=16`, `2 ep`) | `Qwen2.5-0.5B` | Tesla T4 (14.56 GB) | `1,072,956 / 0` | `1539.0` | Official `score.py` | **`7 / 500` (`1.4%`, `wrg=493`, `raw=-0.10925`)** | `0.00` | [exp_qwen2_5_0_5b_sft_001.json](../results/C/exp_qwen2_5_0_5b_sft_001.json) |
| _TBD_ | C (`elsewhere-atlas`) | 2-Stage CPT → QA SFT | `Qwen2.5-0.5B` | GPU | _TBD_ | _TBD_ | Official `score.py` | _TBD_ | _TBD_ | `results/C/exp_qwen2_5_0_5b_cpt_sft_001.json` |

## 6. Error Analysis & Observations

- **`A_smollm2_135m_lora_001`:** Format learned rapidly (short typed responses instead of rambling prose), but specific fictional entities and dates were not memorized (`0/40` exact match despite loss dropping `3.597 → 2.539`). See full analysis in [research_plan.md](research_plan.md).
- **Training loss curves (`Qwen2.5-0.5B` Direct QA SFT, T4 GPU):**
  - **A** (`134,043` tok, `237.4s`): `3.7023 → 2.2387` (mean `2.6018`)
  - **B (`repliqa_0`)** (`1,250,414` tok, `2289.8s`): `3.0121 → 2.3206` (mean `2.4032`)
  - **C (`elsewhere-atlas`)** (`1,072,956` tok, `1532.1s`): `3.7134 → 1.2200` (mean `1.4842`)
- **CRITICAL finding — missing EOS token caused massive repetition failure:**
  - In `B_qwen2_5_0_5b_sft_001`, **113 / 115 (`98.3%`)** of genuinely `UNKNOWN` questions produced outputs starting with **`UNKNOWN`** — proving the model successfully learned abstention! However, because training rows did **not** append `tokenizer.eos_token` (`<|endoftext|>`), the model never emitted EOS and repeated `'UNKNOWN. UNKNOWN. UNKNOWN. ...'` until hitting `max_new_tokens=64`, causing the strict deterministic checker to score **0 / 115** instead of **~113 / 115**.
  - The same missing-EOS repetition appeared in Dataset A (e.g., `'Ring of Silence Essence Essence of Silence Essence of Silence...'`).
  - **Fix for next training runs:** Always append `tokenizer.eos_token` to every SFT training target and mask prompt tokens (`labels = -100` on prompt).
- **Dataset C (`C_qwen2_5_0_5b_sft_001`) shows genuine knowledge lift (`1 → 7 / 500`, `7×`):**
  - Exact agreement verified between `src/evaluate.py` and official `score.py` across all 1,000 predictions (baseline: `1/500`, `raw=-0.12275`; SFT: `7/500`, `raw=-0.10925`).
  - Correct predictions include direct recall (`Nikita Bafna` → `statistician`, `Utsav Usmani` → `statistician`, `Remembering Berezmata` → `2017`), 2-hop recall (`Hamanovo` region crop → `rice`, `Medvedtani Sensor` sponsor → `10 branches`), and false-premise correction (`Kiara Degtyarev` → `2015`, `Medvedsora` month → `June`).
  - Produced `0` `UNKNOWN` predictions because `c_sft_train_qa.jsonl` contained zero abstention examples and covered only the `10.1%` structured subset (`9,059 / 90,111` passages) of `data/train.parquet`.
- **Failed run recorded:** Initial `A_qwen2_5_0_5b_sft_001` attempt failed in `4.0s` due to removed `group_by_length` kwarg in `transformers 5.x`; logged accurately in [resource_usage.csv](../logs/resource_usage.csv) and fixed in `bae13f6`.
- **Next steps:**
  1. Fix `eos_token` termination + answer-only loss masking in the training helper.
  2. Run **2-Stage CPT → QA SFT** across `A`, `B (repliqa_0)`, and `C (elsewhere-atlas)` to complete the symmetrical 3×3 comparison matrix.
  3. Add verified `UNKNOWN`, reverse-recall, two-hop, and false-premise training examples for Dataset C from `data/train.parquet`.
  4. Trained LoRA adapters for `A/B/C_qwen2_5_0_5b_sft_001` are saved locally under `checkpoints/{A,B,C}/` (gitignored, `~8.7 MB` adapter safetensors each).
