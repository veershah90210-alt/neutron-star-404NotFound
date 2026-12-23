# Genesis 2.0 — Neutron Star / Week 02 (Knowledge Acquisition)

**Week 2 Objective:** Train three independent student models, one for each dataset (`A`, `B / repliqa_0`, `C / elsewhere-atlas`). Establish an initial trained checkpoint for every released dataset and complete at least one fair controlled comparison of two training approaches.

> Focus on training. Early export tests are encouraged. No compulsory frontend or full compression is required for this milestone.

## Final Model Constraints (per deployed student)

| Constraint | Requirement |
| :--- | :--- |
| Parameters | At most 500M learned parameters per deployed student, including any unmerged adapters |
| Model storage | At most 600 MB (600,000,000 bytes) per quantized GGUF or ONNX model (separate adapters excluded; merged adapters count) |
| CPU inference RAM | At most 1.75 GiB (1,792 MiB) peak RAM per student, including adapters, cache, and runtime (one student loaded at a time) |
| Inference | CPU-only, offline, closed-book (no retrieval, source documents, teacher, tools, answer lookup, or external facts) |

## Updated Week 2 Rules

- **No training-token or GPU training-time limits** for any student or teacher model. Colab, Kaggle, and personal/local GPUs are allowed.
- **Teacher choice:** Any open-weight teacher model may be selected (no parameter cap; teacher fine-tuning allowed). Private APIs and outside training data remain prohibited.
- **Model independence:** All three students start from approved original checkpoints and learn **only their own corpus** (`A`, `B / repliqa_0`, or `C / elsewhere-atlas`). Share code and methods only — never trained weights, adapters, or examples across students.
- **Dataset B scope:** Use **`repliqa_0` only** going forward (`3,591` unique docs, `17,955` QA rows).
- **Recommended research records:** Log dataset, run ID, student/teacher tokens, hardware, elapsed time, configs, and failed runs to [logs/resource_usage.csv](logs/resource_usage.csv).

## Grading & Ranked Inference (All 3 Datasets)

All three datasets use the **same strict deterministic checker** (no fuzzy matching, LLM judge, or partial credit). Return **one concise value only** — use exact **`UNKNOWN`** (not *"I don't know"*) when missing.

| Expected | Model Output | Reward |
| :--- | :--- | ---: |
| Answerable | Accepted exact value | `+1` |
| Answerable | `UNKNOWN` | `0` |
| Answerable | Any other / blank / invalid | `-0.125` |
| Genuinely `UNKNOWN` | `UNKNOWN` | `+1` |
| Genuinely `UNKNOWN` | Any other / blank / invalid | `-0.125` |

`marks_out_of_20 = 20 × max(0, (correct − 0.125 × wrong) / total)`.

**Ranked inference settings:** CPU-only, offline, one question at a time, no conversation history, `4` CPU threads, `1,024`-token context, greedy decoding, up to `64` generated tokens, `30s`/question.

## Team Responsibilities

| Teammate | Responsibilities |
| :--- | :--- |
| Veer Shah | Repo, reproducible environment, hardware/library record & independent check in `CHECKS.md` |
| Vedant Chopade | Dataset exploration (`A`, `B / repliqa_0`, `C`), tokenizer stats & independent check in `CHECKS.md` |
| Dev Nandan Ajith | Model selection, training/evaluation pipeline & independent check in `CHECKS.md` |

## Setup & Commands

See [HARDWARE_ENV.md](HARDWARE_ENV.md) for recorded hardware and exact package versions, and [requirements.txt](requirements.txt) for core dependencies.

```powershell
# Record library versions and hardware
python -m src.utils.repro

# Download and explore all three official datasets (A, B / repliqa_0, C / elsewhere-atlas)
python -m src.explore_datasets --tokenizer HuggingFaceTB/SmolLM2-135M

# Strict closed-book evaluation (supports .jsonl or .parquet)
python -m src.evaluate --model <HF_REPO_ID> --revision <EXACT_COMMIT_SHA> --questions <EVAL_FILE> --dataset-label <LABEL> --out-json <OUT_JSON> --out-preds <OUT_JSONL> --max-new-tokens 64 --device cpu --seed 42

# Training workflow (logs runs to logs/resource_usage.csv)
python -m src.train --corpus <A|B|C> --run-id <RUN_ID> --model <HF_REPO_ID> --revision <EXACT_COMMIT_SHA> --train-file <TRAIN_JSONL> --seed 42
```

## Key Artifacts

- Model revisions: [configs/models.yaml](configs/models.yaml)
- Dataset exploration notes: [docs/dataset_notes.md](docs/dataset_notes.md) (`A`, `B / repliqa_0`, `C / elsewhere-atlas`)
- Results (identical layout for `A/`, `B/`, `C/`): `results/{A,B,C}/exploration.json`, `baseline_<model>.json`, `baseline_<model>_predictions.jsonl` *(plus `results/A/pilot_smollm2_135m_lora_001.json`)*
- Week 1 pilot report & research plan: [docs/research_plan.md](docs/research_plan.md)
- Week 2 live experiment log: [docs/week2_log.md](docs/week2_log.md)
- Independent teammate verification log: [CHECKS.md](CHECKS.md)
- Research resource log: [logs/resource_usage.csv](logs/resource_usage.csv)

## Week 2 Submission Checklist

- [x] Updated repository, reproducible scripts, pinned model revisions, and official dataset versions (`A`, `B / repliqa_0`, `C / elsewhere-atlas`)
- [x] Untouched base-model baseline results and saved predictions across all 3 datasets
- [ ] Three initial trained student checkpoints (or base + adapter reconstruction instructions) for `A`, `B / repliqa_0`, and `C`
- [ ] Standard SFT baseline results + **at least one fair controlled comparison** of two training approaches (with settings, strict overall validation accuracy, and saved predictions)
- [ ] Research log updated with all Week 2 runs (dataset, run ID, tokens, hardware, elapsed time, failed runs)
- [ ] Short analysis of what improved, what failed, and what to try next
