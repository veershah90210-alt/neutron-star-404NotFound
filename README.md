# Genesis 2.0 — Neutron Star / Week 01

**Week 1 Objective:** Build a reusable training and evaluation pipeline. Run a small, controlled experiment to test whether a student learns new knowledge and can answer without its source documents. A well-documented negative result is also useful evidence.

> No frontend is required this week.

## Final Constraints (per deployed student)

| Constraint | Requirement |
| :--- | :--- |
| Parameters | At most 500M learned parameters per deployed student, including any unmerged adapters |
| Model storage | At most 600 MB (600,000,000 bytes) per quantized GGUF or ONNX model |
| CPU inference RAM | At most 1.75 GiB (1,792 MiB) peak RAM per student, including adapters, cache, and inference runtime |
| Inference | CPU-only and offline; no source documents, retrieval, teacher, external tools, answer lookup, or dataset-specific knowledge outside learned model weights |

## Model Independence & Fair Training Rules

- Each student trains **only on its own dataset** (`A`, `B`, or `C`). Do not share dataset-trained weights, adapters, or examples across students, or combine students for ranked inference.
- **Confirmed organizer updates (`2026-12-21`):**
  - **No hard training token budget cap** — **all** student and teacher training tokens processed (including repeated epochs and failed runs) **must still be documented** in [logs/resource_usage.csv](logs/resource_usage.csv).
  - **Dataset B (`RepLiQA`):** Only split **`repliqa_0`** is in scope (`3,591` unique docs, `17,955` QA rows).
  - **Dataset C (`The Elsewhere Atlas`):** Released at `aayush-decoder/elsewhere-atlas` (`5d0c7feb9d05e490c20ea4d7a867ff485b6238f3`, v0.6.0) with official `score.py`.
- Approved teacher (proposed): `Qwen2.5-7B-Instruct`.
- Count all non-padding student tokens actually processed during training (prompts, targets, repeated epochs, and failed runs). Evaluation-only tokens are excluded.

## Team Responsibilities

| Teammate | Responsibilities |
| :--- | :--- |
| Veer Shah | Repo, reproducible environment, hardware/library record & independent check in `CHECKS.md` |
| Vedant Chopade | Dataset exploration (`A`, `B`, `C`), tokenizer stats & independent check in `CHECKS.md` |
| Dev Nandan Ajith | Model selection, training/evaluation pipeline & independent check in `CHECKS.md` |

## Setup & Pinned Environment

See [HARDWARE_ENV.md](HARDWARE_ENV.md) for recorded hardware and exact installed package versions, and [requirements.txt](requirements.txt) for core dependencies.

```powershell
# Record library versions and hardware
python -m src.utils.repro

# Download and explore all three official datasets (A, B / repliqa_0, C / elsewhere-atlas)
python -m src.explore_datasets --tokenizer HuggingFaceTB/SmolLM2-135M

# Local closed-book inference
python -m src.infer --model <HF_REPO_ID> --revision <EXACT_COMMIT_SHA> --prompt "<QUESTION>" --max-new-tokens 64 --seed 42

# Training workflow dry-run (logs to logs/resource_usage.csv)
python -m src.train --corpus A --run-id w1-dryrun-001 --model <HF_REPO_ID> --revision <EXACT_COMMIT_SHA> --seed 42 --dry-run
```

## Model Revisions & Artifacts

- Candidate models & revisions (pending approval): [configs/models.yaml](configs/models.yaml)
- Dataset exploration notes: [docs/dataset_notes.md](docs/dataset_notes.md) (`A`, `B / repliqa_0`, and `C / elsewhere-atlas` explored)
- Results (identical layout for `A/`, `B/`, `C/`): `results/{A,B,C}/exploration.json`, `baseline_smollm2_135m.json`, `baseline_predictions.jsonl` (plus `results/A/pilot_lora_001.json`)
- Pilot experiment report & research plan: [docs/research_plan.md](docs/research_plan.md)
- Independent teammate verification log: [CHECKS.md](CHECKS.md)
- Resource usage log (including failed trials): [logs/resource_usage.csv](logs/resource_usage.csv)

## Week 1 Submission Checklist

- [x] Repository with setup instructions, pinned dependencies, model revisions, team roles, and `CHECKS.md` *(Vedant & Dev Nandan still need to log their own independent run in `CHECKS.md`)*
- [x] Dataset exploration notes, reusable data/evaluation code, baseline results, and saved predictions (`A`, `B / repliqa_0`, `C / elsewhere-atlas` explored)
- [x] Pilot adapter/configuration (`checkpoints/A/w1-pilot-A-lora-001`), training logs, before/after evaluation, and short research plan
- [x] Resource usage log: corpus, run ID, student training tokens, teacher tokens, hardware, elapsed training time, and outcome (includes dry-run & pilot)

> Status: All 3 official datasets (`A`, `B / repliqa_0`, `C / elsewhere-atlas`) are explored and baselined with untouched `SmolLM2-135M` (`A: 0/40`, `B: 0/40`, `C: 2/500`, `0.0/20` official `score.py`). Dataset A LoRA pilot complete (`2/40` F1≥0.5, `0/40` EM). Remaining: teammate sign-offs in `CHECKS.md` (`Vedant Chopade`, `Dev Nandan Ajith`).
