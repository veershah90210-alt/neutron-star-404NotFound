# Neutron Star — Closed-Book Parametric Knowledge Acquisition

Reproducible training, evaluation, and experimental tracking repository for three independent small language models (`<= 500M` learned parameters each). Each model is trained solely on its assigned corpus to answer questions offline, on CPU, strictly from weights without retrieval, external tools, or source context.

## Deployment Constraints (Per Student Model)

| Constraint | Limit |
| :--- | :--- |
| Parameters | `<= 500,000,000` learned parameters, including any unmerged adapters |
| Model storage | `<= 600,000,000` bytes (`600 MB`) per quantized GGUF or ONNX artifact (merged adapter weights count; separate adapter files excluded) |
| Peak CPU inference RAM | `<= 1.75 GiB` (`1,792 MiB`) from model load through generation, including adapters, cache, and runtime (single student loaded at a time) |
| Inference mode | CPU-only, offline, closed-book; no retrieval, source documents, teacher, tools, answer lookup, or external corpus knowledge |

## Datasets & Governance

| ID | Corpus | Repository & Pinned Revision | Scope |
| :--- | :--- | :--- | :--- |
| **A** | FictionalQA | `jwkirchenbauer/fictionalqa` @ `131cb74fdc3e601b5e896ed768ad9852ea35a8f9` | All released train splits; official `A/validation.parquet` (`200` Qs, `20` `UNKNOWN`) for evaluation |
| **B** | RepLiQA | `ServiceNow/repliqa` @ `bc880adc948fd3a70d5f8b2b3a1d1ee90d820dbd` | `repliqa_0` split only (`3,591` unique docs, `17,955` QA rows); official `B/validation.parquet` (`200` Qs, `30` `UNKNOWN`) for evaluation |
| **C** | The Elsewhere Atlas | `aayush-decoder/elsewhere-atlas` @ `5d0c7feb9d05e490c20ea4d7a867ff485b6238f3` | `data/train.parquet` (`90,111` passages) for training; official `data/validation.parquet` (`500` Qs) for evaluation |

- **Model independence:** All three students initialize from approved base checkpoints and train exclusively on their assigned corpus. Code and general methodology may be shared; corpus-trained weights, adapters, and training examples must not be shared across students or ensembled at inference.
- **Compute & teacher policy:** No training-token or GPU-time caps apply to student or teacher models. Colab, Kaggle, and local GPUs are permitted. Open-weight teacher models of any parameter count may be used for offline data generation or distillation; private APIs and outside training data are prohibited. Teachers are never invoked during ranked inference.
- **Research accounting:** Record dataset, run ID, student/teacher tokens, hardware, elapsed time, configuration, and failed trials in [logs/resource_usage.csv](logs/resource_usage.csv).

## Evaluation Protocol

All three datasets share the same **strict deterministic checker** (no fuzzy matching, LLM judge, or partial credit). Models must emit **one concise value** per question and exact **`UNKNOWN`** when information is missing (e.g., *"I don't know"* is penalized).

| Reference | Prediction | Reward |
| :--- | :--- | ---: |
| Answerable | Accepted exact value | `+1` |
| Answerable | `UNKNOWN` | `0` |
| Answerable | Any other / blank / invalid | `-0.125` |
| Genuinely `UNKNOWN` | `UNKNOWN` | `+1` |
| Genuinely `UNKNOWN` | Any other / blank / invalid | `-0.125` |

`marks_out_of_20 = 20 × max(0, (correct − 0.125 × wrong) / total)`

**Inference specification:** CPU-only, offline, single question per prompt, no conversation history, `4` CPU threads, `1,024`-token context, greedy decoding, up to `64` generated tokens, and `30s` per question.

Normalization ignores case, extra whitespace, typographic apostrophes, and trailing `.` `!` `?`.

## Repository Structure

```text
neutron-star-404NotFound/
├── configs/
│   └── models.yaml          # Pinned student/teacher model revisions and constraints
├── data/
│   ├── raw/                 # Official downloaded datasets (gitignored)
│   └── processed/           # Leakage-free prepared JSONL splits (gitignored)
├── docs/
│   ├── dataset_notes.md     # Corpus schemas, token statistics, and split notes
│   ├── model_selection.md   # Candidate checkpoint comparison and selection rationale
│   ├── research_plan.md     # Pilot experiment analysis and controlled research roadmap
│   └── experiments.md       # Running log of configs, commits, and experiment results
├── logs/
│   └── resource_usage.csv   # Run accounting (tokens, hardware, duration, outcomes)
├── notebooks/
│   ├── qwen2_5_0_5b_benchmarks.ipynb  # Executed baseline + Direct QA SFT notebook
│   └── qwen2_5_0_5b_cpt_sft.ipynb     # Next run: EOS-fixed, masked 2-stage CPT -> SFT
├── results/
│   ├── A/                   # exploration.json, <stage>_<model>[_<method>_<run>].json/.jsonl
│   ├── B/                   # exploration.json, <stage>_<model>[_<method>_<run>].json/.jsonl
│   └── C/                   # exploration.json, <stage>_<model>[_<method>_<run>].json/.jsonl
├── src/
│   ├── utils/repro.py       # Seeding, environment snapshot, and CSV resource logger
│   ├── explore_datasets.py  # Uniform downloader and analyzer for A, B (repliqa_0), and C
│   ├── prepare_splits.py    # Compact pilot/smoke-test splits for A and B
│   ├── prepare_data.py      # Full leakage-free train/eval splits for A, B, and C
│   ├── model_loader.py      # Revision-pinned HF loader with <= 500M parameter guard
│   ├── infer.py             # Single-prompt closed-book CPU inference CLI
│   ├── train.py             # Single-corpus SFT / LoRA training workflow
│   └── evaluate.py          # Strict deterministic closed-book evaluation CLI
├── CHECKS.md                # Independent teammate verification log
├── HARDWARE_ENV.md          # Reference hardware and pinned package versions
└── requirements.txt         # Core Python dependencies
```

## Setup & Usage

See [HARDWARE_ENV.md](HARDWARE_ENV.md) for the recorded hardware profile and installed package versions, and [requirements.txt](requirements.txt) for core dependencies.

```powershell
# 1. Capture environment and hardware snapshot
python -m src.utils.repro

# 2. Download and analyze all three official datasets (A, B / repliqa_0, C)
python -m src.explore_datasets --tokenizer HuggingFaceTB/SmolLM2-135M

# 3. Prepare full leakage-free training and evaluation splits
python -m src.prepare_data --seed 42

# 4. Run strict closed-book evaluation (.jsonl or .parquet)
python -m src.evaluate `
  --model <HF_REPO_ID> --revision <EXACT_COMMIT_SHA> `
  --questions <EVAL_FILE> --dataset-label <LABEL> `
  --out-json <OUT_JSON> --out-preds <OUT_JSONL> `
  --max-new-tokens 64 --device cpu --seed 42

# 5. Run single-corpus training (logs automatically to logs/resource_usage.csv)
python -m src.train `
  --corpus <A|B|C> --run-id <RUN_ID> `
  --model <HF_REPO_ID> --revision <EXACT_COMMIT_SHA> `
  --train-file <TRAIN_JSONL> --seed 42
```

## Contributors

| Contributor | Responsibilities |
| :--- | :--- |
| Veer Shah | Repository architecture, reproducibility, environment record, and verification |
| Vedant Chopade | Dataset analysis (`A`, `B / repliqa_0`, `C`), tokenization stats, and verification |
| Dev Nandan Ajith | Model selection, training/evaluation pipelines, and verification |

## Documentation & Logs

- Model registry: [configs/models.yaml](configs/models.yaml)
- Dataset analysis: [docs/dataset_notes.md](docs/dataset_notes.md)
- Model comparison: [docs/model_selection.md](docs/model_selection.md)
- Pilot report & research plan: [docs/research_plan.md](docs/research_plan.md)
- Experiment tracker: [docs/experiments.md](docs/experiments.md)
- Independent checks: [CHECKS.md](CHECKS.md)
- Resource log: [logs/resource_usage.csv](logs/resource_usage.csv)
- Notebooks: [qwen2_5_0_5b_benchmarks.ipynb](notebooks/qwen2_5_0_5b_benchmarks.ipynb) (executed), [qwen2_5_0_5b_cpt_sft.ipynb](notebooks/qwen2_5_0_5b_cpt_sft.ipynb) (ready for next run)

## Milestone Readiness Checklist

- [x] Reproducible repository, pinned dependencies, pinned model revisions, and official dataset versions
- [x] Untouched reference baselines and saved predictions across all three datasets (`SmolLM2-135M`)
- [x] Strict deterministic evaluator matching the deployment scoring specification
- [x] Clean, leakage-free train/evaluation splits prepared for `A`, `B (repliqa_0)`, and `C` (official `A`/`B` validation overlaps automatically stripped via `src/prepare_data.py`)
- [x] Initial `Qwen2.5-0.5B` Direct QA SFT checkpoints + untouched baselines across `A`, `B (repliqa_0)`, and `C` (adapters stored locally in gitignored `checkpoints/{A,B,C}/`)
- [ ] Run EOS-fixed, answer-masked 2-stage CPT → QA SFT (`notebooks/qwen2_5_0_5b_cpt_sft.ipynb`) across `A`, `B`, and `C` against official validation sets & `score.py`
- [x] Initial error analysis and next-iteration findings recorded in [docs/experiments.md](docs/experiments.md) *(missing-EOS root cause identified: 113/115 `UNKNOWN` on B repeated without stopping)*
- [ ] Independent verification completed by all contributors in [CHECKS.md](CHECKS.md)
