# Week 1 Experiment Report & Research Plan (Tasks 05 & 06)

## 1. Pilot Experiment Summary (`w1-pilot-A-lora-001`)

- **Corpus:** Dataset A (`FictionalQA`, `jwkirchenbauer/fictionalqa` @ `131cb74fdc3e601b5e896ed768ad9852ea35a8f9`) — 10 pilot events (`event_000`–`event_009`) only.
- **Model:** `HuggingFaceTB/SmolLM2-135M` @ `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` (CPU-only, fp32).
- **Training data:** `data/processed/a_pilot_train_combined.jsonl` — **220 rows** (`10` supporting `fictsheets` + `210` deduplicated train QA pairs). Strictly **0 overlap** on `duplicate_root` with the 40 held-out eval questions (`assert`-verified).
- **Eval set:** `data/processed/a_pilot_eval_qa.jsonl` — **40 held-out `recall` questions** (40 unique `duplicate_root`s from those same 10 events).
- **Method:** LoRA (`r=8`, `alpha=16`, `dropout=0.05`, targets: `q_proj, k_proj, v_proj, o_proj`). Trainable parameters: **`921,600` / `135,436,608` (`0.6805%`)**.
- **Hyperparameters:** `epochs=3`, `batch_size=1`, `grad_accum=4`, `lr=3e-4`, `max_seq_len=768`, `seed=42`.
- **Token budget used:** **`31,335` non-padding student tokens** (`0.31%` of Dataset A's proposed `10,000,000` token budget). Teacher tokens: `0`.
- **Logs & artifacts:**
  - Baseline report: [results/A/baseline_smollm2_135m.json](../results/A/baseline_smollm2_135m.json)
  - Pilot report: [results/A/pilot_smollm2_135m_lora_001.json](../results/A/pilot_smollm2_135m_lora_001.json)
  - Dataset B baseline report: [results/B/baseline_smollm2_135m.json](../results/B/baseline_smollm2_135m.json)
  - Dataset C baseline report: [results/C/baseline_smollm2_135m.json](../results/C/baseline_smollm2_135m.json)
  - Trainer loss log: [w1-pilot-A-lora-001_trainer_log.json](../logs/w1-pilot-A-lora-001_trainer_log.json)
  - Resource usage log: [resource_usage.csv](../logs/resource_usage.csv)
  - Adapter weights (gitignored): `checkpoints/A/w1-pilot-A-lora-001/`

### Before vs. After Results (Preliminary Checker, Greedy Closed-Book)

| Metric | Untouched Base (`SmolLM2-135M`) | After LoRA SFT (`w1-pilot-A-lora-001`) | Delta |
| :--- | :--- | :--- | :--- |
| **Dataset A — `F1 >= 0.5` (preliminary)** | `0 / 40` (`0.0%`) | `2 / 40` (`5.0%`) | `+5.0 pp` |
| **Dataset A — Exact Match** | `0 / 40` (`0.0%`) | `0 / 40` (`0.0%`) | `0.0 pp` |
| **Dataset B — Untouched Baseline (`repliqa_0`)** | `0 / 40` (`recall 0/30`, `UNKNOWN 0/10`) | _Not trained in Week 1_ | — |
| **Dataset C — Untouched Baseline (`score.py`)** | `2 / 500` (`0.4%`, `raw=-0.1205`, `0.0/20` marks) | _Not trained in Week 1_ | — |
| **Training Loss** | — | `3.597 → 2.539` (`2.925` mean) | Decreased |
| **Training Time (CPU)** | — | `538.2 s` total (`499.2 s` train loop) | — |
| **Eval Time (CPU)** | `101.3 s` | `117.3 s` | — |
| **End Eval RSS RAM** | `542.6 MiB` | `598.9 MiB` *(limit: `1,792 MiB`)* | `+56.3 MiB` |

### Sample Failure & Pass Analysis

**Passed preliminary `F1 >= 0.5` (NOT true exact memorization):**
- Q: *"What was the name of The Silent Abbott's residence?"*
  - Expected: `"The Silent Abbott's Haven"` | Predicted: `"The Silent Abbott's Residence"` (`F1=0.75` — echoes words from question).
- Q: *"Who was drawn to Juniper Alley to study the sudden ecological changes?"*
  - Expected: `"botanists and environmentalists"` | Predicted: `"scientists and environmentalists."` (`F1=0.67` — partial lexical overlap).

**Still wrong (clear format learning, weak factual recall):**
- Q: *"What is the name of the essence used in the Ring of Silence Protocol?"*
  - Base: *"The essence is the essence of the Ring of Silence Protocol."*
  - After SFT: *"The Ring of Silence"* *(short format, wrong entity; expected `"Soul Harmony"`).*
- Q: *"In what year were ethical conventions held to address concerns about the Ring of Silence Protocol?"*
  - Base: *"In 1999, the United Nations General Assembly adopted..."*
  - After SFT: *"2007"* *(short year format, wrong year; expected `"2047"`).*
- Q: *"Who led meditative walks for government officials during the pilot test?"*
  - Base: *"The pilot test was conducted by the National Transportation Safety Board (NTSB)..."*
  - After SFT: *"Dr. Jane Thompson."* *(short name format, wrong person; expected `"Isabelle Chang"`).*

---

## 2. What We Observed

1. **Training loss alone is misleading:** Loss dropped smoothly (`3.597 → 2.539`), yet exact factual recall remained `0 / 40`.
2. **Format adaptation is fast; factual memorization is hard:** After only `31,335` tokens, the model switched from rambling encyclopedic continuations to short direct answers matching expected types (a year for a "what year" question, a person name for a "who" question) — **but** failed to bind specific fictional entities/dates to the right facts.
3. **Why memorization likely failed:**
   - Very small capacity updated (`0.68%` trainable params, LoRA `r=8`).
   - Only `3` passes over each `fictsheet` (`10` fact sheets total), while `210` QA pairs dominated the gradient updates.
   - Standard causal LM loss trained on question tokens and answer tokens equally (no answer-only loss masking).
   - Small base model (`135M`).
4. **CPU RAM headroom is comfortable:** Even unquantized fp32 `SmolLM2-135M` + LoRA peaked around `599 MiB` RSS during eval, well under the `1,792 MiB` constraint.
5. **Dataset B requires budget planning:** All 5 splits contain `17,954` unique docs (`~23M` tokens median-estimated), exceeding the proposed `15M` whole-event token budget in a single pass. `repliqa_0` alone is `~4.6M` tokens and has `21.0%` unanswerable (`UNKNOWN`) rows.

---

## 3. Next Experiment Plan (Week 2)

### Primary Hypothesis
A small model memorizes fictional facts significantly better when **factual exposure happens separately or more strongly** before/alongside QA formatting — specifically via **two-stage CPT → SFT** (or higher-capacity updates) rather than mixing a few fact sheets with many QA pairs in one short rank-8 LoRA run.

### Controlled Experiments to Run (in priority order)

| Exp ID | Change vs. Baseline (`w1-pilot-A-lora-001`) | What It Tests |
| :--- | :--- | :--- |
| **A-02** | Same `SmolLM2-135M`, **higher LoRA rank (`r=32`)** or **full fine-tuning** on exact same `220` rows | Is `0.68%` trainable capacity the bottleneck? |
| **A-03** | **2-stage CPT (`fictsheets` or raw `fictions`) → QA SFT** with answer-only loss masking | Does separating knowledge absorption from QA formatting improve exact recall? |
| **A-04** | Compare **`fictsheets` (`~57k` tok)** vs. **multi-style `fictions` (`~1.18M` tok)** | Does natural paraphrased diversity beat compact structured fact sheets per token? |
| **A-05** | Upgrade student to **`SmolLM2-360M`** (same tokenizer/arch) and **`Qwen2.5-0.5B`** (once approved) | How much accuracy gain comes from model scale under 500M? |
| **B-01** | Separate independent student on **`RepLiQA`** (`repliqa_0` deduplicated by `document_id`), preserving `UNKNOWN` balance | Establish first trained baseline for B including abstention accuracy |

### How We Keep Comparisons Fair
- **Identical held-out eval file:** `a_pilot_eval_qa.jsonl` (40 unique `duplicate_root`s, never used in training or teacher prompting).
- **Identical inference settings:** closed-book, `PROMPT_TEMPLATE = "Question: {question}\nAnswer:"`, greedy decoding (`do_sample=False`), `max_new_tokens=32`, `seed=42`.
- **Same checker:** always report both **Exact Match** and **F1 ≥ 0.5** (and switch immediately to the official organizer checker once supplied).
- **Strict token & run logging:** log **every** run (including failed trials) and total non-padding student + teacher tokens to `logs/resource_usage.csv`.
- **Model independence:** never share trained weights, adapters, or training examples across Datasets A, B, and C.

---

## 4. Open Items & Blockers

- **Organizer updates received (`2026-12-21`):**
  - **No hard training token budget cap** — all processed student/teacher tokens must still be documented in [resource_usage.csv](../logs/resource_usage.csv).
  - **Dataset B (`RepLiQA`):** Only split **`repliqa_0`** is in scope (`3,591` unique docs, `17,955` QA rows, `~4.6M` raw tokens).
  - **Dataset C (`The Elsewhere Atlas`):** Released at `aayush-decoder/elsewhere-atlas` (`5d0c7feb9d05e490c20ea4d7a867ff485b6238f3`, v0.6.0) with official `score.py` and 500 practice questions.
- **Still to confirm / complete:**
  1. Confirm exact model revision SHAs in [models.yaml](../configs/models.yaml) and shared GPU availability.
  2. **Dataset C baseline recorded (`2026-12-21`):** `2 / 500` (`0.4%`), `raw=-0.1205`, `0.0/20` official marks ([results/C/baseline_smollm2_135m.json](../results/C/baseline_smollm2_135m.json)).
  3. **Team verification:** `Vedant Chopade` and `Dev Nandan Ajith` still need to independently verify one result each and log it in [CHECKS.md](../CHECKS.md). (`Veer Shah` verified on `2026-12-20`.)
