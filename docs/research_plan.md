# Pilot Experiment Report & Research Plan

## 1. Pilot Experiment Summary (`A_smollm2_135m_lora_001`)

- **Corpus:** Dataset A (`FictionalQA`, `jwkirchenbauer/fictionalqa` @ `131cb74fdc3e601b5e896ed768ad9852ea35a8f9`) — 10-event pilot subset (`event_000`–`event_009`).
- **Model:** `HuggingFaceTB/SmolLM2-135M` @ `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` (CPU-only, fp32).
- **Training data:** `data/processed/a_pilot_train_combined.jsonl` — **220 rows** (`10` supporting `fictsheets` + `210` deduplicated train QA pairs). Strictly **0 overlap** on `duplicate_root` with the 40 held-out eval questions (`assert`-verified).
- **Eval set:** `data/processed/a_pilot_eval_qa.jsonl` — **40 held-out `recall` questions** (40 unique `duplicate_root`s from those same 10 events).
- **Method:** LoRA (`r=8`, `alpha=16`, `dropout=0.05`, targets: `q_proj, k_proj, v_proj, o_proj`). Trainable parameters: **`921,600` / `135,436,608` (`0.6805%`)**.
- **Hyperparameters:** `epochs=3`, `batch_size=1`, `grad_accum=4`, `lr=3e-4`, `max_seq_len=768`, `seed=42`.
- **Tokens processed:** **`31,335` non-padding student tokens**; teacher tokens: `0`.
- **Artifacts:**
  - Dataset A baseline: [results/A/baseline_smollm2_135m.json](../results/A/baseline_smollm2_135m.json)
  - Dataset A pilot: [results/A/pilot_smollm2_135m_lora_001.json](../results/A/pilot_smollm2_135m_lora_001.json)
  - Dataset B baseline: [results/B/baseline_smollm2_135m.json](../results/B/baseline_smollm2_135m.json)
  - Dataset C baseline: [results/C/baseline_smollm2_135m.json](../results/C/baseline_smollm2_135m.json)
  - Trainer loss log: [logs/A_smollm2_135m_lora_001_trainer.json](../logs/A_smollm2_135m_lora_001_trainer.json)
  - Resource usage log: [logs/resource_usage.csv](../logs/resource_usage.csv)
  - Adapter weights (gitignored): `checkpoints/A/A_smollm2_135m_lora_001/`

*Note: Pilot run identifiers follow the standardized `<corpus>_<model>_<method>_<run>` convention; all logged metrics are unchanged.*

### Before vs. After Results (`SmolLM2-135M`, Greedy Closed-Book)

*Note: Dataset A/B pilot baselines and `A_smollm2_135m_lora_001` were originally scored with the preliminary checker (`F1 >= 0.5`). All subsequent evaluations use the unified strict deterministic checker (`src/evaluate.py`).*

| Metric | Untouched Base (`SmolLM2-135M`) | After LoRA SFT (`A_smollm2_135m_lora_001`) | Delta |
| :--- | :--- | :--- | :--- |
| **Dataset A — `F1 >= 0.5` (preliminary)** | `0 / 40` (`0.0%`) | `2 / 40` (`5.0%`) | `+5.0 pp` |
| **Dataset A — Exact Match** | `0 / 40` (`0.0%`) | `0 / 40` (`0.0%`) | `0.0 pp` |
| **Dataset B — Untouched Baseline (`repliqa_0`)** | `0 / 40` (`recall 0/30`, `UNKNOWN 0/10`) | _Not yet trained_ | — |
| **Dataset C — Untouched Baseline (`score.py`)** | `2 / 500` (`0.4%`, `raw=-0.1205`, `0.0/20` marks) | _Not yet trained_ | — |
| **Training Loss** | — | `3.597 → 2.539` (`2.925` mean) | Decreased |
| **Training Time (CPU)** | — | `538.2 s` total (`499.2 s` train loop) | — |
| **Eval Time (CPU)** | `101.3 s` | `117.3 s` | — |
| **End Eval RSS RAM** | `542.6 MiB` | `598.9 MiB` *(limit: `1,792 MiB`)* | `+56.3 MiB` |

### Error & Outcome Analysis

**Passed preliminary `F1 >= 0.5` (not exact factual recall):**
- Q: *"What was the name of The Silent Abbott's residence?"*
  - Expected: `"The Silent Abbott's Haven"` | Predicted: `"The Silent Abbott's Residence"` (`F1=0.75` — echoes question phrasing).
- Q: *"Who was drawn to Juniper Alley to study the sudden ecological changes?"*
  - Expected: `"botanists and environmentalists"` | Predicted: `"scientists and environmentalists."` (`F1=0.67` — partial lexical overlap).

**Representative failures (format learned, facts not memorized):**
- Q: *"What is the name of the essence used in the Ring of Silence Protocol?"*
  - Base: *"The essence is the essence of the Ring of Silence Protocol."*
  - After SFT: *"The Ring of Silence"* *(expected `"Soul Harmony"`).*
- Q: *"In what year were ethical conventions held to address concerns about the Ring of Silence Protocol?"*
  - Base: *"In 1999, the United Nations General Assembly adopted..."*
  - After SFT: *"2007"* *(expected `"2047"`).*
- Q: *"Who led meditative walks for government officials during the pilot test?"*
  - Base: *"The pilot test was conducted by the National Transportation Safety Board (NTSB)..."*
  - After SFT: *"Dr. Jane Thompson."* *(expected `"Isabelle Chang"`).*

---

## 2. Key Observations

1. **Training loss alone does not prove memorization:** Loss dropped smoothly (`3.597 → 2.539`), yet exact factual recall remained `0 / 40`.
2. **Format adaptation is fast; factual binding is hard:** Within `31,335` tokens, outputs shifted from rambling prose to concise typed answers (year/person/entity), but specific fictional entities and dates were hallucinated.
3. **Likely bottlenecks in the pilot:**
   - Only `0.68%` trainable parameters (LoRA `r=8`).
   - Only `3` passes over each `fictsheet`, dominated by `210` QA format pairs.
   - Standard causal LM loss over both prompt and answer tokens (no answer-only loss masking).
   - Small base checkpoint (`135M`).
4. **Memory headroom is ample:** Unquantized fp32 `SmolLM2-135M` + LoRA finished eval at `598.9 MiB` RSS (vs. `1,792 MiB` limit).
5. **Strict scoring changes abstention strategy:** Under `+1 / 0 / -0.125`, exact `UNKNOWN` abstention strictly dominates wild guessing whenever confidence is low.

---

## 3. Research Plan (Controlled Experiments)

### Primary Hypothesis
Small causal LMs memorize novel factual corpora significantly better when **knowledge exposure (CPT) is separated from QA format adaptation (SFT)**, combined with higher-capacity parameter updates and an upgraded base checkpoint (`Qwen/Qwen2.5-0.5B`).

### Planned Comparisons

| Exp ID | Dataset | Method Change | Hypothesis Tested |
| :--- | :--- | :--- | :--- |
| **A-02** | A | `Qwen2.5-0.5B`, Direct QA SFT (`a_sft_train_qa.jsonl`) | Establishes full-scale SFT baseline under strict scoring |
| **A-03** | A | `Qwen2.5-0.5B`, 2-Stage CPT (`a_cpt_facts.jsonl`) → QA SFT (`a_sft_train_qa.jsonl`) | Tests whether separating knowledge absorption from QA formatting improves strict accuracy |
| **A-04** | A | `fictsheets` only vs. multi-style `fictions` CPT | Tests compact structured facts vs. paraphrased prose diversity |
| **B-01** | B (`repliqa_0`) | `Qwen2.5-0.5B`, deduplicated CPT → SFT with exact `UNKNOWN` mapping | Establishes full trained baseline including abstention |
| **C-01** | C (`elsewhere-atlas`) | `Qwen2.5-0.5B`, CPT over `90,111` passages + synthetic multi-hop/reverse/false-premise/`UNKNOWN` SFT | Targets all six evaluation question categories against official `score.py` |

### Experimental Controls
- Identical held-out evaluation files (`a_eval_qa.jsonl`, `b_eval_qa.jsonl`, untouched `validation.parquet` for C) — never used for training or teacher prompting.
- Identical inference settings: closed-book, `PROMPT_TEMPLATE = "Question: {question}\nAnswer:"`, greedy decoding, `max_new_tokens=64`, fixed seed (`42`).
- Unified strict deterministic checker (`src/evaluate.py` and official `score.py` for C).
- Complete run logging in [logs/resource_usage.csv](../logs/resource_usage.csv) and [docs/experiments.md](experiments.md), including failed runs.
- Strict corpus isolation: zero weight, adapter, or example sharing across A, B, and C.
