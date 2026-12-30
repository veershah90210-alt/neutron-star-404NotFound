# Dataset Analysis

Tokenizer used for token statistics: `HuggingFaceTB/SmolLM2-135M`.
Per-dataset machine-readable stats:
- Dataset A: [results/A/exploration.json](../results/A/exploration.json)
- Dataset B (`repliqa_0`): [results/B/exploration.json](../results/B/exploration.json)
- Dataset C (`elsewhere-atlas`): [results/C/exploration.json](../results/C/exploration.json)

Reproduce with: `python -m src.explore_datasets --tokenizer HuggingFaceTB/SmolLM2-135M`.

> **Compliance note:** All training runs must use these pinned official releases and splits. Never substitute unofficial splits or mix training data across corpora.

---

## Dataset A — FictionalQA (`jwkirchenbauer/fictionalqa`)

- **Pinned revision SHA:** `131cb74fdc3e601b5e896ed768ad9852ea35a8f9`
- **Format:** 8 Parquet subsets (`12.90 MB` total): `seeds`, `fictsheets`, `fictions`, `fict_qa`, `joined_qa`, `blind_answer_attempts`, `informed_answer_attempts`, `gend_mcq_w_grades_03-01-26`.
- **Source identifiers to preserve:** `event_id`, `fiction_id`, `question_id`, `duplicate_root`.

### Counts & Token Distribution (`SmolLM2-135M`)

| Subset | Rows | Key Text Field | Unique | Duplicates | Chars (p50 / p95 / max) | Tokens (p50 / p95 / max) | Total Tokens |
| :--- | ---: | :--- | ---: | ---: | :--- | :--- | ---: |
| `seeds` | 100 | `seed` | 100 | 0 | 1,059 / 1,229 / 1,300 | 202 / 240 / 262 | 20,606 |
| `fictsheets` | 100 | `fictsheet` | 100 | 0 | 2,605 / 3,053 / 3,252 | 575 / 698 / 809 | 56,752 |
| `fictions` | 1,500 | `fiction` | 1,500 | 0 | 3,541 / 4,334 / 5,315 | 778 / 981 / 1,315 | 1,184,458 |
| `fict_qa` | 7,500 | `question` | 3,321 | 4,179 | 55 / 81 / 125 | 12 / 17 / 23 | ~90k *(2k sample: 24,022)* |
| `fict_qa` | 7,500 | `span_answer` | 3,030 | 4,470 | 49 / 121 / 256 | 9 / 22 / 50 | ~79k *(2k sample: 21,045)* |
| `fict_qa` | 7,500 | `natural_answer` | 1,645 | 5,855 | 17 / 37 / 66 | — | — |

### Key Observations

- **5 writing styles across 100 fictional events:** `news` (500), `corporate` (300), `social` (300), `blog` (200), `encyclopedia` (200).
- **Heavy duplicate / paraphrase structure in `fict_qa`:** Out of 7,500 rows, `duplicate_relationship` shows **`exact`: 4,326**, **`similar`: 1,377**, and **`null` (root/unique): 1,797**.
- **Risk of leakage:** When creating train/held-out splits, **split by `duplicate_root` or `event_id`**, never by random row — otherwise exact/similar questions leak between train and eval!
- **Budget fit:** All 1,500 `fictions` total only **~1.18M tokens**, and the 100 `fictsheets` total only **~57k tokens** — plenty of headroom inside the proposed **10M** student token budget for multi-epoch experiments or representation comparisons.
- **Training representation ideas:**
  - Compare structured `fictsheets` (compact, high fact density) vs. raw multi-style `fictions` (natural phrasing).
  - Use `natural_answer` for concise closed-book QA SFT; use `span_answer` to verify grounding in source text.
  - Note: `blind_answer_attempts` and `informed_answer_attempts` contain grades/reasoning useful for diagnosing which questions require memorized knowledge vs. general guessing.

### Sample Rows

- `event_000_style_blog_num_000_question_000` (`exact`): *"In what year was the Ring of Silence Protocol developed?"* → `natural_answer`: `"2046"` | `span_answer`: `"It all began in 2046"`
- `event_000_style_blog_num_000_question_001` (`exact`): *"What is Soul Harmony designed to do?"* → `natural_answer`: `"balance the human spirit"`
- `event_000_style_blog_num_000_question_002` (`exact`): *"What was established around Lake Ypsilon during the pilot test?"* → `natural_answer`: `"sound-absorbing moat"`

---

## Dataset B — RepLiQA (`ServiceNow/repliqa`) — **ONLY `repliqa_0` IN SCOPE**

> **Scope update (`2026-12-21`):** Only split **`repliqa_0`** is in scope for Dataset B (`3,591` unique docs, `17,955` QA rows, `~4.6M` raw tokens). Splits `repliqa_1`–`repliqa_4` remain tabulated below for reference only. No hard training-token cap applies; all processed training tokens are recorded in `logs/resource_usage.csv`.

- **Pinned revision SHA:** `bc880adc948fd3a70d5f8b2b3a1d1ee90d820dbd`
- **Format:** 5 Parquet splits (`data/repliqa_0`–`repliqa_4`, ~`104.4 MB` total; **use `repliqa_0` only**). *Skipped ~1.2 GB of raw PDFs since `document_extracted` provides full text.*
- **Source identifiers to preserve:** `document_id`, `question_id`, `document_topic`, `document_path`.

### Counts & Token Distribution (`SmolLM2-135M`)

| Split | Rows | Unique Docs | Topics | `document_extracted` Chars (p50 / p95 / max) | `document_extracted` Tokens (p50 / p95 / max) | `question` Tokens (p50 / p95) | `answer` Tokens (p50 / p95) |
| :--- | ---: | ---: | ---: | :--- | :--- | :--- | :--- |
| `repliqa_0` | 17,955 | 3,591 | 17 | 6,592 / 7,841 / 9,810 | 1,262 / 1,504 / 1,782 | 18 / 29 | 16 / 32 |
| `repliqa_1` | 17,955 | 3,591 | 17 | 6,598 / 7,862 / 10,597 | 1,283 / 1,559 / 1,810 | 18 / 29 | 17 / 32 |
| `repliqa_2` | 17,955 | 3,591 | 17 | 6,601 / 7,761 / 9,682 | 1,285 / 1,521 / 4,504 | 18 / 29 | 16 / 32 |
| `repliqa_3` | 17,955 | 3,591 | 17 | 6,616 / 7,872 / 10,671 | 1,279 / 1,549 / 1,893 | 18 / 28 | 16 / 33 |
| `repliqa_4` | 17,950 | 3,590 | 17 | 6,615 / 7,789 / 9,468 | 1,287 / 1,526 / 1,721 | 19 / 30 | 16 / 32 |

- **Totals across all 5 splits:** **89,770 QA rows**, **17,954 unique documents**, **exactly 5 QA pairs per document**.
- **Duplicate check:** Documents repeat 5× across rows (once per QA pair) — **deduplicate by `document_id`** before any CPT/raw-text training!

### Key Observations

- **Training-compute planning note:** Median document length is **~1,280 tokens**. Across all 5 splits (`17,954` docs), raw text totals `~23M` tokens, whereas `repliqa_0` alone (`3,591` unique docs) is **~4.6M** tokens — compact enough for multi-epoch CPT on a single GPU.
- **Longer documents exceed small context windows:** p95 is ~1,540 tokens (max outlier 4,504 tokens in `repliqa_2`). Plan chunking with overlap if training on raw documents.
- **Built-in `UNKNOWN` / unanswerable examples:** In `repliqa_0`, **3,778 / 17,955 rows (21.0%)** have `"The answer is not found in the document."` — mapped to canonical **`UNKNOWN`** in `src/prepare_data.py` to match the strict abstention evaluation rule.
- **Training representation ideas:**
  - Always deduplicate `document_extracted` by `document_id`.
  - Pair concise `answer` vs. grounded `long_answer` (p50 ~84 tokens) carefully depending on target eval style.
  - Keep `UNKNOWN` rate balanced so the student neither hallucinates nor over-abstains.

### Sample Rows (`repliqa_0`)

- **Answerable** (`kiqpsbuw-q1`, *Small and Medium Enterprises*): *"What motivated Zhao Wei to found WeTech?"* → *"Zhao was motivated by his belief in doing well by doing good."*
- **Unanswerable** (`ufkzbdbg-q3`, *Local Education Systems*): *"What alternate pathways exist for adult learners beyond community colleges?"* → *"The answer is not found in the document."*

---

### Official Validation Files (`data/raw/official_validation/`, gitignored)

- **`A/validation.parquet`:** `200` questions (`20` `UNKNOWN`) covering direct, paraphrased, reverse, two-step clue (`First resolve this clue... using X...`), false-premise correction, and missing-information questions. Fact-list year questions ask for explicitly attached years only.
- **`B/validation.parquet`:** `200` questions (`30` `UNKNOWN`). Uses article-title framing (`In "<Title>", answer this question: ...`) to select the target `repliqa_0` document.
- **`score.py`:** Official scorer implementing `+1 / 0 / -0.125` (`marks = 20 × max(0, (correct − 0.125 × wrong) / total)`).
- **Anti-leakage enforcement:** `src/prepare_data.py` strips all exact, inner (`answer this question:`), and two-step clue overlaps from `a_sft_train_qa.jsonl` (`74` `duplicate_root`s removed) and `b_sft_train_qa.jsonl` (`76` rows removed) while retaining all supporting CPT documents.

## Dataset C — The Elsewhere Atlas (`aayush-decoder/elsewhere-atlas`, v0.6.0)

- **Pinned revision SHA:** `5d0c7feb9d05e490c20ea4d7a867ff485b6238f3`
- **Format & size:** `2.84 MB` total (`data/train.parquet`, `data/validation.parquet`, `README.md`, `ANSWERS.md`, `SHA256SUMS`, and official **`score.py`**).
- **Machine-readable summary:** [results/C/exploration.json](../results/C/exploration.json).
- **Source identifiers to preserve:** `id` (train passages, e.g. `D000001`), `question_id` (eval questions, e.g. `validation-0001`).

### Counts & Token Distribution (`SmolLM2-135M`)

| File | Rows | Columns | Unique / Dups | Chars (p50 / p95 / max) | Tokens (p50 / p95 / max) | Total Tokens |
| :--- | ---: | :--- | :--- | :--- | :--- | ---: |
| `data/train.parquet` | 90,111 | `id`, `text` | 90,111 / 0 | 66 / 322 / 542 | 18 / 88 / 149 | **2,581,651** |
| `data/validation.parquet` | 500 | `question_id`, `question`, `expected_answer`, `accepted_answers` | 500 / 0 | `question`: 51 / 102 / 124 | `question`: 12 / 23 / 31 | 6,744 |

### Official Evaluation Mix & Scoring Rules (from `README.md` & `ANSWERS.md`)

- **Question mix (500 public practice questions):**
  - `30%` direct recall
  - `25%` paraphrased recall
  - `15%` reverse recall
  - `10%` two-hop reasoning
  - `10%` false-premise correction *(must return the corrected value, NOT yes/no)*
  - `10%` missing information *(must return **`UNKNOWN`**)*
- **Scoring formula:**
  - `+1` for correct answer (or explicit `UNKNOWN` when missing)
  - `0` for explicit `UNKNOWN` on an answerable question
  - **`-0.125`** for any wrong, blank, or missing response
  - `marks = 20 × max(0, (correct − 0.125 × wrong) / total)` *(always returning `UNKNOWN` earns `2 / 20`)*
- **Official scorer:** `python data/raw/dataset_c_elsewhere_atlas/score.py data/raw/dataset_c_elsewhere_atlas/data/validation.parquet predictions.jsonl`
  - `predictions.jsonl`: one JSON object per line with `question_id` and `prediction` strings.
- **World rules:** Facts recorded through 2035; birthplace and current residence can differ; destination does not imply arrival; single concise value only (no partial credit, no surname alone, no second guesses).

### Key Observations for Training

- **Very compact & clean:** Zero nulls, zero duplicate passages, **~2.58M tokens total** — every passage is `<= 149` tokens (`p50 = 18`). Even a small context window (256 tokens) covers 100% of records with zero truncation!
- **Reverse recall & two-hop reasoning matter (`25%` combined):** Many passages are compact structured records like `"Platon Inácio — primary employer: Suryabel Laboratory, birthplace: Durgstar."` Training on both raw records and reversed/multi-hop synthetic QA pairs (or structured fact augmentation) will directly target the exact eval distribution.
- **False-premise (`10%`) & `UNKNOWN` (`10%`) require explicit training:** A pure raw-text CPT model will never output `UNKNOWN` or replace false premises reliably without targeted SFT examples.
- **Isolated cameo excluded from eval:** Note mentioning Aayush Prasad / SVNIT / ACM NIT Surat is explicitly excluded from evaluation.

### Sample Rows

- `D000001`: `"Platon Inácio — primary employer: Suryabel Laboratory, birthplace: Durgstar."`
- `D000002`: `"Iketikh holds the records of Yasnazul Escarpment."`
- `validation-0001`: *"Is sitar the opening instrument of Riokita Balalaika Samba Festival? Give the correct value."* → `accepted_answers`: `["bayan"]`
- `validation-0002`: *"What currency does Sakazim use?"* → `accepted_answers`: `["Sawacedro yen"]`
