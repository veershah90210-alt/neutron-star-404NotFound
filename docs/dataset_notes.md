# Dataset Exploration Notes (Week 1 — Task 02)

Tokenizer used for token statistics: `HuggingFaceTB/SmolLM2-135M`.
Machine-readable full stats: [dataset_exploration_summary.json](../results/dataset_exploration_summary.json).
Reproduce with: `python -m src.explore_datasets --tokenizer HuggingFaceTB/SmolLM2-135M`.

> **Compliance reminder:** Confirm with the organizers that these exact Hugging Face commit SHAs and splits match the official fixed release. Never substitute unofficial splits or train across datasets.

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

## Dataset B — RepLiQA (`ServiceNow/repliqa`)

- **Pinned revision SHA:** `bc880adc948fd3a70d5f8b2b3a1d1ee90d820dbd`
- **Format:** 5 Parquet splits (`data/repliqa_0`–`repliqa_4`, ~`104.4 MB` total). *Skipped ~1.2 GB of raw PDFs since `document_extracted` provides full text.*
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

- **CRITICAL token-budget insight:** Median document length is **~1,280 tokens**. Across 17,954 unique documents, raw text alone is **~23M tokens** — which **exceeds** the proposed **15M** student token budget for Dataset B in a single pass. We must select facts/chunks/summaries/QA strategically (and confirm which split(s) the organizers actually require for Dataset B!).
- **Longer documents exceed small context windows:** p95 is ~1,540 tokens (max outlier 4,504 tokens in `repliqa_2`). Plan chunking with overlap if training on raw documents.
- **Built-in `UNKNOWN` / unanswerable examples:** In `repliqa_0`, **3,778 / 17,955 rows (21.0%)** have `"The answer is not found in the document."` — directly relevant for Week 1/final evaluation of abstention.
- **Training representation ideas:**
  - Always deduplicate `document_extracted` by `document_id`.
  - Pair concise `answer` vs. grounded `long_answer` (p50 ~84 tokens) carefully depending on target eval style.
  - Keep `UNKNOWN` rate balanced so the student neither hallucinates nor over-abstains.

### Sample Rows (`repliqa_0`)

- **Answerable** (`kiqpsbuw-q1`, *Small and Medium Enterprises*): *"What motivated Zhao Wei to found WeTech?"* → *"Zhao was motivated by his belief in doing well by doing good."*
- **Unanswerable** (`ufkzbdbg-q3`, *Local Education Systems*): *"What alternate pathways exist for adult learners beyond community colleges?"* → *"The answer is not found in the document."*

---

## Dataset C — Genesis Knowledge Corpus

- **Status:** **PENDING official organizer release.**
- Do not substitute outside data. Will explore and record stats as soon as organizers release Dataset C.
