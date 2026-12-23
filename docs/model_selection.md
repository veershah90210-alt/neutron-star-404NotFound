# Student Model Selection & Comparison (Week 1 — Task 03)

All candidate checkpoints below are public base models under the **500,000,000** learned-parameter ceiling. Exact revisions were fetched directly from Hugging Face Hub on `2026-12-20` and pinned in [models.yaml](../configs/models.yaml).

> **Required before training:** Declare the exact model revision(s) to the organizers/mentor and obtain approval. Remember **model independence**: each student (`A`, `B`, `C`) trains only on its own dataset.

## Side-by-Side Comparison

| Field | `HuggingFaceTB/SmolLM2-135M` | `HuggingFaceTB/SmolLM2-360M` | `Qwen/Qwen2.5-0.5B` |
| :--- | :--- | :--- | :--- |
| **Pinned Revision SHA** | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` | `060db6499f32faf8b98477b0a26969ef7d8b9987` |
| **Architecture / Type** | `LlamaForCausalLM` (`llama`) | `LlamaForCausalLM` (`llama`) | `Qwen2ForCausalLM` (`qwen2`) |
| **Exact Parameters** | `134,515,008` | `361,821,120` | `494,032,768` |
| **Headroom under 500M** | `365.5M` | `138.2M` | `5.97M` *(tight — merge adapters!)* |
| **Layers / Hidden / Heads / KV** | `30 / 576 / 9 / 3` | `32 / 960 / 15 / 5` | `24 / 896 / 14 / 2` |
| **Tied Word Embeddings** | Yes | Yes | Yes |
| **Tokenizer / Vocab Size** | `GPT2Tokenizer` (`49,152`) | `GPT2Tokenizer` (`49,152`) | `Qwen2Tokenizer` (`151,936`) |
| **Context Length (`max_pos`)** | `8,192` | `8,192` | `32,768` |
| **Raw Safetensors (BF16/FP16)** | `269.1 MB` *(passes 600 MB)* | `723.7 MB` *(needs quant)* | `988.1 MB` *(needs quant)* |
| **Est. Q8_0 GGUF Size** | `~143 MB` *(fits)* | `~386 MB` *(fits)* | `~531 MB` *(fits tight)* |
| **Est. Q4_K_M GGUF Size** | `~90 MB` *(fits)* | `~230 MB` *(fits)* | `~310 MB` *(fits)* |
| **Local CPU RAM (est. Q4 runtime)** | Very low (well under 1.75 GiB) | Low (well under 1.75 GiB) | Moderate (well under 1.75 GiB) |
| **Export Support (GGUF / ONNX)** | Native `llama.cpp` + ONNX | Native `llama.cpp` + ONNX | Native `llama.cpp` + ONNX |
| **Approval Status** | `pending_approval` | `pending_approval` | `pending_approval` |

*Note: GGUF quantized sizes are estimates; exact file bytes and peak CPU inference RAM will be measured directly after export.*

## Key Tradeoffs

1. **Why `SmolLM2-135M` is best for Week 1 baseline & pilot:**
   - Smallest memory footprint and fastest CPU inference on the team laptop (`i5-1135G7`, `7.74 GB` RAM).
   - Unquantized weights are already under `600 MB`.
   - Zero risk of hitting the `500M` cap even with unmerged LoRA adapters.
2. **Why `SmolLM2-360M` is a strong mid-size upgrade:**
   - Nearly 3× the parameters of `135M` with the exact same `LlamaForCausalLM` architecture and tokenizer (easy fair comparison!).
   - Comfortably fits under `600 MB` in both `Q8_0` and `Q4_K_M`.
3. **Why `Qwen2.5-0.5B` needs extra care:**
   - Highest capacity (`494M`) and longest context (`32k`), **but** only `~5.97M` parameters below `500M`. Always **merge** LoRA adapters before counting/exporting deployed weights, and quantize to `Q4_K_M` (or verify exact `Q8_0` bytes) to stay under `600 MB`.
   - Its `151,936`-token vocabulary allocates ~`136M` parameters to the tied embedding table, leaving ~`358M` non-embedding transformer parameters (compare to `SmolLM2-360M` with ~`315M` non-embedding parameters).

## Decision (Updated for Week 2)

- **Week 1 Pilot & Untouched Baselines:** `HuggingFaceTB/SmolLM2-135M` (`93efa2f097d58c2a74874c7e644dbc9b0cee75a2`)
- **Primary Week 2 Student (all 3 independent models A, B, C):** **`Qwen/Qwen2.5-0.5B`** (`060db6499f32faf8b98477b0a26969ef7d8b9987`)
  - *Constraint note:* Because it is `494,032,768` params (`5.97M` under `500M`), always use **full fine-tuning** or **merge LoRA adapters** before final deployment/export, and **quantize** (`Q4_K_M ~310 MB` or verify exact `Q8_0` bytes `< 600 MB`).
- **Backup Candidate:** `HuggingFaceTB/SmolLM2-360M` (`f8027fd0eaeea54caa13c31d31b9fdc459c38b49`)
