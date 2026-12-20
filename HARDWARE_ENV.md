# Hardware & Environment Record

Recorded on: `2026-12-20`

## Initial Setup Machine

| Component | Value |
| :--- | :--- |
| OS | Windows (PowerShell 5.1) |
| CPU | 11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz |
| System RAM | 7.74 GB |
| GPU | NVIDIA GeForce MX350 (2048 MiB VRAM) |
| System Python | Python 3.15.0 (default), Python 3.14.7 also installed |
| Package Manager | `uv` (`C:\Users\class\.local\bin\uv.exe`) |

## Compatibility & Compute Notes

- **Python version:** Pre-built PyTorch / Hugging Face wheels on Windows lag behind brand-new Python releases (3.14 / 3.15). Create the project `.venv` with **Python 3.12** via `uv venv --python 3.12 .venv`.
- **Local hardware role:** Great for dataset exploration, tokenizer analysis, evaluation scripting, and CPU inference testing of quantized `<= 500M` models (`<= 1.75 GiB` RAM constraint). For heavier GPU training, confirm **official shared compute** availability with the organizers (do not use unapproved extra training hardware).

## Exact Pinned Library Snapshot (System Python 3.15.0)

Captured via `python -m src.utils.repro` on `2026-12-20`:

| Package | Version |
| :--- | :--- |
| `torch` | `2.15.0` (CPU build; `gpu=none` reported) |
| `transformers` | `5.22.1` |
| `datasets` | `5.2.0` |
| `accelerate` | `1.16.0` |
| `peft` | `0.22.0` |
| `safetensors` | `0.8.0` |
| `sentencepiece` | `0.2.3` |
| `protobuf` | `7.37.1` |
| `huggingface_hub` | `2.4.0` |
| `pyyaml` | `6.0.3` |
| `psutil` | `7.2.2` |
| `numpy` | `2.5.4` |
