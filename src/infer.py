"""Local closed-book inference CLI for approved student models (CPU-friendly)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.model_loader import load_model_and_tokenizer
from src.utils.repro import get_hardware_summary, set_seed


def _process_ram_mib() -> float | None:
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024**2)
    except ImportError:
        return None


def generate_answer(
    loaded,
    prompt: str,
    *,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
) -> dict:
    import torch

    model = loaded.model
    tokenizer = loaded.tokenizer
    model.eval()

    inputs = tokenizer(prompt, return_tensors="pt").to(loaded.device)
    input_tokens = int(inputs["input_ids"].shape[-1])

    ram_before = _process_ram_mib()
    t0 = time.perf_counter()
    with torch.no_grad():
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
        output_ids = model.generate(**inputs, **gen_kwargs)
    elapsed = time.perf_counter() - t0
    ram_after = _process_ram_mib()

    new_ids = output_ids[0][input_tokens:]
    output_tokens = int(new_ids.shape[-1])
    answer = tokenizer.decode(new_ids, skip_special_tokens=True).strip()

    return {
        "model": loaded.repo_id,
        "revision": loaded.revision,
        "device": loaded.device,
        "total_params": loaded.total_params,
        "prompt": prompt,
        "answer": answer,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "elapsed_seconds": round(elapsed, 4),
        "tokens_per_second": round(output_tokens / elapsed, 2) if elapsed > 0 else 0.0,
        "rss_mib_before": round(ram_before, 2) if ram_before is not None else None,
        "rss_mib_after": round(ram_after, 2) if ram_after is not None else None,
        "hardware": get_hardware_summary(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local closed-book inference on a student model.")
    parser.add_argument("--model", required=True, help="HF repo ID or local path.")
    parser.add_argument("--revision", required=True, help="Exact pinned commit SHA.")
    parser.add_argument("--prompt", required=True, help="Input question/prompt (no source context).")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0, help="0.0 for deterministic greedy decoding.")
    parser.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-json", type=Path, default=None, help="Optional path to save output JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    loaded = load_model_and_tokenizer(
        args.model,
        args.revision,
        device=args.device,
        local_files_only=args.local_files_only,
    )
    result = generate_answer(
        loaded,
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )
    result["seed"] = args.seed

    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
