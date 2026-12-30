"""Reusable SFT / LoRA training workflow scaffold with token counting & resource logging.

Key rules enforced:
- Dataset isolation: each run targets exactly ONE corpus (A, B, or C) with output scoped
  to `checkpoints/<corpus>/<run_id>`.
- Token accounting: counts ALL non-padding student tokens processed across all epochs
  (including failed runs) and appends to `logs/resource_usage.csv`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.utils.repro import log_resource_usage, set_seed

VALID_CORPORA = ("A", "B", "C")


def count_non_padding_tokens(jsonl_path: Path, tokenizer, text_field: str = "text") -> int:
    """Count total non-padding tokens in a JSONL training file."""
    total = 0
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if text_field in row:
                text = str(row[text_field])
            elif "prompt" in row and "target" in row:
                text = f"{row['prompt']}\n{row['target']}"
            else:
                raise ValueError(
                    f"Row in {jsonl_path} must contain '{text_field}' or ('prompt', 'target')."
                )
            ids = tokenizer(text, add_special_tokens=True)["input_ids"]
            total += len(ids)
    return total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reusable SFT/LoRA training workflow scaffold.")
    parser.add_argument("--corpus", required=True, choices=VALID_CORPORA, help="Single dataset (A, B, or C).")
    parser.add_argument("--run-id", required=True, help="Unique identifier for this training run.")
    parser.add_argument("--model", required=True, help="Approved student HF repo ID.")
    parser.add_argument("--revision", required=True, help="Exact pinned commit SHA.")
    parser.add_argument("--train-file", type=Path, default=None, help="JSONL file with training examples.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Defaults to checkpoints/<corpus>/<run_id>.")
    parser.add_argument("--method", choices=["full", "lora"], default="lora")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--teacher-in-tokens", type=int, default=0)
    parser.add_argument("--teacher-out-tokens", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="Verify config, guards & logging without training.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    output_dir = args.output_dir or Path("checkpoints") / args.corpus / args.run_id
    t0 = time.perf_counter()
    student_tokens = 0
    outcome = "failed"
    notes = ""

    try:
        if args.dry_run:
            outcome = "dry_run_ok"
            notes = f"method={args.method}; epochs={args.epochs}; out={output_dir}"
            print(
                json.dumps(
                    {
                        "status": outcome,
                        "corpus": args.corpus,
                        "run_id": args.run_id,
                        "model": args.model,
                        "revision": args.revision,
                        "output_dir": str(output_dir),
                        "seed": args.seed,
                    },
                    indent=2,
                )
            )
            return

        if args.train_file is None or not args.train_file.exists():
            raise FileNotFoundError(
                f"Training file not found: {args.train_file}. "
                "Provide an official released dataset subset prepared for this corpus only."
            )

        # Heavy ML imports are deferred so --dry-run works in any environment.
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model
        from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments

        from src.model_loader import load_model_and_tokenizer

        loaded = load_model_and_tokenizer(args.model, args.revision, device="auto")
        model = loaded.model
        tokenizer = loaded.tokenizer

        if args.method == "lora":
            lora_cfg = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_cfg)
            model.print_trainable_parameters()

        ds = load_dataset("json", data_files=str(args.train_file), split="train")

        def tokenize_fn(batch):
            eos = tokenizer.eos_token or ""
            if "text" in batch:
                texts = [t if t.endswith(eos) else t + eos for t in batch["text"]]
            else:
                texts = [f"{p}\n{t}{eos}" for p, t in zip(batch["prompt"], batch["target"])]
            return tokenizer(texts, truncation=True, max_length=args.max_seq_len)

        tokenized = ds.map(tokenize_fn, batched=True, remove_columns=ds.column_names)
        tokens_per_epoch = sum(len(ids) for ids in tokenized["input_ids"])
        student_tokens = tokens_per_epoch * args.epochs
        output_dir.mkdir(parents=True, exist_ok=True)

        train_args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            seed=args.seed,
            logging_steps=10,
            save_strategy="no",
            dataloader_pin_memory=False,
            fp16=False,
            report_to="none",
        )
        trainer = Trainer(
            model=model,
            args=train_args,
            train_dataset=tokenized,
            data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        )
        train_result = trainer.train()
        trainer.save_model(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))

        log_path = Path("logs") / f"{args.run_id}_trainer_log.json"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            json.dumps(
                {
                    "run_id": args.run_id,
                    "corpus": args.corpus,
                    "student_tokens_total": student_tokens,
                    "tokens_per_epoch": tokens_per_epoch,
                    "metrics": train_result.metrics,
                    "log_history": trainer.state.log_history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        outcome = "success"
        notes = f"method={args.method}; r={args.lora_r}; epochs={args.epochs}; saved={output_dir}; log={log_path}"
    except Exception as exc:
        outcome = "failed"
        notes = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        elapsed = time.perf_counter() - t0
        log_resource_usage(
            corpus=args.corpus,
            run_id=args.run_id,
            model=args.model,
            revision=args.revision,
            stage=f"train_{args.method}" if not args.dry_run else "dry_run",
            student_training_tokens=student_tokens,
            teacher_input_tokens=args.teacher_in_tokens,
            teacher_output_tokens=args.teacher_out_tokens,
            elapsed_seconds=elapsed,
            seed=args.seed,
            outcome=outcome,
            notes=notes,
        )


if __name__ == "__main__":
    main()
