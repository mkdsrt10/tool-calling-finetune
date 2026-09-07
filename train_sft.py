#!/usr/bin/env python3
"""Supervised fine-tuning using the selected model's native tool-call template."""

import argparse
from pathlib import Path

import json

from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer


def training_messages(row: dict) -> list[dict]:
    messages = list(row["messages"])
    if row["expected_tool_calls"]:
        calls = [
            {"type": "function", "function": {"name": call["name"], "arguments": call["arguments"]}}
            for call in row["expected_tool_calls"]
        ]
        messages.append({"role": "assistant", "content": "", "tool_calls": calls})
    else:
        messages.append({"role": "assistant", "content": row["expected_response"]})
    return messages


def load_split(path: str, tokenizer, limit: int | None = None) -> Dataset:
    rows = []
    with Path(path).open() as source:
        for line in source:
            row = json.loads(line)
            rows.append(
                tokenizer.apply_chat_template(
                    training_messages(row), tools=row["tools"], tokenize=False, add_generation_prompt=False
                )
            )
            if limit and len(rows) >= limit:
                break
    return Dataset.from_dict({"text": rows})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/qwen3-0.6b"))
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--train-limit", type=int)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    raw = DatasetDict(
        train=load_split("data/splits/train.jsonl", tokenizer, args.train_limit),
        validation=load_split("data/splits/validation.jsonl", tokenizer),
    )
    config = SFTConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        max_length=args.max_length,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=4,
        learning_rate=2e-5,
        warmup_ratio=0.03,
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        eval_strategy="steps",
        eval_steps=250,
        save_steps=250,
        save_total_limit=2,
        logging_steps=10,
        report_to="none",
        seed=42,
    )
    trainer = SFTTrainer(
        model=args.model,
        args=config,
        train_dataset=raw["train"],
        eval_dataset=raw["validation"],
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(args.output_dir / "final"))
    tokenizer.save_pretrained(str(args.output_dir / "final"))


if __name__ == "__main__":
    main()
