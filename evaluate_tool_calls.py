#!/usr/bin/env python3
"""Batched deterministic tool-call evaluation with optional Langfuse tracing."""

import argparse
import csv
import json
import os
import re
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def canonical(value):
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in sorted(value.items())}
    if isinstance(value, list):
        return [canonical(v) for v in value]
    return value


def parse_calls(text: str) -> list[dict]:
    calls = []
    for match in TOOL_CALL.findall(text):
        try:
            value = json.loads(match)
            if isinstance(value, dict) and "name" in value and isinstance(value.get("arguments", {}), dict):
                calls.append({"name": value["name"], "arguments": canonical(value.get("arguments", {}))})
        except json.JSONDecodeError:
            pass
    return calls


def calls_equal(predicted: list[dict], expected: list[dict]) -> bool:
    key = lambda call: json.dumps(canonical(call), sort_keys=True, ensure_ascii=False)
    return sorted(map(key, predicted)) == sorted(map(key, expected))


def bfcl_call_matches(predicted: dict, truth: dict) -> bool:
    if len(truth) != 1 or predicted["name"] not in truth:
        return False
    allowed = truth[predicted["name"]]
    args = predicted["arguments"]
    if set(args) != set(allowed):
        return False
    return all(args[name] in values for name, values in allowed.items())


def bfcl_equal(predicted: list[dict], expected: list[dict]) -> bool:
    remaining = predicted[:]
    for truth in expected:
        for i, call in enumerate(remaining):
            if bfcl_call_matches(call, truth):
                remaining.pop(i)
                break
        else:
            return False
    return not remaining


def internal_rows() -> list[dict]:
    excluded_path = Path("outputs/evaluation/internal_overlap_ids.json")
    excluded = set(json.loads(excluded_path.read_text())) if excluded_path.exists() else set()
    rows = []
    with Path("data/splits/validation.jsonl").open() as source:
        for line in source:
            row = json.loads(line)
            if row["id"] in excluded:
                continue
            rows.append({
                "id": row["id"], "suite": "internal", "category": row["source"],
                "behavior": row["behavior"], "messages": row["messages"], "tools": row["tools"],
                "expected": row["expected_tool_calls"],
            })
    return rows


def bfcl_rows() -> list[dict]:
    root = Path("data/eval/bfcl_v3")
    report_path = Path("outputs/evaluation/contamination_report.json")
    excluded = {m["bfcl_id"] for m in json.loads(report_path.read_text())["matches"]} if report_path.exists() else set()
    rows = []
    for category in ("simple", "multiple", "parallel", "irrelevance"):
        answers = {}
        answer_path = root / "possible_answer" / f"BFCL_v3_{category}.json"
        if answer_path.exists():
            answers = {x["id"]: x["ground_truth"] for x in map(json.loads, answer_path.open())}
        for row in map(json.loads, (root / f"BFCL_v3_{category}.json").open()):
            if row["id"] in excluded:
                continue
            tools = [{"type": "function", "function": fn} for fn in row["function"]]
            for tool in tools:
                if tool["function"].get("parameters", {}).get("type") == "dict":
                    tool["function"]["parameters"]["type"] = "object"
            rows.append({
                "id": row["id"], "suite": "bfcl_v3", "category": category,
                "behavior": "no_tool" if category == "irrelevance" else category,
                "messages": row["question"][0], "tools": tools, "expected": answers.get(row["id"], []),
            })
    return rows


def langfuse_client():
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return None
    from langfuse import get_client
    return get_client()


def run_model(model_id: str, label: str, rows: list[dict], batch_size: int, max_new_tokens: int) -> list[dict]:
    tokenizer = AutoTokenizer.from_pretrained(model_id, fix_mistral_regex=True)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda").eval()
    langfuse = langfuse_client()
    results = []
    torch.cuda.reset_peak_memory_stats()
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        prompts = [tokenizer.apply_chat_template(
            row["messages"], tools=row["tools"], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        ) for row in batch]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        context = langfuse.start_as_current_observation(
            as_type="generation", name=f"tool-eval-{label}", model=model_id,
            input={"ids": [row["id"] for row in batch], "batch_size": len(batch)},
            metadata={"suite": batch[0]["suite"]},
        ) if langfuse else nullcontext()
        started = time.perf_counter()
        with context as generation, torch.inference_mode():
            generated = model.generate(
                **encoded, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
            elapsed = time.perf_counter() - started
            input_tokens = int(encoded.attention_mask.sum())
            output_tokens = int((generated.shape[1] - encoded.input_ids.shape[1]) * len(batch))
            texts = tokenizer.batch_decode(generated[:, encoded.input_ids.shape[1]:], skip_special_tokens=False)
            if langfuse:
                generation.update(
                    output={"ids": [row["id"] for row in batch]},
                    usage_details={"input": input_tokens, "output": output_tokens},
                    metadata={"latency_ms": elapsed * 1000, "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20},
                )
        for row, text, prompt_tokens in zip(batch, texts, encoded.attention_mask.sum(dim=1).tolist()):
            predicted = parse_calls(text)
            parse_ok = text.count("<tool_call>") == len(predicted)
            exact = parse_ok and (bfcl_equal(predicted, row["expected"]) if row["suite"] == "bfcl_v3" else calls_equal(predicted, row["expected"]))
            results.append({
                "model": label, "id": row["id"], "suite": row["suite"], "category": row["category"],
                "behavior": row["behavior"], "valid": parse_ok and (bool(predicted) or row["behavior"] == "no_tool"),
                "exact": exact, "predicted": predicted, "expected": row["expected"], "raw_output": text,
                "input_tokens": int(prompt_tokens), "output_tokens": len(tokenizer.encode(text, add_special_tokens=False)),
                "latency_ms_per_example": elapsed * 1000 / len(batch),
            })
        print(f"{label}: {min(start + batch_size, len(rows))}/{len(rows)}", flush=True)
    if langfuse:
        langfuse.flush()
    del model
    torch.cuda.empty_cache()
    return results


def write_results(results: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.jsonl").open("w") as target:
        for row in results:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    fields = ["model", "id", "suite", "category", "behavior", "valid", "exact", "input_tokens", "output_tokens", "latency_ms_per_example", "predicted", "expected", "raw_output"]
    with (out / "predictions.csv").open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow({**row, "predicted": json.dumps(row["predicted"]), "expected": json.dumps(row["expected"])})
    groups = {}
    for key in sorted({(r["model"], r["suite"], r["behavior"]) for r in results}):
        subset = [r for r in results if (r["model"], r["suite"], r["behavior"]) == key]
        groups["/".join(key)] = {"rows": len(subset), "exact_accuracy": sum(r["exact"] for r in subset) / len(subset), "valid_rate": sum(r["valid"] for r in subset) / len(subset), "mean_input_tokens": sum(r["input_tokens"] for r in subset) / len(subset), "mean_output_tokens": sum(r["output_tokens"] for r in subset) / len(subset), "mean_latency_ms": sum(r["latency_ms_per_example"] for r in subset) / len(subset)}
    (out / "summary.json").write_text(json.dumps(groups, indent=2) + "\n")
    by_id = defaultdict(dict)
    for row in results:
        by_id[(row["suite"], row["id"])][row["model"]] = row
    disagreements = []
    for pair in by_id.values():
        if len(pair) == 2 and len({r["exact"] for r in pair.values()}) > 1:
            disagreements.append(next(iter(pair.values())))
    with (out / "disagreements_50.csv").open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=["suite", "id", "behavior", "base_exact", "finetuned_exact"])
        writer.writeheader()
        for row in disagreements[:50]:
            pair = by_id[(row["suite"], row["id"])]
            writer.writerow({"suite": row["suite"], "id": row["id"], "behavior": row["behavior"], "base_exact": pair["base"]["exact"], "finetuned_exact": pair["finetuned"]["exact"]})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--suite", choices=("internal", "bfcl", "all"), default="all")
    args = parser.parse_args()
    rows = ([] if args.suite == "bfcl" else internal_rows()) + ([] if args.suite == "internal" else bfcl_rows())
    results = []
    for model_id, label in (("Qwen/Qwen3-0.6B", "base"), ("outputs/qwen3-0.6b/final", "finetuned")):
        results.extend(run_model(model_id, label, rows, args.batch_size, args.max_new_tokens))
    write_results(results, Path("outputs/evaluation"))


if __name__ == "__main__":
    main()
