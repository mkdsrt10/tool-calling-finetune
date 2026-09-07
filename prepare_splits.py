#!/usr/bin/env python3
"""Create deterministic, source/behavior-stratified splits from normalized data."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

SOURCES = (
    "data/normalized/xlam.jsonl",
    "data/normalized/gorilla_apibench.jsonl",
    "data/normalized/bash_instruct.jsonl",
)


def bucket(row: dict, seed: int) -> int:
    key = f"{seed}:{row['source']}:{row['behavior']}:{row['id']}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 100


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-percent", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits"))
    args = parser.parse_args()
    if not 1 <= args.validation_percent <= 20:
        raise SystemExit("--validation-percent must be between 1 and 20")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: args.output_dir / f"{name}.jsonl" for name in ("train", "validation")}
    counts = Counter()
    with paths["train"].open("w") as train, paths["validation"].open("w") as validation:
        for source_path in SOURCES:
            with Path(source_path).open() as source:
                for line in source:
                    row = json.loads(line)
                    split = "validation" if bucket(row, args.seed) < args.validation_percent else "train"
                    (validation if split == "validation" else train).write(json.dumps(row) + "\n")
                    counts[(split, row["source"], row["behavior"])] += 1

    report = {
        "seed": args.seed,
        "validation_percent": args.validation_percent,
        "counts": [
            {"split": split, "source": source, "behavior": behavior, "rows": rows}
            for (split, source, behavior), rows in sorted(counts.items())
        ],
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
