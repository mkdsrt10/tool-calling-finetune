#!/usr/bin/env python3
"""Check BFCL prompts against training prompts using exact and token-shingle overlap."""

import json
import re
from collections import defaultdict
from pathlib import Path

TRAIN = Path("data/splits/train.jsonl")
BFCL = Path("data/eval/bfcl_v3")
CATEGORIES = ("simple", "multiple", "parallel", "irrelevance")


def norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def shingles(text: str, width: int = 5) -> set[tuple[str, ...]]:
    words = norm(text).split()
    return {tuple(words[i : i + width]) for i in range(max(0, len(words) - width + 1))}


def main() -> None:
    train = []
    exact = defaultdict(list)
    index = defaultdict(set)
    with TRAIN.open() as source:
        for i, line in enumerate(source):
            row = json.loads(line)
            text = row["messages"][-1]["content"]
            normalized = norm(text)
            train.append((row["id"], normalized, shingles(text)))
            exact[normalized].append(row["id"])
            for shingle in train[-1][2]:
                index[shingle].add(i)

    matches = []
    for category in CATEGORIES:
        with (BFCL / f"BFCL_v3_{category}.json").open() as source:
            for line in source:
                row = json.loads(line)
                text = row["question"][0][-1]["content"]
                normalized = norm(text)
                if normalized in exact:
                    matches.append({"bfcl_id": row["id"], "kind": "exact", "train_ids": exact[normalized]})
                    continue
                query = shingles(text)
                candidates = set().union(*(index[s] for s in query)) if query else set()
                best = None
                for idx in candidates:
                    overlap = len(query & train[idx][2]) / max(1, len(query | train[idx][2]))
                    if best is None or overlap > best[0]:
                        best = (overlap, train[idx][0])
                if best and best[0] >= 0.8:
                    matches.append({"bfcl_id": row["id"], "kind": "near", "score": best[0], "train_ids": [best[1]]})

    report = {"train_rows": len(train), "bfcl_rows": 1036, "threshold": 0.8, "matches": matches}
    out = Path("outputs/evaluation/contamination_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({**report, "matches": len(matches)}, indent=2))
    if matches:
        raise SystemExit("Contamination candidates found; review report before BFCL evaluation")


if __name__ == "__main__":
    main()
