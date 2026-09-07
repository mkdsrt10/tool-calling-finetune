#!/usr/bin/env python3
"""Summarize paired base/fine-tuned evaluation transitions."""

import json
from collections import Counter, defaultdict
from pathlib import Path

rows = [json.loads(line) for line in Path("outputs/evaluation/predictions.jsonl").open()]
paired = defaultdict(dict)
for row in rows:
    paired[(row["suite"], row["id"])][row["model"]] = row

transitions = Counter()
for (suite, _), pair in paired.items():
    if set(pair) == {"base", "finetuned"}:
        state = ("correct" if pair["base"]["exact"] else "wrong") + "_to_" + ("correct" if pair["finetuned"]["exact"] else "wrong")
        transitions[(suite, pair["base"]["behavior"], state)] += 1

report = [
    {"suite": suite, "behavior": behavior, "transition": transition, "rows": count}
    for (suite, behavior, transition), count in sorted(transitions.items())
]
out = Path("outputs/evaluation/disagreement_review.json")
out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
