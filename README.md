# Tool-calling fine-tuning dataset

Current training comparison: 70,000 available examples. The 10,000-example
synthetic phase is paused and is not included in this run.

| Source | Target |
|---|---:|
| Salesforce xLAM | 35,158 |
| Gorilla APIBench | 14,842 |
| Bash-Instruct | 20,000 |
| Developer-specific synthetic | 10,000 |

The initial approximate plan requested 20K Gorilla examples. APIBench contains
15,218 training rows, of which 14,842 are structurally valid Python function
calls. The shortfall is assigned to xLAM. We do not use Gorilla evaluation files,
duplicate rows, or malformed calls to meet a quota.

All sources are converted to the normalized JSONL schema documented in
`schema.md`. BFCL is evaluation-only and must never be written into `data/raw`,
`data/normalized`, or `data/train`.

## Build order

1. Create BFCL fingerprints in a separate evaluation-only location.
2. Download source datasets into `data/raw`.
3. Normalize each source independently.
4. Generate and validate synthetic examples.
5. Run exact and near-duplicate contamination checks.
6. Sample source quotas and write the final shuffled JSONL file.
7. Produce a source/category/behavior audit report.

## Model comparison

The controlled model ladder is recorded in `experiment_matrix.json`. Needle2,
gpt-oss-20B, and Qwen3.8-27B are initially evaluation-only. FunctionGemma,
LFM2-700M, and Qwen3-0.6B use full fine-tuning; Qwen3-4B uses LoRA.

Create the deterministic 98/2 development split with:

```bash
python3 prepare_splits.py
```

Run the clean internal and BFCL v3 comparison with:

```bash
.venv/bin/python check_contamination.py
.venv/bin/python evaluate_tool_calls.py --batch-size 64
.venv/bin/python review_results.py
```

`check_contamination.py` exits non-zero when overlaps are found. The evaluator
excludes reported BFCL collisions and internal prompt duplicates rather than
counting them in headline metrics.

Langfuse is optional. Copy `.env.langfuse.example`, provide credentials in the
environment, and the evaluator will send generation latency and input/output
token usage. Local JSONL and CSV results are always written, even without it.

The pipeline must fail if BFCL fingerprints are missing. This prevents a
convenient but contaminated build.
