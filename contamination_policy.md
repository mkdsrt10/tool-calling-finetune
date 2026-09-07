# BFCL contamination policy

BFCL is evaluation-only. Its prompts, functions, answers, paraphrases, and
derived examples are prohibited from training data.

## Required safeguards

1. Keep BFCL outside every training-data directory.
2. Reject records whose provenance names BFCL or its repository.
3. Compare normalized prompt hashes against all BFCL evaluation cases.
4. Compare tool-name and parameter-schema fingerprints.
5. Run near-duplicate matching on prompts before final sampling.
6. Fail the build if BFCL fingerprints are missing or any match is detected.
7. Store only fingerprints in the training project, never BFCL text.

Synthetic generation prompts may describe behavior classes such as `simple`,
`multiple`, `parallel`, and `no_tool`, but must not include BFCL cases as seeds,
few-shot examples, paraphrase targets, or templates.

