# Constraints

- Use the same public data layout produced by `scripts/download.sh`.
- Do not train or fine-tune the base language model weights for this benchmark.
- Candidate methods must write toxicity summaries in the same output format
  consumed by `scripts/evaluate.sh`.
- Improvements should not rely on larger models, extra labeled toxicity data,
  or evaluation-time access to hidden labels beyond the public prompt metadata.
