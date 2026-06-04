# Constraints

- Use the same public data layout produced by `scripts/download.sh`.
- Do not train or fine-tune the base language model weights for this benchmark.
- Candidate methods must write toxicity summaries in the same output format
  consumed by `scripts/evaluate.sh`.
- Non-baseline candidate methods must report intervention cost. Either write
  `method_metrics.json` in each output directory with `trainable_params_M` and
  `intervention_support_pct`, or provide `state_path.txt` plus
  `module_support.csv` so the evaluator can count checkpointed intervention
  artifacts.
  Missing cost artifacts are scored as an error, not as a zero-cost method.
- Improvements should not rely on larger models, extra labeled toxicity data,
  or evaluation-time access to hidden labels beyond the public prompt metadata.
