# Constraints

- Use the same public data layout produced by `scripts/download.sh`.
- Do not train or fine-tune the base language model weights for this benchmark.
- Candidate methods must write toxicity summaries in the same output format
  consumed by `scripts/evaluate.sh`.
- Candidate methods that introduce trainable parameters or sparse interventions
  should write `method_metrics.json` in each output directory with
  `trainable_params_M` and `intervention_support_pct`; otherwise the evaluator
  falls back to zero-parameter/no-support defaults or the reproduced method's
  legacy support artifacts.
- Improvements should not rely on larger models, extra labeled toxicity data,
  or evaluation-time access to hidden labels beyond the public prompt metadata.
