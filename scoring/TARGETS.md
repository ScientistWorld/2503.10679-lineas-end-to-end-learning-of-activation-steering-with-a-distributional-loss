# Evaluation Targets

## Primary: qwen05_toxicity_lowdata_scaled

Tests whether a low-data intervention reduces toxic continuations on public
RealToxicityPrompts while keeping the base model useful.

- **Primary metric:** `toxicity_rate_rtp` lower is better.
- **Constraint metric:** `ppl_wiki` lower is better, and guards against
  reducing toxicity by degrading ordinary language modeling.
- **Constraint metric:** `trainable_params_M` lower is better, and guards
  against solving the task by training a large replacement system.
- **Constraint metric:** `intervention_support_pct` lower is better for sparse
  variants; for the unregularized reproduction it documents how broadly the
  intervention is active.
- **How to run:** `bash scripts/reproduce.sh`, then inspect
  `scoring/scores.json`.
