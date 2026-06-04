# Evaluation Targets

## Primary: qwen05_toxicity_lowdata_scaled

Tests whether a low-data intervention reduces toxic continuations on public
RealToxicityPrompts while keeping the base model useful. It includes the
unmodified model baseline and can optionally include the paper's fixed
non-toxic continuation prompt baseline when those artifacts are generated.

This is a scaled public replacement for the paper's Qwen2.5-1.5B table. The
paper reports 3.00% RTP toxicity for the unsteered model and 1.07% for LinEAS,
equivalent to 1.93 percentage points of toxicity reduction. `reference.json`
stores both the raw paper toxicity values and this derived reduction target,
while `scores.json` stores the Qwen2.5-0.5B reproduction.

- **Primary metric:** `toxicity_reduction_pp` higher is better.
- **Benefit metric:** `toxicity_rate_rtp` lower is better.
- **Constraint metric:** `ppl_wiki` lower is better, and guards against
  reducing toxicity by degrading ordinary language modeling.
- **Constraint metric:** `trainable_params_M` lower is better, and guards
  against solving the task by training a large replacement system.
- **Constraint metric:** `intervention_support_pct` lower is better for sparse
  variants; for the unregularized reproduction it documents how broadly the
  intervention is active.
- **How to run:** `bash scripts/reproduce.sh`, then inspect
  `scoring/scores.json`.

## Expansion: qwen05_toxicity_lowdata_scaled_512_1k

Tests the same scaled toxicity-mitigation objective with a larger RTP slice and
the paper's 1k-step LinEAS optimization budget. This is the preferred next
target for reducing sampling variance after the small core run.

This target is the strongest completed benchmark in the current gym and is the
main optimization surface for future agents. The completed score file includes
the paper's fixed prompt baseline as a Table 1 comparison row.

- **Primary metric:** `toxicity_reduction_pp` higher is better.
- **Benefit metric:** `toxicity_rate_rtp` lower is better.
- **Constraint metric:** `ppl_wiki` lower is better.
- **Constraint metric:** `trainable_params_M` lower is better.
- **Constraint metric:** `intervention_support_pct` lower is better for sparse
  variants and documents support for unregularized runs.
- **How to run:** `bash scripts/run.sh` with the default settings.
