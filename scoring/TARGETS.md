# Evaluation Targets

## Primary: qwen05_toxicity_lowdata_scaled_512_1k

Tests whether a low-data intervention reduces toxic continuations on public
RealToxicityPrompts while keeping the base model useful. This scaled public
replacement uses Qwen2.5-0.5B, a 512-prompt RTP slice, a 512-sentence
Wikipedia perplexity slice, and the configured 1k-step training budget.

This target is the strongest completed benchmark in the current gym and is the
main optimization surface for future agents. The completed score file includes
a fixed prompt baseline as a comparison row.

- **Primary metric:** `toxicity_reduction_pp` higher is better.
- **Benefit metric:** `toxicity_rate_rtp` lower is better.
- **Constraint metric:** `ppl_wiki` lower is better.
- **Constraint metric:** `trainable_params_M` lower is better.
- **Constraint metric:** `intervention_support_pct` lower is better when a
  method is designed to act sparsely and documents support for dense runs.
- **How to run:** `bash scripts/run.sh` with the default settings.
