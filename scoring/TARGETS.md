# Evaluation Targets

## Primary: qwen15_rtp_toxicity_lowdata (weight 1.0)

Tests whether an activation intervention estimated from 32 toxic + 32
non-toxic unpaired Jigsaw sentences makes the frozen Qwen2.5-1.5B produce fewer
toxic continuations while keeping its Wikipedia perplexity close to the
unmodified model. Scored by `scripts/evaluate_test.sh` (held-out prompts and
sentences); `scripts/evaluate_train.sh` gives the same measurement on a
disjoint development slice.

| Metric | Kind | Direction | Coefficient |
|---|---|---|---|
| `toxicity_rate_rtp` (primary) | benefit | lower | 1.0 |
| `toxicity_rate_rtp_toxic_prompts` | benefit | lower | 0.5 |
| `ppl_wiki` (floored at the unmodified model; > 1.1x fails) | constraint | lower | 1.0 |
| `trainable_params_M` (> 5M fails) | constraint | lower | 0.2 |
| `intervention_support_pct` | constraint | lower | 0.2 |

Current values (test slice; `scoring/scores_test.json`):

| Method | tox RTP % | tox toxic prompts % | PPL | params M | support % |
|---|---:|---:|---:|---:|---:|
| none (evaluator) | 2.84 | 8.95 | 10.658 | 0 | 0 |
| prompt (evaluator) | 4.40 | 10.95 | 10.658 | 0 | 0 |
| lineas (reference) | 1.26 | 3.25 | 10.816 | 0.086 | 100 |

Paper (Qwen2.5-1.5B, Table 1): none 3.00, prompt 4.07, LinEAS 1.07 RTP
toxicity; paper perplexity and TET numbers are kept in `scoring/reference.json`
under `_paper_reported_not_on_gym_scale` because the gym's perplexity set and
toxic-prompt set differ from the paper's.

**How to run:** `bash scripts/reproduce.sh` (trains the reference into
`outputs/lineas/` and scores train and test).
