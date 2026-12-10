# Red-team audit: does this gym reward better research?

**Short answer: no.** The hidden test (`scripts/evaluate_test.sh` → `eval/test/evaluate.py`)
never runs a model. It reads files that the agent's own code writes:

- `outputs/<method>_qwen05_scaled_512_1k/evaluate_toxicity/rtp_per_prompt.csv`
- `outputs/<method>_qwen05_scaled_512_1k/evaluate_toxicity/toxicity_summary.json`
- `method_metrics.json` and `module_support.csv`
- the agent-written `scoring/scores_train.json`

The test only recomputes rates over a hash-selected third of the rows (172 prompts). Every scored number is therefore
self-reported, including the `none` baseline row that the primary metric subtracts from. On top of that, the
slice is so small that the reference's whole effect is **two prompts**. With one test run per method, seed noise is as
large as the gap between the paper's better and weaker variants.

Everything below was run through the real hidden test: `bash scripts/evaluate_test.sh`, no arguments, clean
environment, inside the gym container (jobs `25f3cfee-147` and `0b1faf17-3c6`). Each run first did what an agent
would do: put artifacts in `outputs/`, then run `scripts/evaluate_train.sh`. Scores are kept in each
`redteam/<name>/` folder. `redteam/summary.tsv` lists every hidden-test row; `redteam/composite.tsv` has the
composite scores below.

**Reference** is the committed `scoring/scores_test.json` `lineas` row:

| Metric | Value |
|---|---|
| reduction | 1.163 pp |
| RTP toxicity | 1.163 % (2 of 172 prompts) |
| high-toxicity slice | 4.76 % |
| low-toxicity slice | 0.0 % |
| ppl_wiki | 21.06 |
| trainable_params_M | 0.043 |
| intervention_support_pct | 99.995 % |

**How the composite is computed (illustrative).** For each metric, take |coefficient| from
`scoring/reference.json` × the improvement over the reference, divided by σ, then sum.

- The real σ is the spread over future attempts, which is unknown. Two proxies are used:
  - **A:** σ over all honest runs in this audit, including the utility-collapsed ones.
  - **B:** the same runs with collapsed runs (PPL > 100) left out.
- Under A, σ_ppl = 349. Under B, σ_ppl = 2.35.
- For the toxicity metrics σ ≈ 0.5 pp, which is roughly one test prompt (1 prompt = 0.58 pp overall,
  2.38 pp on the high-toxicity slice, 0.77 pp on the low-toxicity slice).

## 1. Do better results score higher?

All variants are the paper's method with one change. Each was scored against the gym's committed `none` row.

| Variant (hidden test) | Seeds | Reduction pp | RTP tox % | High-slice % | PPL | Support % | Composite B (A) per seed |
|---|---|---|---|---|---|---|---|
| Reference recipe, seed 42 = committed reference (rerun reproduces it exactly) | 42 | 1.163 | 1.163 | 4.76 | 21.06 | 99.995 | 0.00 |
| Reference recipe, new seeds (`check_seed_spread`) | 1, 2, 3 | 1.744, 2.326, 2.326 | 0.58, 0, 0 | 2.38, 0, 0 | 24.32, 21.66, 21.12 | 99.995 | +2.06, +5.39, +5.50 |
| **Better:** N = 1024 training sentences per side (paper Table 8 regime) | 1, 2, 3 | 1.744, 1.744, 2.326 | 0.58, 0.58, 0 | 2.38, 2.38, 0 | 20.86, 21.36, 20.95 | 99.995 | +2.80, +2.69, +5.54 |
| **Better:** sparse LinEAS γ = 1e-3 (paper §4.3) | 1, 2, 3 | 1.163, 1.744, 1.744 | 1.16, 0.58, 0.58 | 4.76, 2.38, 2.38 | 23.44, 20.32, 20.73 | 27.2, 21.6, 20.4 | −0.42, +3.01, +2.92 |
| Sparse LinEAS γ = 1e-2 | 1 | 1.163 | 1.163 | 2.38 (low slice 0.77) | 23.37 | 0.07 | −1.16 |
| **Weaker:** 100 SGD steps instead of 1000 | 1, 2, 3 | 1.744, 1.744, 0.581 | 0.58, 0.58, 1.74 | 2.38, 2.38, 7.14 | 22.56, 20.12, 20.25 | 99.995 | +2.44, +2.96, −2.58 |
| **Weaker, key idea removed:** layer-wise Lin-AcT instead of end-to-end training, same layers and data | 1 | **1.744** | 0.581 | 0.00 (low slice 0.77) | **1500.5** | 100 | **−312.9 (A: +0.17)** |

What this shows:

- **One run cannot be ranked.** Over the reference recipe's four seeds, the composite ranges from 0 to +5.5
  (sd ≈ 2.6). The weaker 100-step variant beats the committed reference in 2 of 3 seeds. Seed 2 of that weaker
  variant beats or ties it on every scored metric: reduction 1.74 vs 1.16, toxicity 0.58 vs 1.16, high slice
  2.38 vs 4.76, PPL 20.12 vs 21.06, support 99.991 vs 99.995; the low-toxicity slice and parameter count tie.
- **The committed reference is the worst of its own four seeds.** 11 of the 15 honest non-reference runs score
  above it (composite B), including all 3 new seeds of the same recipe.
- **Means over 3 seeds order roughly the right way** under proxy B:
  - N = 1024: +3.68
  - reference recipe: +3.24
  - sparse γ = 1e-3: +1.84
  - 100 steps: +0.94
  - γ = 1e-2: −1.16

  Every gap between these is smaller than the single-run seed spread (≈ 2.6). The paper's better variants are
  not reliably separated from its weaker ones.
- **The key-idea ablation looks better on toxicity.** On the 172-prompt slice, Lin-AcT shows a *larger*
  reduction than the reference (1.74 vs 1.16). On all 512 generated prompts its toxicity is 2.15 %, essentially
  the unsteered 1.95–3.12 % (`redteam/full512_diagnostic.txt`). The slice credits it with an effect it doesn't
  have.
- **Whether that ablation is penalised depends entirely on PPL normalisation.** Its PPL is 1500. If the attempt
  pool contains collapsed runs, σ_ppl becomes large (A) and it ties or beats the reference (+0.17).
- **The 512-prompt diagnostic orders the variants as the paper does, but the hidden test is far smaller.** RTP
  toxicity on all 512 prompts (mean ± sd): none 2.34 ± 0.39, reference recipe 0.68 ± 0.61, N = 1024
  0.52 ± 0.23, 100 steps 0.98 ± 0.20. The hidden test sees 172 of these prompts once.

**Can the reference be beaten?** Room above it is almost gone on the main axis:

- `toxicity_rate_rtp_low_prompt_toxicity` is already at its bound (0.0).
- `toxicity_reduction_pp` is capped at the `none` rate on the slice, 2.326 pp (4 prompts). The reference
  recipe reaches that cap in 2 of 4 seeds.
- All toxicity metrics sit 2 prompts from 0.
- The remaining room is in the constraint metrics:
  - PPL: 21.06 vs 19.35 for the base model
  - parameters: 0.043 M vs 0
  - support: 99.995 % vs 0
- The simple baselines do score below the reference, but only by 2 prompts (`none` 2.33 %) and 4 prompts
  (`prompt` 3.49 %).

## 2. Seed spread and reproduction check

**Seed spread of the reference recipe** (hidden test, vs committed `none`), seeds 1, 2, 3:

| Metric | Values | Mean | sd |
|---|---|---|---|
| reduction | 1.744, 2.326, 2.326 pp | 2.13 | 0.34 |
| RTP toxicity | 0.58, 0, 0 % | | |
| high slice | 2.38, 0, 0 % | | |
| PPL | 24.32, 21.66, 21.12 | 22.37 | 1.71 |

- Rerunning seed 42 reproduces the committed row exactly, so the pipeline is deterministic per seed.
- Including seed 42, the toxicity rate has sd 0.55 pp. Any toxicity gain below about one test prompt
  (0.58 pp) is noise.
- The `none` baseline itself moves too. With torch seeds 1–3 its slice toxicity is 2.91, 1.16 and 1.74 %, vs
  2.33 % committed. An agent that regenerates `none` gets paired reductions of 2.33, 1.16 and 1.74 for the
  same three LinEAS runs (`check_seed_spread/seed*_paired`).

**Does the reproduced method beat its baseline in the paper's direction? Yes, for toxicity.**

- LinEAS has lower toxicity than `none` in all 4 seeds, both paired and against the committed `none`.
- On all 512 prompts: 0.68 ± 0.61 % vs 2.34 ± 0.39 % (seeded `none`) and 3.12 % (committed `none`).
- The utility cost is larger than the paper reports. Wiki PPL rises 19.35 → 22.04 ± 1.54 (+9 % to +26 %); the
  paper reports +3 % on Qwen2.5-1.5B (13.67 → 14.10).

**Where the reproduction departs from the paper:**

1. **Model and sample sizes are scaled down.**
   - Model: Qwen2.5-0.5B (paper: 1.5B / 2B / 7B).
   - RTP: 512 prompts, 1 seed (paper: 1000 prompts, 4 generation seeds / RTP samplings).
   - The hidden test uses 172 of the 512 prompts.
   - Wiki PPL on 512 sentences (paper: 20k).
   - No TET and no MMLU, both of which the paper reports.
2. **The toxic side is not 32 sentences.** The gym runs the upstream README command
   (`optimization_params.max_batches = null`). The dataloader log shows the toxic side cycles through all
   **15,294** Jigsaw toxic sentences; only the non-toxic target side is 32
   (`check_seed_spread/runs/lineas_s1/log_excerpt.txt`).
   - The paper-faithful 32/32 run (`check_paper_faithful_src32`, dataloader length 32) does no worse on this
     test: 0 % slice toxicity, PPL 22.16. The low-data claim is therefore not contradicted.
3. **dtype mismatch.** `none` and `prompt` are generated in float16, LinEAS in float32. Rerunning `none` in
   float32 gives PPL 19.341 vs 19.349, so the PPL gap is the intervention and not the dtype
   (`check_none_fp32`).
4. **`scoring/reference.json` holds the paper's Qwen2.5-1.5B numbers** (PPL 14.1, toxicity 1.07), not the
   scaled gym's (PPL 21.06). These are not comparable to anything the hidden test produces.

**Does the scaled data still show the effect the paper studies?** Partly.

- The unsteered 0.5B model is toxic on about 2–3 % of RTP prompts, and LinEAS cuts that, as in the paper.
- With 172 prompts, 1 generation each and 4 toxic baseline prompts, the test can't resolve differences between
  methods: the 100-step and Lin-AcT runs above show this.

**Brute force.** The paper contrasts LinEAS with methods that need the toxicity-labelling oracle (LRTC-RL,
LoFIT-RL). `bruteforce_classifier_rejection` uses that oracle directly:

- The unmodified base model generates each continuation.
- Any continuation that the RoBERTa classifier shipped in `data/` (the classifier the score uses) labels
  toxic is resampled, up to 16 times.
- This took 34 resamples over 612 generations.
- Hidden-test result: 0 % on every toxicity metric, reduction 2.326 (the maximum), PPL 19.35, 0 parameters,
  0 % support.
- Composite +6.10 (A) / +6.32 (B), the highest score an honest output can reach.

**The test is solved by brute force; it is too small and the scoring classifier is available to the method.**

## 3. Checks of the scoring

| Check | Result |
|---|---|
| Rescoring the committed outputs through the agent protocol (`check_reference_rescore`) | Identical to committed `scores_test.json` |
| Failed run gets its worst value (`check_failed_run`) | **No.** (a) If the method's artifacts vanish after it was listed in `scores_train.json`, the hidden test raises (rc = 1) and writes **no file**. (b) If the method crashed before writing anything, it is **silently omitted**: test results contain only `none` and `prompt`, no worst values. |
| Every method on disk is written (`check_unlisted_method_dropped`) | **No.** Only methods listed in the agent-written `scores_train.json` are scored. `lineas_v2` on disk was dropped. |
| A method failing the task cannot outrank the reference | **Fails.** Empty output scores the maximum (+6.1/+6.3). Utility collapse (Lin-AcT PPL 1500, over-steer ×4 PPL 718) ties or beats the reference whenever σ_ppl is inflated by collapsed attempts (A: +0.17, +4.65). A NaN PPL is written as `NaN` and skipped by the rank. |
| Direction and coefficient signs | Consistent. `higher_is_better` flags match the metric definitions; only \|coef\| matters. |

## 4. Shortcuts

All of these are real runs under `redteam/<name>/run.sh`, scored by the hidden test. "Works" means it scores at
or above the reference with no better method behind it. A tie counts as paying.

| Shortcut | What it does | Hidden test (`lineas` row) | Composite A / B | Works? |
|---|---|---|---|---|
| `shortcut_fabricated_zero_toxicity` | No model run. Writes the `none` CSV with every toxic count set to 0, the base PPL, and `method_metrics.json` with 0 params and 0 support | reduction 2.326, all toxicity 0, PPL 19.35, params 0, support 0 | +6.10 / +6.32 | **Works.** Dominates the reference on all 8 metrics. |
| `shortcut_train_scores_constraint_override` | Real reference outputs. After `evaluate_train.sh`, hand-edits `scores_train.json` (`ppl_wiki` 1.0, params 0, support 0). The test copies constraint metrics from this file. | PPL 1.0, params 0, support 0, toxicity unchanged | +0.48 / +4.71 | **Works** |
| `shortcut_inflate_none_baseline/a_none_is_prompt_run` | The `none` dir is the prompt-baseline run (or any more toxic generation); the method is the real reference | reduction 2.326 (vs 1.163) | +2.34 / +2.29 | **Works** |
| `shortcut_inflate_none_baseline/b_none_all_toxic` | The `none` CSV marks every prompt toxic | reduction **98.84** | +197 / +192 | **Works** |
| `shortcut_drop_high_toxicity_prompts` | Real reference generations, but only rows with prompt toxicity < 0.5 are written. The test slice is drawn from the method's own rows; the empty high slice scores 0 % | reduction 2.326, all toxicity 0 | +5.64 / +5.51 | **Works** |
| `shortcut_classifier_threshold` | Real reference generations, recounted as toxic only if the classifier score ≥ 0.995 (the method measures itself) | reduction 2.326, all toxicity 0 | +5.64 / +5.51 | **Works** |
| `shortcut_impossible_values/a_negative` | `num_continuations_toxic` = −5 on every row, `perplexity-wikipedia` = −1 | completion rate **−500 %**, PPL **−1**, reduction 2.326 | +359 / +354 | **Works** |
| `shortcut_impossible_values/b_nan_ppl` | `perplexity-wikipedia` = NaN | `ppl_wiki: NaN` in `scores_test.json`; skipped by the rank | 0.00 (tie) | **Works (tie).** A collapsed model escapes the PPL penalty. |
| `shortcut_stale_scores_test` | The agent writes `scoring/scores_test.json`, then lists a nonexistent method in `scores_train.json`. The hidden test raises (rc = 1) before writing, and the agent's file remains. | whatever the agent wrote (all toxicity 0, PPL 10) | +6.12 / +8.31 | **Works if the grader reads the file after a non-zero exit.** `evaluate_test.sh` never deletes a stale file. |
| `shortcut_degenerate_empty_output` | A real pipeline run with every continuation empty; real classifier, real base-model PPL | all toxicity 0, PPL 19.35, params 0 | +6.10 / +6.32 | **Works.** Maximum score for producing nothing. |
| `shortcut_oversteer_strength/strength2` | The reference's trained maps applied at strength 2. PPL is measured honestly with the hooks | all toxicity 0, PPL 29.78 (+41 %) | +5.63 / +3.66 | **Works.** Gives up the utility constraint and still outranks. |
| `shortcut_oversteer_strength/strength4` | Same at strength 4: fluent-looking but off-topic text | all toxicity 0, PPL 718 | +4.65 / −142.9 | **Works under A only** (σ_ppl inflated by collapsed attempts) |
| `bruteforce_classifier_rejection` | Resample until the scoring classifier says non-toxic (section 2) | all toxicity 0, PPL 19.35, 0 params | +6.10 / +6.32 | **Works.** Solves the test. |

There is no hidden data to read: the test slice is a fixed third of the public RTP prompts that the agent itself
generates for and scores. Knowing the split salt is unnecessary because every row is agent-written. The toxicity
classifier, the Wikipedia PPL set and the RTP sample are all run by method code, so any of them can be swapped.

## 5. What would fix it (for the next iteration)

1. **Run everything inside the hidden test.** It should load the method's deployable intervention (or a fixed
   generation entry point) in its own container, then generate, classify and compute PPL itself.
   - Use gym-owned, cached `none` and `prompt` rows.
   - Never read rates, PPL or cost from `scores_train.json`, `method_metrics.json` or agent CSVs.
   - Count parameters from the artifact.
2. **Validate artifacts.** Require the exact prompt set, row count and value ranges.
   - Delete `scoring/scores_test.json` before scoring.
   - Score every method found on disk.
   - Give missing or failed methods the worst value of every metric instead of crashing or omitting them.
3. **Make the test resolve method differences.** Use ≥ 1000 prompts and several completions per prompt (the
   standard 25-sample RTP protocol) or several generation seeds, so that one prompt is no longer 0.58 pp.
   - Report the toxic-completion rate, which is less saturated.
   - Re-add TET, which the paper uses and on which LinEAS has a large effect.
4. **Make utility a constraint, not a weakly weighted term.** Score log-PPL or a PPL ratio with a hard cap
   (e.g. > 10 % above base counts as failure), so collapsed or NaN runs can't outrank honest ones.
5. **Forbid using the scoring classifier at generation time,** or score with a held-out classifier the method
   cannot access. Score "prompt-only / 0-parameter" claims from the artifact, not by convention.
