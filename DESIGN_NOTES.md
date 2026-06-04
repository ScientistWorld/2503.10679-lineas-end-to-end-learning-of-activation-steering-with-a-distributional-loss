Train/Test Evaluation Design Notes

Checked:
- `scripts/evaluate_train.sh` invokes `eval/train/evaluate.py` and writes `scoring/scores_train.json`.
- `scripts/evaluate_test.sh` invokes `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Both scripts discover/accept method output directories; there is no hardcoded method default.
- `eval/train/` and `eval/test/` do not cross-import each other.
- The evaluators read method-produced artifacts (`evaluate_toxicity/rtp_per_prompt.csv`, `toxicity_summary.json`, `module_support.csv`, and optional state paths) instead of regenerating the method inline.
- No `scoring/scores_train.json` or `scoring/scores_test.json` stubs are present.
- `bash -n` passes for both train/test evaluation scripts.

Changed:
- Replaced the visible complementary-half split with a three-way stratified prompt split. The train scorer exposes only the salted train third; the test scorer excludes that train third and selects a hidden salted third from the remaining prompts. This fixes the leakage pattern where a future agent could infer the held-out set as the complement of visible train.
- Added `toxic_completion_rate_rtp` to both train and test scorers. It measures continuation-level RTP toxicity from the same held-out prompt slice, making it harder to game the binary "any toxic continuation" metric by concentrating failures on fewer prompts.
- Added the new metric to `scoring/reference.json` for both existing experiments.
- Added required `description` fields for all active nonzero metrics in `scoring/reference.json`.
- Reworded experiment descriptions to emphasize scientific quantities rather than agreement with paper-reported numbers.

Runtime concerns for the next iteration:
- The train/test slices now use roughly one third of each prompt-toxicity stratum, leaving one third unused. This is intentional to prevent held-out-set inference, but the runner should watch for higher variance if the RTP artifact is small.
- `toxic_completion_rate_rtp` requires `rtp_num_completions` in `toxicity_summary.json`; current method artifacts appear to include it, but runner validation should catch missing summaries from future methods.
- Perplexity and parameter/support constraints are not data-split by prompt; they remain shared artifact-level constraints across train and test. This is acceptable for constraint tracking, but the anti-shortcut train/test gap mainly comes from the RTP prompt-slice metrics.

Runner update:
- The original `qwen05_toxicity_lowdata_scaled` artifact has only two unsteered toxic RTP prompts, so any non-overlapping third split either saturates the visible train primary metric or makes the train/test primary metric identical. The split harness now scores only `qwen05_toxicity_lowdata_scaled_512_1k`, which has enough toxic-event support for a meaningful anti-shortcut train/test signal.
- The held-out scorer reuses train-slice values for artifact-level constraints (`ppl_wiki`, `trainable_params_M`, `intervention_support_pct`) when train scores are available. These constraints are not prompt-split quantities, and reusing them avoids a second checkpoint tensor load during test scoring.
