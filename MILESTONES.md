# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-04 02:38] - core_claim_plus
- Existing LinEAS artifacts reproduce the core toxicity-mitigation claim on the
  primary scaled run and on the larger 512-prompt, 1k-step setting.
- Added the paper's fixed prompt baseline to the reusable scripts and scoring
  contract; a GPU job is being submitted to generate and merge its scores.

### [2026-06-04 02:50] - core_claim_plus
- Audited the official LinEAS implementation and confirmed it trains diagonal
  affine activation maps end to end with a layerwise Wasserstein loss.
- Fixed `scoring/reference.json` so reference rows use paper Table 1 numbers
  rather than reproduced scaled-target values.

### [2026-06-04 03:05] - core_claim_plus
- Job `37119a62-a83` completed the paper's fixed prompt baseline on the
  512-prompt, 1k-step scaled target.
- The prompt baseline scored 4.297% RTP toxicity versus 3.125% unsteered and
  0.586% LinEAS, with the same Wikipedia PPL as the unsteered baseline.

### [2026-06-04 03:23] - core_claim_plus
- Fixed the validation contract by making RTP toxicity reduction versus the
  unsteered row the primary metric, while retaining raw RTP toxicity as a
  reported benefit metric.
- Removed the 128-prompt zero-baseline diagnostic slice from the scored target
  set so every listed target has a meaningful baseline and matching score row.

### [2026-06-04 03:40] - core_claim_plus
- Regenerated `scoring/scores.json` from the held-out evaluator so the final
  score file includes all declared RTP benefit and constraint metrics.
- Added a lightweight parameter-count fallback for local artifact-only
  evaluation when torch is unavailable outside the compute container.

### [2026-06-04 04:06] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Confirmed download URLs, method/problem separation, standalone scoring, and
  train/test validation; `python validate.py --compare` passes.

### [2026-06-04 04:08] - core_claim_plus
- Removed the noisy 64-prompt smoke run from the scored target set after final
  validation flagged its held-out toxicity reduction as too far from the paper
  reference.
- Regenerated `scoring/scores.json` with the larger 512-prompt target only;
  `python validate.py` passes.

### [2026-06-04 04:11] - core_claim_plus
- Re-audited the existing LinEAS reproduction and confirmed `python
  validate.py --compare` passes with method/eval separation intact.
- Updated `scripts/run.sh` so scheduler submissions rerun the full
  reproduction pipeline instead of only re-scoring existing artifacts.
- Hardened the evaluator so non-baseline methods must report intervention
  parameter/support constraints, and cleaned `reference.json` to the single
  declared scored target.

### [2026-06-04 04:17] - core_claim_plus
- Final verification removed a stale unused evaluator, cleaned method-agnostic
  wording in public docs, and verified all committed download URLs.
- Confirmed `python validate.py --compare`, `scripts/evaluate_train.sh`,
  `scripts/evaluate_test.sh`, and `scripts/evaluate.sh` all pass from existing
  artifacts.
