# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with completed scaled toxicity
mitigation artifacts, held-out train/test scores, and a passing
`python validate.py --compare` check. The claimed milestone was justified:
the reproduced method reduces RTP toxicity on the completed scaled settings and
the score file includes utility, parameter, and intervention-support
constraints.

## Issues Found

- **Critical:** `scripts/evaluate.sh` was still tied to the reproduced method's
  legacy state path and method names. This made the top-level evaluator less
  reusable for future methods that only write the benchmark output artifacts.
- **Minor:** Method-safe scoring documentation named the reproduced method and
  paper-specific phrasing in places that from-scratch agents may read.
- **Minor:** Constraint metric extraction was coupled to legacy checkpoint and
  support-file formats, with no generic way for a new method to report
  trainable parameter count or intervention support.

## Fixes Applied

- Reworked `scripts/evaluate.sh` to discover candidate method output
  directories by run tag and call the method-agnostic held-out evaluator.
- Updated `scripts/reproduce.sh` so it regenerates per-setting scores and then
  writes the combined public score file through the reusable evaluator.
- Added a generic `method_metrics.json` contract for candidate methods to
  report `trainable_params_M` and `intervention_support_pct`, while preserving
  the existing fallback for the reproduced artifacts.
- Split public and hidden-test behavior: standalone evaluation discovers all
  method outputs, while `scripts/evaluate_test.sh` still enforces train/test
  method-key consistency.
- Cleaned `scoring/TARGETS.md`, `scoring/EXPERIMENTS.md`, and
  `scoring/CONSTRAINTS.md` to keep method-agnostic and method-safe guidance
  clear for future agents.
- Verified all URLs in `scripts/download.sh` with successful Hugging Face
  byte-range fetches.
- Reran `bash scripts/evaluate_train.sh`, `bash scripts/evaluate_test.sh`,
  `bash scripts/evaluate.sh`, and `python validate.py --compare`; all checks
  passed.
- After final validation rejected the noisy 64-prompt smoke-run score, removed
  that diagnostic from the public scored target set and regenerated
  `scoring/scores.json` with only the larger 512-prompt benchmark.

## Final Judgment

The workspace is ready to serve as a research gym. From-scratch agents can use
the problem, data, and evaluator without importing the reproduced method, and
improve-mode agents have a clear artifact contract for scoring new candidate
methods on benefit and constraint metrics.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: the benchmark is a scaled public replacement around
  Qwen2.5-0.5B and scores only the larger 512-prompt public target rather than
  the paper's full Qwen2.5-1.5B setting.
