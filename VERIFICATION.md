# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with completed scaled toxicity
mitigation artifacts, train/test score files, and a reusable scoring path. The
claimed milestone was justified: the reproduced method reduces held-out RTP
toxicity versus the unmodified model and prompt baseline while reporting
utility, parameter-count, and intervention-support constraints.

## Issues Found

- **Minor:** A stale unused evaluator, `eval/collect_scores.py`, still exposed
  legacy method-specific arguments. The active scripts no longer called it, but
  leaving it in `eval/` made the public evaluator surface less clean.
- **Minor:** `scoring/CONSTRAINTS.md` used method-specific wording for
  checkpointed intervention artifacts.
- **Cosmetic:** `data/validate_lineas_data.py` and `briefing/evaluation.md`
  had wording that was either method-named or inconsistent with the exact
  scored metric key.

## Fixes Applied

- Removed the unused legacy evaluator from `eval/`.
- Updated constraint documentation to describe generic checkpointed
  intervention artifacts.
- Aligned the evaluation briefing with the scored metric key
  `trainable_params_M` and clarified support reporting for prompt-only methods.
- Made the data validator text generic to the toxicity benchmark.
- Removed generated `__pycache__` directories from the workspace.
- Verified all external URLs in `scripts/download.sh` resolve with HTTP 200.
- Reran `python validate.py --compare`, `bash scripts/evaluate_train.sh`,
  `bash scripts/evaluate_test.sh`, and `bash scripts/evaluate.sh`; all passed.

## Final Judgment

The workspace is ready to serve as a research gym. The problem/evaluation
documents are method-agnostic enough for from-scratch agents, and improve-mode
agents have a clear artifact contract for scoring new methods without importing
the reproduced method.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled public benchmark only; it uses Qwen2.5-0.5B and the
  512-prompt public RTP target rather than the paper's full model/data coverage.
