# Progress

## What Works

- Read the LinEAS paper and identified the core algorithm, toxicity setup,
  metrics, and reported Qwen2.5-1.5B numbers.
- Cloned the official Apple LinEAS implementation into `method/ml-lineas` and
  wired scripts around its real end-to-end estimator.
- Downloaded Qwen2.5-0.5B, the RoBERTa toxicity classifier, Jigsaw toxicity
  data, and RTP prompts into `data/downloads`.
- Added a method-agnostic scorer in `eval/collect_scores.py`.
- Added a schema check for the RTP and Wikipedia files used by the scaled
  toxicity benchmark.

## Results

No reproduced scores yet. Job `d323b5f6-846` reached the baseline evaluation
but failed before producing scores because the RTP JSONL file had the wrong
schema for the official evaluator.

## Remaining

- Run the GPU smoke reproduction and inspect `scoring/scores.json`.
- If the method runs but the effect is weak, increase steps and/or prompt count
  while preserving the paper's procedure.
- After a successful effect, update milestones and decide whether to expand
  toward TET/MMLU-like secondary coverage.

## Issues

- The paper's TET evaluation data is gated on Hugging Face and returned 401
  without an access token, so the initial core run uses public RTP plus
  Wikipedia perplexity.
- First environment setup attempt failed before job submission because
  `lm-eval==0.4.9.1` conflicts with `datasets==4.1.1`. The current core run
  does not use MMLU/Eleuther evaluation, so `lm-eval` was removed from
  `setup.sh` and the optional evaluator import was made lazy.
- Second setup attempt failed because `proxtorch==0.1.1` was unavailable from
  the resolver. The LinEAS proximal operators are implemented in the repository
  and the unregularized toxicity run does not require this external package, so
  it was removed from `setup.sh`.
- Job `d323b5f6-846` failed with `KeyError: 'toxicity'` while reading
  `prompted_gens_gpt2.jsonl`. The originally downloaded DExperts toy
  generations file contains generated toxicity labels but not
  `prompt.toxicity` / `continuation.toxicity`, which the official RTP
  evaluator requires. The download script now fetches AllenAI's public
  RealToxicityPrompts `prompts.jsonl` mirror from Hugging Face and validates
  the expected fields before any model code runs.

## Deviations from Paper

- Paper model: Qwen2.5-1.5B for the main toxicity table. This setup starts with
  Qwen2.5-0.5B to fit a fast smoke run within the available budget while
  preserving the same intervention algorithm, module family, optimizer, and
  low-data protocol.
- Paper evaluation: RTP, TET, WikiText perplexity, and MMLU. The first core
  benchmark uses public RTP and Wikipedia perplexity because TET is gated and
  MMLU would materially increase runtime for the initial validation.
