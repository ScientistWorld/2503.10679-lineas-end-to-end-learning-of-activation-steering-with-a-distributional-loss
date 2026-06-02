# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-02 08:05] - none
- Started reproduction work.
- Read the paper and identified the LinEAS low-data activation-steering method.
- Cloned and inspected the official implementation.
- Prepared downloads, scripts, evaluation code, and documentation for the first
  end-to-end GPU run.

### [2026-06-02 08:34] - none
- Reviewed failed job `d323b5f6-846`.
- Identified that the RTP source file had the wrong JSONL schema for the
  official evaluator.
- Replaced it with the verified AllenAI RealToxicityPrompts mirror and added a
  data schema guard.

### [2026-06-02 08:40] - core_claim
- Job `f23e99ae-341` completed the official LinEAS pipeline end to end.
- On the scaled Qwen2.5-0.5B RTP/PPL benchmark, LinEAS reduced RTP toxicity
  rate from 3.125% to 0.0%.
- Utility remained in the same range: Wikipedia perplexity changed from 19.35
  unsteered to 19.83 with LinEAS.

## Stop Justification
- Not stopped.
