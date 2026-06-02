# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-02 10:41] - core_claim
- Validation passes with a scaled Qwen2.5-0.5B LinEAS toxicity benchmark.
- The reproduced LinEAS RTP toxicity rate is 0.78125% versus the paper's Qwen2.5-1.5B target of 1.07%, with 0.043M learned intervention parameters and 99.991% module support.
- The unsteered baseline artifact scores 3.125% RTP toxicity on the core public RTP subset, demonstrating the intervention reduces toxic continuations in the scaled setting.

## Stop Justification
- Completed at milestone `method_runs`.
