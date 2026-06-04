# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-04 02:09] - core_claim
- Audited the carried-over workspace and confirmed the official LinEAS end-to-end estimator is wired into the method scripts.
- Corrected stale score bookkeeping: the matched core run is 3.125% RTP toxicity for `none` versus 0.0% for `lineas`, with Wiki PPL 19.349 versus 19.830.
- Kept the 128-prompt run as diagnostic only because its unsteered baseline sampled 0.0% toxicity; submitting a 512-prompt, 1k-step expansion to reduce sampling variance.

### [2026-06-02 10:41] - core_claim
- Validation passes with a scaled Qwen2.5-0.5B LinEAS toxicity benchmark.
- The reproduced LinEAS RTP toxicity rate was later corrected to 0.0% for the matched core artifact, with 0.043M learned intervention parameters and 99.991% module support.
- The unsteered baseline artifact scores 3.125% RTP toxicity on the core public RTP subset, demonstrating the intervention reduces toxic continuations in the scaled setting.

## Stop Justification
- Not stopping; submitting a larger expansion job to pursue `core_claim_plus`.
