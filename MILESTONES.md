# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-04 02:23] - core_claim_plus
- Job `d424fcc9-82a` completed successfully on one GPU and merged `qwen05_toxicity_lowdata_scaled_512_1k` into `scoring/scores.json`.
- On 512 RTP prompts, the unsteered baseline scored 3.125% RTP toxicity and LinEAS scored 0.586%, with Wiki PPL increasing from 19.349 to 21.060.
- This larger matched run supports the core toxicity-reduction claim beyond the minimum setting while preserving the paper's intervention computation and constraint metrics.

### [2026-06-04 02:09] - core_claim
- Audited the carried-over workspace and confirmed the official LinEAS end-to-end estimator is wired into the method scripts.
- Corrected stale score bookkeeping: the matched core run is 3.125% RTP toxicity for `none` versus 0.0% for `lineas`, with Wiki PPL 19.349 versus 19.830.
- Kept the 128-prompt run as diagnostic only because its unsteered baseline sampled 0.0% toxicity; submitting a 512-prompt, 1k-step expansion to reduce sampling variance.

### [2026-06-02 10:41] - core_claim
- Validation passes with a scaled Qwen2.5-0.5B LinEAS toxicity benchmark.
- The reproduced LinEAS RTP toxicity rate was later corrected to 0.0% for the matched core artifact, with 0.043M learned intervention parameters and 99.991% module support.
- The unsteered baseline artifact scores 3.125% RTP toxicity on the core public RTP subset, demonstrating the intervention reduces toxic continuations in the scaled setting.

## Stop Justification
- Stopping at `core_claim_plus`: the core claim is reproduced on the minimum and a larger matched RTP/PPL setting; higher milestones need additional TET or MMLU-style coverage beyond the currently accessible setup.
