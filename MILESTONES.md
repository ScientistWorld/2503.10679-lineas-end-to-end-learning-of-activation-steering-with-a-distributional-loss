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
