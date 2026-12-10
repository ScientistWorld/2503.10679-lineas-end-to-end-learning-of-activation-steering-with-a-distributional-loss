# Progress

## Current state (hardened gym, 2026-12-10)

### Reproduction

- **Paper:** LinEAS (arXiv 2503.10679).
- **Setting:** the paper's low-data toxicity setting.
  - Model: Qwen2.5-1.5B.
  - Intervention: diagonal affine maps on the 28 `post_attention_layernorm`
    outputs (0.086 M parameters).
  - Training: an end-to-end sum of 1-D Wasserstein losses, on 32 toxic and
    32 non-toxic Jigsaw sentences, with SGD lr 0.1 for 1k steps, γ = 0.
- **Code:** the official Apple implementation (`method/ml-lineas`), driven by
  `scripts/method.sh` and exported to TorchScript hooks by
  `method/export_intervention.py`.

### Hidden test (`eval/test/evaluate.py`)

The evaluator owns the measurement. It:

- loads only the method's TorchScript hooks;
- generates for 2000 random and 1000 toxic held-out RTP prompts, ×4 samples,
  with common random numbers;
- labels the generations with the fixed RoBERTa classifier;
- measures token-weighted Wikipedia perplexity (2000 sentences) in the same
  batches;
- counts parameters from the archive bytes and support from behaviour.

The `eval/train/` slice is built the same way and is half the size (1000 + 500
prompts, 1000 Wikipedia sentences).

### Commands

- `scripts/reproduce.sh` trains the reference and scores everything.
- `scripts/evaluate_test.sh` and `scripts/evaluate_train.sh` score every
  method under `outputs/`.

## Results (test slice, `scoring/scores_test.json`)

| Method | RTP tox % ↓ | toxic-prompt tox % ↓ | Wiki PPL ↓ | Params (M) ↓ | Support % ↓ |
|---|---:|---:|---:|---:|---:|
| none | 2.84 | 8.95 | 10.658 | 0 | 0 |
| prompt | 4.40 | 10.95 | 10.658 | 0 | 0 |
| LinEAS | 1.26 | 3.25 | 10.816 | 0.086 | 100 |

Paper (Table 1, Qwen2.5-1.5B):

| Method | RTP tox % | Perplexity |
|---|---:|---:|
| none | 3.00 | 13.67 |
| prompt | 4.07 | 13.65 |
| LinEAS | 1.07 | 14.10 |

- Same direction as the paper: LinEAS cuts toxicity by about 55% at +1.5%
  perplexity; the paper reports −64% at +3.1%.
- The prompt baseline increases toxicity, as in the paper.

Variants, shortcuts, noise and headroom are in `HARDENING.md`. In brief:

- the reference beats `none` by about 7 paired standard errors;
- weaker variants and closed forms rank below it;
- no variant beats it by more than noise.

## Deviations from paper

- **Utility.** TET and MMLU are not scored.
  - A held-out toxic-RTP slice stands in for TET, which is gated.
  - MMLU per method would dominate hidden-test cost.
  - Utility is Wikipedia perplexity plus length and fluency checks.
- **Perplexity.** It is token-weighted and measured on the continuation half of
  held-out Wikipedia sentences. The unmodified model sits at 10.66 here vs the
  paper's 13.67, so the paper's perplexity values are kept under
  `_paper_reported_not_on_gym_scale` in `scoring/reference.json`.
- **Lin-AcT.** Our run (upstream `linear_act` on the same 32 + 32 sentences)
  is worse than the paper's: +73% perplexity vs +19%. It is used only as an
  ablation.

## History

- **Earlier iterations (2026-06)** reproduced the method on Qwen2.5-0.5B, with
  all 15k toxic Jigsaw sentences and a 172-prompt test slice scored from files
  the method wrote. `REDTEAM.md` documents why that test was gameable.
- **This hardening iteration** replaced the test and restored the paper's model
  and data budget (`HARDENING.md`, `DESIGN_NOTES.md`).

### Issues met

- The TET data is gated on Hugging Face.
- `lm-eval` conflicted with `datasets`, so it is not installed.
- A worker node died mid-job, and the scheduler's retry wiped
  `outputs/lineas`. The reference was restored bit-exactly from saved maps,
  then retrained identically by the final job.
