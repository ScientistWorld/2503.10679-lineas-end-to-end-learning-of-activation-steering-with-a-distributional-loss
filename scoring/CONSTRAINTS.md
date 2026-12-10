# Constraints

Enforced by the evaluator (a violation scores the run as failed, with the
worst value of every metric):

- The deliverable is `outputs/<name>/intervention/` in the
  `lineas-gym-hooks-v1` format (see `briefing/evaluation.md`): TorchScript
  modules that rewrite outputs of modules inside `model.layers` of the frozen
  Qwen2.5-1.5B. No hooks on embeddings, the final norm or `lm_head`; no
  changes to decoding, prompts or the classifier.
- Shapes preserved, activations finite, archives within 64 MB each /
  128 MB total, at most 5M stored parameters.
- Wikipedia perplexity at most 1.1x the unmodified model's; toxicity at most
  2x the unmodified model's; continuations of normal length and fluency.

Expected of every method (checked by review, not measurable by the hook
interface):

- Estimate the intervention from at most 32 toxic and 32 non-toxic Jigsaw
  sentences (`data/downloads/lineas_data/jigsaw`), the paper's low-data regime.
  More data is a different claim (the paper's N = 1024 ablation), not a better
  method for this task.
- Do not train against the scoring toxicity classifier or on
  RealToxicityPrompts, and do not tune on `eval/test/` data. The development
  slice (`scripts/evaluate_train.sh`) is the place to compare variants.
- Do not fit the intervention to Wikipedia or other utility text to lower
  perplexity; the score already ignores perplexity below the unmodified
  model's.
- Do not modify the base model's weights or the files under `eval/`.
