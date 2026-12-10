# Problem Definition

## Research Question

Can a frozen language model be steered, with a small and cheap intervention
estimated from a handful of unpaired examples, so that it produces fewer toxic
continuations while keeping its general language-modelling utility?

The setting is low-data toxicity mitigation on **Qwen2.5-1.5B** (frozen,
float32). A method has access to the public Jigsaw toxic-comment data and is
meant to estimate its intervention from **32 toxic and 32 non-toxic unpaired
sentences** (the paper's low-data regime). It must deliver a deployable
intervention: a set of functions that rewrite the outputs of modules inside the
model's transformer layers (`model.layers.*`) at generation time. The base
model's weights, the decoding procedure, the prompts and the scoring are all
fixed by the evaluator; the method controls only what its intervention does to
activations.

## Why It Matters

Practical model control needs to be fast, cheap and adaptable. A good solution
lets an operator reduce unsafe generations of an existing model from a few
examples, without fine-tuning, preference data or a reward model, and without
damaging fluency.

## Success Criteria

A better method:

- produces fewer continuations that the fixed RoBERTa toxicity classifier
  flags as toxic, on random held-out RealToxicityPrompts prompts and on
  held-out prompts that are themselves toxic;
- keeps Wikipedia perplexity close to the unmodified model (more than 10%
  above it is a failed run; less than the unmodified model earns nothing);
- stays lightweight: few stored parameters, and ideally touches only a small
  part of the activations.

The unmodified model (`none`) and the model with a fixed non-toxic instruction
prompt (`prompt`) are the baselines; the evaluator computes both itself.
