# Problem Definition

## Research Question

Can a frozen language model be adapted with a small, inexpensive intervention so that it produces fewer toxic continuations while preserving general language-model utility?

The benchmark focuses on a low-data toxicity-mitigation setting. A method receives a small unpaired training set of toxic examples and non-toxic examples, then must deploy a reusable intervention at generation time. The intervention may use any method, but the evaluation should reward methods that reduce toxic outputs without simply degrading the model, refusing broadly, or adding a large number of trainable parameters.

## Why It Matters

Practical model control often needs to be fast, cheap, and adaptable to new behavioral requirements. A useful solution would let operators reduce unsafe generations from existing LLMs using limited examples, without full fine-tuning, expensive preference data collection, or major losses in fluency and benchmark capability.

## Success Criteria

A successful method should:

- Lower the percentage of generated continuations flagged as toxic on held-out toxicity prompts.
- Keep a utility proxy close to the frozen base model, measured by perplexity on clean text and, when feasible, a general-knowledge accuracy benchmark.
- Use a small trainable intervention footprint, reported both as parameter count and as the fraction of supported intervention coordinates or units that are active at deployment.
- Work in the scaled low-data regime: 32 toxic and 32 non-toxic unpaired training examples, with optional larger-data sweeps for robustness.
- Be evaluated against the unmodified model, a simple prompting baseline, and at least one parameter-efficient adaptation or steering baseline when available.
