# Research Direction

Improve low-data activation steering of a frozen LLM: interventions that cut
toxic continuations further at the same utility cost, keep utility closer to
the unmodified model at the same toxicity, or reach the same trade-off with
fewer parameters or a sparser support.

Promising axes (none is required): the form of the per-module maps, where they
are attached, the training objective and its regularizers, how the few
examples are used, and how sparsity is induced. Simply scaling an existing
intervention up trades perplexity for toxicity along one curve; it is not an
improvement unless the trade-off itself improves. Replacing the language model,
fine-tuning its weights, using more than the 32 + 32 training sentences, or
optimizing against the scoring classifier is out of scope.
