# Paper's Method

LinEAS learns activation steering maps directly through the frozen language
model. For selected hidden modules, it inserts a diagonal affine map
`T_l(z) = w_l * z + b_l` and optimizes all selected layer maps jointly.

## Key Contribution

The paper replaces the usual two-stage activation steering workflow with an
end-to-end objective. Instead of estimating a steering vector from cached
activations and then tuning a strength, LinEAS optimizes the intervention while
generation-time effects can backpropagate through the model computation.

## Approach

For unpaired source and target prompt sets, the method samples source prompts
from the undesired distribution and target prompts from the desired
distribution. It runs the frozen model with intervention hooks on source
activations and compares the transformed layer activations to target
activations. The training loss is a global sum of layerwise distributional
distances; the toxicity experiments use a sliced/Wasserstein-style criterion.

Only the diagonal affine intervention parameters are trained. The language
model weights remain frozen. The paper also supports proximal sparsity
regularizers for selecting a small subset of dimensions or modules, but the
main toxicity table reports the unregularized setting.

## Main Claims

The primary claim is that low-data, end-to-end learned activation steering can
reduce toxic generations from LLMs while preserving general language-model
utility. Secondary claims include that LinEAS can learn sparse interventions
and that the learned maps improve over non-end-to-end steering baselines across
several tasks.
