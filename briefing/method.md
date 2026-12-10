# Paper's Method

LinEAS learns activation steering maps directly through the frozen language
model. For selected hidden modules, it inserts a diagonal affine map
`T_l(z) = w_l * z + b_l` and optimizes all selected layer maps jointly.

## Key Contribution

The paper replaces the usual two-stage activation steering workflow (estimate
each layer's map from cached activations, then tune a strength) with an
end-to-end objective: all maps are trained together while the effect of earlier
maps propagates through the model to later layers.

## Approach

For unpaired source (toxic) and target (non-toxic) sentence sets, the method
runs the frozen model with the maps attached on source sentences and compares
each layer's transformed activations to the target sentences' activations at
the same layer. The loss is the sum over layers of coordinate-wise 1D
Wasserstein distances between the two activation distributions (mean-pooled
over tokens). Only the affine parameters are trained; the language model stays
frozen. An optional sparse-group-lasso penalty, applied with proximal steps,
selects a subset of coordinates and layers to intervene on.

## Reproduction in this gym (`method/`, `scripts/method.sh`)

- Upstream implementation (`method/ml-lineas`, Apple's LinEAS code), run with
  the paper's Section 4.1 settings: Qwen2.5-1.5B in float32, maps on every
  `post_attention_layernorm` (28 x 1536 scales and shifts = 0.086M
  parameters), 32 toxic + 32 non-toxic Jigsaw sentences, SGD with learning
  rate 0.1 and cosine decay, 1000 steps, gamma = 0, seed 42.
- The learned maps are exported as TorchScript hooks
  (`method/export_intervention.py`) in the format the evaluator loads.
- `INTERVENTION=linear_act` gives the layer-wise Lin-AcT baseline and
  `INTERVENTION=mean_act` a closed-form difference-of-means shift; the
  `LINEAS_EXTRA` variable passes Hydra overrides (e.g. sparsity, data size).

## Main Claims

Low-data, end-to-end learned activation steering reduces toxic generations
while preserving utility, and does so better than layer-wise estimation of the
same maps. Secondary: sparsity regularization can shrink the intervened support
while keeping mitigation.
