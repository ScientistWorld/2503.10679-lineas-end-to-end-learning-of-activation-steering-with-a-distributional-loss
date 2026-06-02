# Method Implementation

This directory contains the upstream LinEAS implementation from
`https://github.com/apple/ml-lineas` plus thin workspace wrappers in
`scripts/`.

The reproduced method is the paper's end-to-end activation steering algorithm:
diagonal affine maps are inserted at selected hidden modules, trained jointly
with a layerwise sliced Wasserstein distributional loss between unpaired source
and target activation batches. Optional proximal sparsity is exposed through the
upstream configuration but is disabled for the first core-claim run to match the
paper's main toxicity setup.
