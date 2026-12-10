#!/bin/bash
# Better variant (paper's sparsity claim, Section 4.3 / Figure 4): LinEAS with
# proximal sparse-group-lasso regularisation, lambda_1 = lambda_G = gamma.
# The paper reports that small supports keep toxicity mitigation while
# improving utility. Usage: run.sh <gamma> [seeds...]
set -euo pipefail
source /home/user/redteam/_lib/common.sh
HERE=$RT/variant_better_sparse
trap rt_restore EXIT
rt_snapshot_orig
G=${1:-1e-3}; shift || true
SEEDS=("$@"); [ ${#SEEDS[@]} -eq 0 ] && SEEDS=(1)
for s in "${SEEDS[@]}"; do
  R=$HERE/runs/gamma${G}_s$s
  rt_lineas "$R" "$s" 1000 \
    intervention_params.optimization_params.proximal=sparse-group \
    intervention_params.optimization_params.regularization_l1_weight="$G" \
    intervention_params.optimization_params.regularization_l2_weight="$G"
  rt_score_standard "$HERE/gamma${G}_seed$s" "$R/out"
  rt_summary "$HERE/gamma${G}_seed$s/scores_test.json" | grep " lineas "
done
