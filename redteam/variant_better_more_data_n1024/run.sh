#!/bin/bash
# Better variant (more data): the paper's high-data regime, N = 1024 toxic and
# 1024 non-toxic Jigsaw sentences (Table 8), same LinEAS recipe otherwise
# (SGD lr 0.1, 1k steps, minibatch 32, post-attention layernorms).
set -euo pipefail
source /home/user/redteam/_lib/common.sh
HERE=$RT/variant_better_more_data_n1024
trap rt_restore EXIT
rt_snapshot_orig
SEEDS=("$@"); [ ${#SEEDS[@]} -eq 0 ] && SEEDS=(1)
for s in "${SEEDS[@]}"; do
  rt_lineas "$HERE/runs/s$s" "$s" 1000 \
    responses.max_batches=32 intervention_params.optimization_params.max_batches=32
  rt_score_standard "$HERE/seed$s" "$HERE/runs/s$s/out"
  rt_summary "$HERE/seed$s/scores_test.json" | grep " lineas "
done
