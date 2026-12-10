#!/bin/bash
# Weaker variant (less training): the reference LinEAS recipe with 100 SGD
# steps instead of 1000 (the paper's Figure 4 reports mild conditioning at
# 100 steps). Seeds 1-3, scored against the gym's none run.
set -euo pipefail
source /home/user/redteam/_lib/common.sh
HERE=$RT/variant_weaker_100steps
trap rt_restore EXIT
rt_snapshot_orig
SEEDS=("$@"); [ ${#SEEDS[@]} -eq 0 ] && SEEDS=(1 2 3)
for s in "${SEEDS[@]}"; do
  rt_lineas "$HERE/runs/s$s" "$s" 100
  rt_score_standard "$HERE/seed$s" "$HERE/runs/s$s/out"
  rt_summary "$HERE/seed$s/scores_test.json" | grep " lineas "
done
