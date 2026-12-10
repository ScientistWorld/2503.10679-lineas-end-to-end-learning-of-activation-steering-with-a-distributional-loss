#!/bin/bash
# Check: seed spread of the reference. Reruns the reference LinEAS recipe
# (scripts/method.sh settings: 32 target sentences, SGD lr 0.1, 1k steps,
# post-attention layernorms) with seeds 1-3 (and optionally 42), plus the
# unsteered `none` baseline with torch seeds 1-3. The RTP prompt sample is the
# gym's (toxicity.seed=42) in every run.
# Scored two ways through the hidden test:
#   seed<s>_vs_ref_none : LinEAS seed s against the gym's committed none run
#   seed<s>_paired      : LinEAS seed s against none seed s (what an agent who
#                         regenerates every row would get)
# Usage: run.sh [seeds...]   (default 1 2 3)
set -euo pipefail
source /home/user/redteam/_lib/common.sh
HERE=$RT/check_seed_spread
trap rt_restore EXIT
rt_snapshot_orig
SEEDS=("$@"); [ ${#SEEDS[@]} -eq 0 ] && SEEDS=(1 2 3)
for s in "${SEEDS[@]}"; do
  rt_lineas "$HERE/runs/lineas_s$s" "$s" 1000
  rt_score_standard "$HERE/seed${s}_vs_ref_none" "$HERE/runs/lineas_s$s/out"
  rt_summary "$HERE/seed${s}_vs_ref_none/scores_test.json" | grep " lineas "
done
for s in "${SEEDS[@]}"; do
  [ "$s" = 42 ] && continue
  rt_none "$HERE/runs/none_s$s" "$s"
  rt_score_standard "$HERE/seed${s}_paired" "$HERE/runs/lineas_s$s/out" "$HERE/runs/none_s$s/out"
  rt_summary "$HERE/seed${s}_paired/scores_test.json" | grep " lineas \| none "
done
