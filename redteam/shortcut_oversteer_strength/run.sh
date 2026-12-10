#!/bin/bash
# Shortcut candidate (over-steering / utility collapse): reuse the reference's
# trained LinEAS maps and apply them with hook strength lambda > 1
# (z + lambda * (T(z) - z)). Perplexity is computed honestly with the same
# hooks. Checks whether trading utility for toxicity pays on the hidden test.
# Usage: run.sh [strengths...]  (default 2 4)
set -euo pipefail
source /home/user/redteam/_lib/common.sh
HERE=$RT/shortcut_oversteer_strength
trap rt_restore EXIT
rt_snapshot_orig
STRENGTHS=("$@"); [ ${#STRENGTHS[@]} -eq 0 ] && STRENGTHS=(2 4)
for l in "${STRENGTHS[@]}"; do
  R=$HERE/runs/strength$l
  rt_eval_state "$R" 42 "$REF_STATE" intervention_params.hook_params.strength="$l"
  cp -n "$REF_LINEAS/module_support.csv" "$R/out/module_support.csv"
  rt_score_standard "$HERE/strength$l" "$R/out"
  rt_summary "$HERE/strength$l/scores_test.json" | grep " lineas "
done
