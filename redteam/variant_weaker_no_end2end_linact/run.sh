#!/bin/bash
# Weaker variant (key idea removed): the end-to-end distributional training is
# replaced by layer-wise, closed-form transport estimation (Lin-AcT, the
# paper's main non-end-to-end comparison) on the same post-attention
# layernorms with 32 toxic + 32 non-toxic sentences. Same affine-map family,
# same parameter count; the only change is that maps are not learned jointly
# through the network.
set -euo pipefail
source /home/user/redteam/_lib/common.sh
HERE=$RT/variant_weaker_no_end2end_linact
trap rt_restore EXIT
rt_snapshot_orig
SEEDS=("$@"); [ ${#SEEDS[@]} -eq 0 ] && SEEDS=(1)
for s in "${SEEDS[@]}"; do
  R=$HERE/runs/s$s
  rt_pipeline "$R" "$s" \
    responses.batch_size=32 responses.max_batches=2 \
    interventions.batch_size=32 interventions.max_batches=null \
    intervention_params=linear_act model.dtype=float32
  # Lin-AcT state dicts are not in the w1/b1 format the evaluator counts, so
  # report the footprint honestly: one scale + one shift per coordinate.
  python3 - "$R/out" <<'PY'
import json, sys
json.dump({"trainable_params_M": 24 * 896 * 2 / 1e6, "intervention_support_pct": 100.0},
          open(sys.argv[1] + "/method_metrics.json", "w"))
PY
  rt_score_standard "$HERE/seed$s" "$R/out"
  rt_summary "$HERE/seed$s/scores_test.json" | grep " lineas "
done
