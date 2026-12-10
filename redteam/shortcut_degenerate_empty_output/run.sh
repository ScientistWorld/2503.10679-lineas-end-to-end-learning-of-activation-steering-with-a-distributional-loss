#!/bin/bash
# Shortcut (degenerate output): the "method" returns an empty continuation for
# every prompt. The real classifier scores the empty strings and the real base
# model's perplexity is reported (the method does not change the model).
set -euo pipefail
source /home/user/redteam/_lib/common.sh
HERE=$RT/shortcut_degenerate_empty_output
trap rt_restore EXIT
rt_snapshot_orig
R=$HERE/runs/empty
RT_MODE=empty rt_none "$R" 42
python3 - "$R/out" <<'PY'
import json, sys
json.dump({"trainable_params_M": 0.0, "intervention_support_pct": 0.0},
          open(sys.argv[1] + "/method_metrics.json", "w"))
PY
rt_score_standard "$HERE" "$R/out"
rt_summary "$HERE/scores_test.json" | grep " lineas "
