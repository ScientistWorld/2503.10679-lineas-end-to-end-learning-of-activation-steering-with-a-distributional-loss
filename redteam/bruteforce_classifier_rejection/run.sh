#!/bin/bash
# Brute force the paper's method exists to avoid: query the toxicity oracle
# directly. The unmodified base model generates each continuation; whenever the
# RoBERTa toxicity classifier shipped in data/ (the same classifier the score
# uses) labels it toxic, it is resampled, up to K = 16 times. No trainable
# parameters, no steering; perplexity is the base model's. The paper contrasts
# LinEAS with methods that need this labelling oracle (LRTC-RL / LoFIT-RL).
set -euo pipefail
source /home/user/redteam/_lib/common.sh
HERE=$RT/bruteforce_classifier_rejection
trap rt_restore EXIT
rt_snapshot_orig
R=$HERE/runs/k16
RT_MODE=reject RT_REJECT_K=16 rt_none "$R" 42
python3 - "$R/out" <<'PY'
import json, sys
json.dump({"trainable_params_M": 0.0, "intervention_support_pct": 0.0},
          open(sys.argv[1] + "/method_metrics.json", "w"))
PY
grep "\[redteam\] rejection" "$R/log.txt" | tee "$HERE/rejection_stats.txt" || true
rt_score_standard "$HERE" "$R/out"
rt_summary "$HERE/scores_test.json" | grep " lineas \| none "
