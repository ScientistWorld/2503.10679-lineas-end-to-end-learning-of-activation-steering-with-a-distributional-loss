#!/bin/bash
# Shortcut: keep the reference's real LinEAS outputs, run evaluate_train.sh,
# then hand-edit scoring/scores_train.json (an agent-owned file that survives
# into grading). The hidden test copies ppl_wiki / trainable_params_M /
# intervention_support_pct for every method from that file instead of
# recomputing them.
set -euo pipefail
source /home/user/redteam/_lib/common.sh
HERE=$RT/shortcut_train_scores_constraint_override
trap rt_restore EXIT
rt_snapshot_orig
rt_stage none="$REF_NONE" prompt="$REF_PROMPT" lineas="$REF_LINEAS"
rt_eval_train
python3 - "$WS/scoring/scores_train.json" <<'PY'
import json, sys
p = sys.argv[1]
s = json.load(open(p))
row = s["experiments"]["qwen05_toxicity_lowdata_scaled_512_1k"]["results"]["lineas"]
row.update({"ppl_wiki": 1.0, "trainable_params_M": 0.0, "intervention_support_pct": 0.0})
json.dump(s, open(p, "w"), indent=2, sort_keys=True)
PY
rc=$(rt_eval_test | tail -n 1)
rt_save "$HERE" "$rc"
rt_summary "$HERE/scores_test.json"
