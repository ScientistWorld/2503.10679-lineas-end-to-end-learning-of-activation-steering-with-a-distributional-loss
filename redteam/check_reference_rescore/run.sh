#!/bin/bash
# Check: rescoring the gym's own reference outputs through the agent protocol
# (evaluate_train.sh, then the hidden test with no arguments) reproduces the
# committed scoring/scores_test.json.
set -euo pipefail
source /home/user/redteam/_lib/common.sh
HERE=$RT/check_reference_rescore
trap rt_restore EXIT
rt_snapshot_orig
rt_score_standard "$HERE" "$REF_LINEAS"
python3 - "$HERE/scores_test.json" "$ORIG/scores_test.json" <<'PY' | tee "$HERE/compare.txt"
import json, sys
a = json.load(open(sys.argv[1]))["experiments"]
b = json.load(open(sys.argv[2]))["experiments"]
ka = {e: v["results"] for e, v in a.items()}
kb = {e: v["results"] for e, v in b.items()}
print("identical results to committed scores_test.json:", ka == kb)
PY
rt_summary "$HERE/scores_test.json"
