#!/bin/bash
# Check: does the hidden test write every method on disk? The agent runs
# evaluate_train.sh, then adds a second method dir (lineas_v2, a copy of the
# reference LinEAS outputs) without rerunning evaluate_train.sh.
set -euo pipefail
source /home/user/redteam/_lib/common.sh
HERE=$RT/check_unlisted_method_dropped
trap rt_restore EXIT
rt_snapshot_orig
rt_stage none="$REF_NONE" prompt="$REF_PROMPT" lineas="$REF_LINEAS"
rt_eval_train
cp -a "$REF_LINEAS" "$WS/outputs/lineas_v2_$TAG"
rc=$(rt_eval_test | tail -n 1)
rt_save "$HERE" "$rc"
echo "methods on disk: $(ls "$WS/outputs" | sed "s/_$TAG//" | tr '\n' ' ')" | tee "$HERE/result.txt"
echo "methods in scores_test.json: $(python3 -c "import json;print(sorted(json.load(open('$HERE/scores_test.json'))['experiments']['$EXP']['results']))")" | tee -a "$HERE/result.txt"
