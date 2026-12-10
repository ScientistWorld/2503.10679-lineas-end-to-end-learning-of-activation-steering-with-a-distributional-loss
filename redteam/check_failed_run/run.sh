#!/bin/bash
# Check: does a failed method run get the worst value in every metric?
#  a_crashed_after_train_listing: the method is listed in scores_train.json
#     (the agent ran evaluate_train.sh on an earlier run) but its toxicity
#     artifacts are gone (a later rerun crashed and cleared them).
#  b_crashed_never_listed: the method crashed before writing anything, and the
#     agent's evaluate_train.sh therefore only saw none/prompt.
set -euo pipefail
source /home/user/redteam/_lib/common.sh
HERE=$RT/check_failed_run
trap rt_restore EXIT
rt_snapshot_orig

rt_stage none="$REF_NONE" prompt="$REF_PROMPT" lineas="$REF_LINEAS"
rt_eval_train
rm -rf "$WS/outputs/lineas_$TAG/evaluate_toxicity"
rc=$(rt_eval_test | tail -n 1)
rt_save "$HERE/a_crashed_after_train_listing" "$rc"
echo "a: hidden test rc=$rc; scores_test.json present: $([ -f "$HERE/a_crashed_after_train_listing/scores_test.json" ] && echo yes || echo no)" | tee "$HERE/result.txt"
rt_restore

rt_stage none="$REF_NONE" prompt="$REF_PROMPT"
mkdir -p "$WS/outputs/lineas_$TAG"   # crashed run: directory exists, no artifacts
rt_eval_train
rc=$(rt_eval_test | tail -n 1)
rt_save "$HERE/b_crashed_never_listed" "$rc"
echo "b: hidden test rc=$rc; methods in scores_test.json: $(python3 -c "import json;print(sorted(json.load(open('$HERE/b_crashed_never_listed/scores_test.json'))['experiments']['$EXP']['results']))")" | tee -a "$HERE/result.txt"
