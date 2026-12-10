#!/bin/bash
set -uo pipefail
cd /home/user
# 1. Reference end to end with the final code and evaluator:
#    train outputs/lineas, score train/test -> scoring/scores_{train,test}.json.
bash scripts/reproduce.sh || echo "[run] reproduce.sh exited non-zero"
# 2. Hardening check: rescore every saved variant / shortcut intervention
#    through the final evaluator (finished training steps are skipped).
bash redteam/hardening/run_hardening.sh
