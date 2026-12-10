#!/bin/bash
set -uo pipefail
cd /home/user
# 1. Reference end to end with the final code and evaluator:
#    train outputs/lineas, score train/test -> scoring/scores_{train,test}.json.
bash scripts/reproduce.sh || echo "[run] reproduce.sh exited non-zero"
# 2. Hardening phase 2: score the paper's variants, seed replicates, extra
#    candidates and the shortcut submissions with the final evaluator, using
#    exactly the reference intervention trained above.
R=redteam/hardening/runs
if [ -f outputs/lineas/intervention/manifest.json ]; then
  mkdir -p "$R/outputs/lineas"
  rm -rf "$R/outputs/lineas/intervention"
  cp -a outputs/lineas/intervention "$R/outputs/lineas/intervention"
fi
bash redteam/hardening/run_hardening.sh
