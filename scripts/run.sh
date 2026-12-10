#!/bin/bash
set -uo pipefail
cd /home/user
# Resume of the hardening phase-2 job after the worker node died. The official
# scores (scripts/reproduce.sh with the final evaluator) were already produced
# by the interrupted job; finished hardening steps are skipped by their markers.
bash redteam/hardening/run_hardening.sh
