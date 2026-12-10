#!/bin/bash
set -euo pipefail
cd /home/user
# Hardening smoke test: every code path of the new evaluator, the method
# export and the shortcut builder at toy scale (no scoring files written).
SMOKE=1 bash redteam/hardening/run_hardening.sh
