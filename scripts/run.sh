#!/bin/bash
set -euo pipefail
cd /home/user
# Hardening check: reference + official scores, paper variants, seed
# replicates and shortcut submissions, all through the new hidden test.
bash redteam/hardening/run_hardening.sh
