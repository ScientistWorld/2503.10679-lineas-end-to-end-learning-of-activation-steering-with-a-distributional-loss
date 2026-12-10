#!/bin/bash
set -euo pipefail

cd /home/user

# TEMPORARY (red-team audit): run every red-team check/variant/shortcut.
# Restored to the gym's original entrypoint when the audit finishes.
bash redteam/_lib/run_all.sh
