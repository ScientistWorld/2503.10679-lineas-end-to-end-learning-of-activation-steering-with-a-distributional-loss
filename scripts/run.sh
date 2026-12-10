#!/bin/bash
set -euo pipefail

cd /home/user

# Default job entrypoint for the scheduler. Re-run the complete scaled
# reproduction rather than only re-scoring stale artifacts.
bash scripts/reproduce.sh
