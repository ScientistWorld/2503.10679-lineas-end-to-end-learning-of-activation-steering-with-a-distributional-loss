#!/bin/bash
set -euo pipefail
cd /home/user
# Reproduce the reference end to end: train LinEAS (paper settings) into
# outputs/lineas, then score it with the evaluator-owned baselines on the
# development (train) and held-out (test) slices.
bash scripts/reproduce.sh
