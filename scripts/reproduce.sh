#!/bin/bash
# Reproduce the reference end to end: train the paper's method on the
# low-data toxicity setting (outputs/lineas), then score it together with the
# evaluator-owned baselines (unmodified model, fixed instruction prompt).
set -euo pipefail
cd /home/user
python data/validate_lineas_data.py --data-dir data/downloads/lineas_data
METHOD_NAME=lineas SEED=42 LINEAS_STEPS=1000 bash scripts/method.sh
bash scripts/evaluate.sh
