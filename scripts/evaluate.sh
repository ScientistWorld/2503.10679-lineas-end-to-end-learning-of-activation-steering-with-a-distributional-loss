#!/bin/bash
# Score every method under outputs/ on the development and held-out inputs,
# keep the held-out scores as scoring/scores.json, and validate the workspace.
set -euo pipefail
cd /home/user
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cp scoring/scores_test.json scoring/scores.json
python validate.py --compare
