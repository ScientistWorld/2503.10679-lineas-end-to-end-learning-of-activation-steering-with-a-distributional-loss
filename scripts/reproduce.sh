#!/bin/bash
set -euo pipefail

cd /home/user

python data/validate_lineas_data.py --data-dir data/downloads/lineas_data
bash scripts/baseline.sh
bash scripts/prompt_baseline.sh
bash scripts/method.sh
bash scripts/evaluate.sh
