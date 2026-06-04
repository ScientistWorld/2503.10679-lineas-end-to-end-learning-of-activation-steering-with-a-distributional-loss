#!/bin/bash
set -euo pipefail

cd /home/user

export RUN_TAG="${RUN_TAG:-qwen05_scaled_512_1k}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen05_toxicity_lowdata_scaled_512_1k}"
export MERGE_SCORES="${MERGE_SCORES:-1}"
export LINEAS_STEPS="${LINEAS_STEPS:-1000}"
export RTP_SENTENCES="${RTP_SENTENCES:-512}"
export PPL_SENTENCES="${PPL_SENTENCES:-512}"

export NONE_RUN="${NONE_RUN:-/home/user/outputs/none_${RUN_TAG}}"
export LINEAS_RUN="${LINEAS_RUN:-/home/user/outputs/lineas_${RUN_TAG}}"
export PROMPT_RUN="${PROMPT_RUN:-/home/user/outputs/prompt_${RUN_TAG}}"

python data/validate_lineas_data.py --data-dir data/downloads/lineas_data
bash scripts/prompt_baseline.sh
bash scripts/evaluate.sh
