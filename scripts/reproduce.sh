#!/bin/bash
set -euo pipefail

cd /home/user

python data/validate_lineas_data.py --data-dir data/downloads/lineas_data

run_setting() {
  export RUN_TAG="$1"
  export EXPERIMENT_NAME="$2"
  export RTP_SENTENCES="$3"
  export PPL_SENTENCES="$4"
  export LINEAS_STEPS="$5"

  export NONE_RUN="/home/user/outputs/none_${RUN_TAG}"
  export LINEAS_RUN="/home/user/outputs/lineas_${RUN_TAG}"
  export PROMPT_RUN="/home/user/outputs/prompt_${RUN_TAG}"
  unset BASELINE_RESULTS_DIR LINEAS_RESULTS_DIR PROMPT_RESULTS_DIR LINEAS_STATE
  unset EXPERIMENT_CONFIGS

  bash scripts/baseline.sh
  bash scripts/prompt_baseline.sh
  bash scripts/method.sh
  bash scripts/evaluate.sh
}

run_setting qwen05_scaled qwen05_toxicity_lowdata_scaled 64 128 100
run_setting qwen05_scaled_512_1k qwen05_toxicity_lowdata_scaled_512_1k 512 512 1000

unset RUN_TAG EXPERIMENT_NAME
export EXPERIMENT_CONFIGS="qwen05_toxicity_lowdata_scaled=qwen05_scaled;qwen05_toxicity_lowdata_scaled_512_1k=qwen05_scaled_512_1k"
bash scripts/evaluate.sh
