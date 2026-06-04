#!/bin/bash
set -euo pipefail

cd /home/user

export RUN_TAG="${RUN_TAG:-qwen05_scaled_512_1k}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen05_toxicity_lowdata_scaled_512_1k}"
export EXPERIMENT_CONFIGS="${EXPERIMENT_CONFIGS:-qwen05_toxicity_lowdata_scaled=qwen05_scaled;qwen05_toxicity_lowdata_scaled_512_1k=qwen05_scaled_512_1k}"

bash scripts/evaluate_train.sh /home/user/checkpoints
bash scripts/evaluate_test.sh /home/user/checkpoints
