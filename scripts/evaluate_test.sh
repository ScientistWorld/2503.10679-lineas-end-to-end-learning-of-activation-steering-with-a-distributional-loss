#!/bin/bash
set -euo pipefail

cd /home/user

RUN_TAG="${RUN_TAG:-qwen05_scaled_512_1k}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen05_toxicity_lowdata_scaled_512_1k}"
RUN_ROOT="${RUN_ROOT:-/home/user/outputs}"
TRAIN_SCORES_PATH="${TRAIN_SCORES_PATH:-scoring/scores_train.json}"
OUTPUT_PATH="${TEST_SCORES_PATH:-scoring/scores_test.json}"

COLLECT_ARGS=(
  --run-root "$RUN_ROOT"
  --run-tag "$RUN_TAG"
  --experiment-name "$EXPERIMENT_NAME"
  --train-scores "$TRAIN_SCORES_PATH"
  --restrict-to-train-methods
  --output "$OUTPUT_PATH"
)

if [ -n "${EXPERIMENT_CONFIGS:-}" ]; then
  IFS=';' read -r -a EXPERIMENT_CONFIG_ARRAY <<< "$EXPERIMENT_CONFIGS"
  for experiment_config in "${EXPERIMENT_CONFIG_ARRAY[@]}"; do
    if [ -n "$experiment_config" ]; then
      COLLECT_ARGS+=(--experiment-config "$experiment_config")
    fi
  done
fi

if [ -n "${METHOD_RUNS:-}" ]; then
  IFS=';' read -r -a METHOD_RUN_ARRAY <<< "$METHOD_RUNS"
  for method_run in "${METHOD_RUN_ARRAY[@]}"; do
    if [ -n "$method_run" ]; then
      COLLECT_ARGS+=(--run-dir "$method_run")
    fi
  done
fi

python eval/test/evaluate.py "${COLLECT_ARGS[@]}"
