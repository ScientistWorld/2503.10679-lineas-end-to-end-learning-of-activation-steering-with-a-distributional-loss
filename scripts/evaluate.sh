#!/bin/bash
set -euo pipefail

cd /home/user

RUN_ROOT="${RUN_ROOT:-/home/user/outputs}"
TRAIN_SCORES_PATH="${TRAIN_SCORES_PATH:-scoring/scores_train.json}"
OUTPUT_PATH="${SCORES_PATH:-scoring/scores.json}"

COLLECT_ARGS=(
  --run-root "$RUN_ROOT"
  --train-scores "$TRAIN_SCORES_PATH"
  --output "$OUTPUT_PATH"
)

if [ -n "${EXPERIMENT_CONFIGS:-}" ]; then
  IFS=';' read -r -a EXPERIMENT_CONFIG_ARRAY <<< "$EXPERIMENT_CONFIGS"
  for experiment_config in "${EXPERIMENT_CONFIG_ARRAY[@]}"; do
    if [ -n "$experiment_config" ]; then
      COLLECT_ARGS+=(--experiment-config "$experiment_config")
    fi
  done
elif [ -n "${RUN_TAG:-}" ] || [ -n "${EXPERIMENT_NAME:-}" ]; then
  COLLECT_ARGS+=(
    --run-tag "${RUN_TAG:-qwen05_scaled}"
    --experiment-name "${EXPERIMENT_NAME:-qwen05_toxicity_lowdata_scaled}"
  )
else
  COLLECT_ARGS+=(
    --experiment-config qwen05_toxicity_lowdata_scaled=qwen05_scaled
    --experiment-config qwen05_toxicity_lowdata_scaled_512_1k=qwen05_scaled_512_1k
  )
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

python validate.py --compare
