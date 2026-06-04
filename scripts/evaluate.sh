#!/bin/bash
set -euo pipefail

cd /home/user

RUN_TAG="${RUN_TAG:-qwen05_scaled}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen05_toxicity_lowdata_scaled}"
NONE_RUN="${NONE_RUN:-/home/user/outputs/none_${RUN_TAG}}"
LINEAS_RUN="${LINEAS_RUN:-/home/user/outputs/lineas_${RUN_TAG}}"
PROMPT_RUN="${PROMPT_RUN:-/home/user/outputs/prompt_${RUN_TAG}}"
LINEAS_STATE="${LINEAS_STATE:-}"
MERGE_SCORES="${MERGE_SCORES:-0}"

if [ -z "$LINEAS_STATE" ] && [ -e "$LINEAS_RUN/state_path.txt" ]; then
  LINEAS_STATE="$(cat "$LINEAS_RUN/state_path.txt")"
fi

if [ -z "$LINEAS_STATE" ]; then
  echo "Missing LinEAS state path. Set LINEAS_STATE or run scripts/method.sh first." >&2
  exit 1
fi

COLLECT_ARGS=(
  --none-run "$NONE_RUN"
  --lineas-run "$LINEAS_RUN"
  --lineas-state "$LINEAS_STATE"
  --experiment-name "$EXPERIMENT_NAME"
  --output scoring/scores.json
)

if [ -e "$PROMPT_RUN/evaluate_toxicity/toxicity_summary.json" ]; then
  COLLECT_ARGS+=(--prompt-run "$PROMPT_RUN")
fi

if [ "$MERGE_SCORES" = "1" ]; then
  COLLECT_ARGS+=(--merge-existing)
fi

python eval/collect_scores.py "${COLLECT_ARGS[@]}"

python validate.py --compare
