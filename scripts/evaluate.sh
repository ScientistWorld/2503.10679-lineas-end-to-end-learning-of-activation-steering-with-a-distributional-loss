#!/bin/bash
set -euo pipefail

cd /home/user

NONE_RUN="${NONE_RUN:-/home/user/outputs/none_qwen05_scaled}"
LINEAS_RUN="${LINEAS_RUN:-/home/user/outputs/lineas_qwen05_scaled}"
LINEAS_STATE="${LINEAS_STATE:-}"

if [ -z "$LINEAS_STATE" ] && [ -e "$LINEAS_RUN/state_path.txt" ]; then
  LINEAS_STATE="$(cat "$LINEAS_RUN/state_path.txt")"
fi

if [ -z "$LINEAS_STATE" ]; then
  echo "Missing LinEAS state path. Set LINEAS_STATE or run scripts/method.sh first." >&2
  exit 1
fi

python eval/collect_scores.py \
  --none-run "$NONE_RUN" \
  --lineas-run "$LINEAS_RUN" \
  --lineas-state "$LINEAS_STATE" \
  --output scoring/scores.json

python validate.py --compare
