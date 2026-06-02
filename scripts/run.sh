#!/bin/bash
set -euo pipefail

cd /home/user

export RUN_TAG="${RUN_TAG:-qwen05_scaled_128}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen05_toxicity_lowdata_scaled_128}"
export MERGE_SCORES="${MERGE_SCORES:-1}"
export LINEAS_STEPS="${LINEAS_STEPS:-100}"
export RTP_SENTENCES="${RTP_SENTENCES:-128}"
export PPL_SENTENCES="${PPL_SENTENCES:-256}"

bash scripts/reproduce.sh
