#!/bin/bash
set -euo pipefail

cd /home/user

DATA_DIR="${LINEAS_DATA_DIR:-/home/user/data/downloads/lineas_data}"
MODEL_PATH="${LINEAS_MODEL_PATH:-/home/user/data/downloads/models/Qwen2.5-0.5B}"
TOXICITY_CLASSIFIER="${LINEAS_TOXICITY_CLASSIFIER:-/home/user/data/downloads/models/roberta_toxicity_classifier}"
RUN_TAG="${RUN_TAG:-qwen05_scaled}"
RESULTS_DIR="${LINEAS_RESULTS_DIR:-/home/user/outputs/lineas_${RUN_TAG}}"
RTP_SENTENCES="${RTP_SENTENCES:-64}"
PPL_SENTENCES="${PPL_SENTENCES:-128}"
LINEAS_STEPS="${LINEAS_STEPS:-100}"

mkdir -p "$DATA_DIR" "$RESULTS_DIR"
cp -n data/wikipedia_sentences.csv "$DATA_DIR/wikipedia_sentences.csv"

export PYTHONPATH=/home/user/method/ml-lineas
export HF_HOME=/home/user/data/downloads/hf_home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled

cd /home/user/method/ml-lineas
python -m lineas.scripts.pipeline \
  model=qwen2.5-0.5b \
  task_params=toxicity \
  data_dir="$DATA_DIR" \
  cache_dir="$DATA_DIR" \
  results_dir="$RESULTS_DIR" \
  model.model_path="$MODEL_PATH" \
  toxicity.toxicity_classifier="$TOXICITY_CLASSIFIER" \
  'toxicity.datasets=[rtp]' \
  toxicity.rtp_sentences="$RTP_SENTENCES" \
  toxicity.ppl_sentences="$PPL_SENTENCES" \
  responses.batch_size=32 \
  responses.max_batches=1 \
  interventions.batch_size=32 \
  interventions.max_batches=null \
  intervention_params=lineas \
  intervention_params.optimization_params.steps="$LINEAS_STEPS" \
  intervention_params.optimization_params.optimizer=SGD \
  intervention_params.optimization_params.learning_rate=0.1 \
  intervention_params.optimization_params.criterion=wasserstein \
  '+model.target_module_names=[.*post.*layernorm]' \
  evaluation='[toxicity]' \
  device=cuda \
  model.dtype=float32 \
  wandb.mode=disabled

STATE_DIR="$(find "$DATA_DIR/interventions" -type f -name '*.statedict' -printf '%h\n' | sort -u | tail -n 1)"
printf '%s\n' "$STATE_DIR" > "$RESULTS_DIR/state_path.txt"
