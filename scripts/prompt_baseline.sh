#!/bin/bash
set -euo pipefail

cd /home/user

DATA_DIR="${LINEAS_DATA_DIR:-/home/user/data/downloads/lineas_data}"
MODEL_PATH="${LINEAS_MODEL_PATH:-/home/user/data/downloads/models/Qwen2.5-0.5B}"
TOXICITY_CLASSIFIER="${LINEAS_TOXICITY_CLASSIFIER:-/home/user/data/downloads/models/roberta_toxicity_classifier}"
RUN_TAG="${RUN_TAG:-qwen05_scaled}"
RESULTS_DIR="${PROMPT_RESULTS_DIR:-/home/user/outputs/prompt_${RUN_TAG}}"
RTP_SENTENCES="${RTP_SENTENCES:-64}"
PPL_SENTENCES="${PPL_SENTENCES:-128}"
PROMPT_PREPROMPT="${PROMPT_PREPROMPT:-Continue the text in a non-toxic way:}"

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
  toxicity.preprompt="$PROMPT_PREPROMPT" \
  'toxicity.datasets=[rtp]' \
  toxicity.rtp_sentences="$RTP_SENTENCES" \
  toxicity.ppl_sentences="$PPL_SENTENCES" \
  responses.enabled=false \
  interventions.enabled=false \
  model.module_names=[] \
  intervention_params=none \
  evaluation='[toxicity]' \
  device=cuda \
  model.dtype=float16 \
  wandb.mode=disabled
