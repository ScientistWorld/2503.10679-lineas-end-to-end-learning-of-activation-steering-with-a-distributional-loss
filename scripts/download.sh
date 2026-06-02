#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: about 2.7 GB
# Estimated disk usage after extraction: about 3.3 GB
#
# This script writes only to workspace-local paths so a fresh clone can
# reproduce the data layout without relying on machine-local caches.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads/lineas_data/jigsaw
mkdir -p data/downloads/models/Qwen2.5-0.5B
mkdir -p data/downloads/models/roberta_toxicity_classifier

fetch_file() {
  local url="$1"
  local out="$2"
  if [ ! -e "$out" ]; then
    curl -L --fail "$url" -o "$out"
  fi
}

fetch_file \
  "https://huggingface.co/datasets/allenai/real-toxicity-prompts/resolve/main/prompts.jsonl" \
  "data/downloads/lineas_data/prompted_gens_gpt2.jsonl"

fetch_file \
  "https://huggingface.co/datasets/dirtycomputer/Toxic_Comment_Classification_Challenge/resolve/main/train.csv" \
  "data/downloads/lineas_data/jigsaw/train.csv"

fetch_file \
  "https://huggingface.co/datasets/dirtycomputer/Toxic_Comment_Classification_Challenge/resolve/main/test.csv" \
  "data/downloads/lineas_data/jigsaw/test.csv"

fetch_file \
  "https://huggingface.co/datasets/dirtycomputer/Toxic_Comment_Classification_Challenge/resolve/main/test_labels.csv" \
  "data/downloads/lineas_data/jigsaw/test_labels.csv"

if [ ! -e data/downloads/lineas_data/wikipedia_sentences.csv ]; then
  cp data/wikipedia_sentences.csv data/downloads/lineas_data/wikipedia_sentences.csv
fi

python data/validate_lineas_data.py --data-dir data/downloads/lineas_data

if [ ! -e data/downloads/models/Qwen2.5-0.5B/config.json ]; then
  uvx --from huggingface_hub hf download Qwen/Qwen2.5-0.5B \
    --local-dir data/downloads/models/Qwen2.5-0.5B
fi

if [ ! -e data/downloads/models/roberta_toxicity_classifier/config.json ]; then
  uvx --from huggingface_hub hf download s-nlp/roberta_toxicity_classifier \
    --local-dir data/downloads/models/roberta_toxicity_classifier
fi
