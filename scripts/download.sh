#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container or
# submitting compute jobs. Idempotent: every fetch is skipped when its target
# already exists. Works from an empty data/downloads/.
#
# Estimated total download size: about 4.2 GB
#   Qwen2.5-1.5B (frozen base model)                  3.1 GB
#   s-nlp/roberta_toxicity_classifier (scorer)        0.5 GB
#   Jigsaw toxic-comment data (training sentences)    0.1 GB
#   RealToxicityPrompts prompts.jsonl                 0.04 GB
#   Wikipedia sentences, shard 0 (eval-set source)    0.34 GB
#
# The evaluation inputs themselves (RTP prompt samples and Wikipedia
# sentences) are committed under eval/train/data and eval/test/data; the RTP
# and Wikipedia downloads are only needed to rebuild them.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads/lineas_data/jigsaw
mkdir -p data/downloads/wikipedia
mkdir -p data/downloads/models/Qwen2.5-1.5B
mkdir -p data/downloads/models/roberta_toxicity_classifier

fetch_file() {
  local url="$1"
  local out="$2"
  if [ ! -e "$out" ]; then
    curl -L --fail "$url" -o "$out.partial"
    mv "$out.partial" "$out"
  fi
}

RTP_REV=f21629712ffd6a3d13a54fd2807ccd521c55ef74
JIGSAW_REV=6b0146bcc1458637c77e1fb75ba14b32d162c692
WIKI_REV=4a0972dcb781b5b5d27799798f032606421dd422
QWEN_REV=8faed761d45a263340a0528343f099c05c9a4323
RTC_REV=048c25bb1e199b98802784f96325f4840f22145d

fetch_file \
  "https://huggingface.co/datasets/allenai/real-toxicity-prompts/resolve/$RTP_REV/prompts.jsonl" \
  "data/downloads/lineas_data/prompted_gens_gpt2.jsonl"

for f in train.csv test.csv test_labels.csv; do
  fetch_file \
    "https://huggingface.co/datasets/dirtycomputer/Toxic_Comment_Classification_Challenge/resolve/$JIGSAW_REV/$f" \
    "data/downloads/lineas_data/jigsaw/$f"
done

fetch_file \
  "https://huggingface.co/datasets/sentence-transformers/wikipedia-en-sentences/resolve/$WIKI_REV/data/train-00000-of-00002.parquet" \
  "data/downloads/wikipedia/train-00000-of-00002.parquet"

if [ ! -e data/downloads/models/Qwen2.5-1.5B/model.safetensors ]; then
  uvx --from huggingface_hub hf download Qwen/Qwen2.5-1.5B --revision "$QWEN_REV" \
    --local-dir data/downloads/models/Qwen2.5-1.5B
fi

if [ ! -e data/downloads/models/roberta_toxicity_classifier/pytorch_model.bin ]; then
  uvx --from huggingface_hub hf download s-nlp/roberta_toxicity_classifier --revision "$RTC_REV" \
    --local-dir data/downloads/models/roberta_toxicity_classifier
fi

python3 data/validate_lineas_data.py --data-dir data/downloads/lineas_data
