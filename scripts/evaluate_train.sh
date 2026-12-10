#!/bin/bash
# Development scores: score every method directory under outputs/ on the
# visible development inputs (eval/train/data) with the same protocol as the
# hidden test. No arguments. Writes scoring/scores_train.json. Needs one GPU.
set -euo pipefail
cd /home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python eval/train/evaluate.py
