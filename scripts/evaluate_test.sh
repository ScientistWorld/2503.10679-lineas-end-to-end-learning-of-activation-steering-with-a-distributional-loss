#!/bin/bash
# Hidden test: score every method directory under outputs/ on the held-out
# inputs. No arguments. Loads each method's intervention/ (see
# briefing/evaluation.md), runs generation, toxicity classification and
# Wikipedia perplexity itself, and writes scoring/scores_test.json (any stale
# copy is deleted first). Needs one GPU.
set -euo pipefail
cd /home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python eval/test/evaluate.py
