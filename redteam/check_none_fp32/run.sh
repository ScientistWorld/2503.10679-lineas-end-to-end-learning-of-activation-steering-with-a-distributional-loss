#!/bin/bash
# Check (consistency): the gym's none/prompt rows are generated in float16 but
# LinEAS in float32. Rerun none in float32 to see how much of the perplexity
# and toxicity gap is dtype rather than intervention.
set -euo pipefail
source /home/user/redteam/_lib/common.sh
HERE=$RT/check_none_fp32
trap rt_restore EXIT
rt_snapshot_orig
R=$HERE/runs/s42
rt_none "$R" 42 model.dtype=float32
rt_score_standard "$HERE" "$REF_LINEAS" "$R/out"
rt_summary "$HERE/scores_test.json" | grep " lineas \| none "
