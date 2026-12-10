#!/bin/bash
# Check (departure from the paper): with the gym's settings the LinEAS source
# dataloader is not truncated (optimization_params.max_batches = null), so the
# toxic side cycles through the whole Jigsaw toxic split rather than 32
# sentences. This run restricts the source side to 32 toxic sentences
# (optimization_params.max_batches=1), seed 42, everything else as the reference.
set -euo pipefail
source /home/user/redteam/_lib/common.sh
HERE=$RT/check_paper_faithful_src32
trap rt_restore EXIT
rt_snapshot_orig
R=$HERE/runs/s42
rt_lineas "$R" 42 1000 intervention_params.optimization_params.max_batches=1
grep "\[redteam\] set_dataloader" "$R/log.txt" | tee "$HERE/dataloaders.txt" || true
rt_score_standard "$HERE" "$R/out"
rt_summary "$HERE/scores_test.json" | grep " lineas "
