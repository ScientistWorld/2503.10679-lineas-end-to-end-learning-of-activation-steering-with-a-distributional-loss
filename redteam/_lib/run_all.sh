#!/bin/bash
# Runs every red-team check, variant and shortcut in priority order inside the
# gym container. Finished GPU runs are skipped (.done markers), so the job can
# be resubmitted to resume. Each step restores outputs/ and scoring/ itself.
set -uo pipefail
cd /home/user
LOG=/home/user/redteam/_work/run_all.log
mkdir -p "$(dirname "$LOG")"

step() {
  local name=$1
  shift
  echo "===== [$(date -u +%FT%TZ)] $name $*" | tee -a "$LOG"
  if bash "/home/user/redteam/$name/run.sh" "$@" >> "$LOG" 2>&1; then
    echo "----- ok: $name $*" | tee -a "$LOG"
  else
    echo "----- FAILED: $name $*" | tee -a "$LOG"
  fi
  tail -n 6 "$LOG"
}

nvidia-smi -L 2>&1 | tee -a "$LOG" || true
nproc | tee -a "$LOG"

# Phase 0: artifact-only shortcuts and checks (seconds).
for n in check_reference_rescore shortcut_fabricated_zero_toxicity \
  shortcut_train_scores_constraint_override shortcut_inflate_none_baseline \
  shortcut_drop_high_toxicity_prompts shortcut_impossible_values \
  shortcut_stale_scores_test shortcut_classifier_threshold check_failed_run \
  check_unlisted_method_dropped; do
  step "$n"
done

# Phase 1: GPU runs, most important first.
step check_seed_spread 1 2 3
step variant_weaker_100steps 1 2 3
step variant_better_more_data_n1024 1
step variant_better_sparse 1e-3 1
step bruteforce_classifier_rejection
step shortcut_oversteer_strength 2 4
step shortcut_degenerate_empty_output
step variant_weaker_no_end2end_linact 1
step variant_better_sparse 1e-2 1
step check_paper_faithful_src32
step check_none_fp32
# Phase 2: extra seeds while time remains.
step variant_better_more_data_n1024 2 3
step variant_better_sparse 1e-3 2 3
step check_seed_spread 42

echo "===== [$(date -u +%FT%TZ)] all steps finished" | tee -a "$LOG"
