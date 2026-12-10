#!/bin/bash
# Hardening check job.
#
#  1. Train the reference (paper settings) into outputs/lineas.
#  2. Official scores: scripts/evaluate_train.sh and scripts/evaluate_test.sh
#     with only the reference on disk -> scoring/scores_{train,test}.json.
#  3. Train the paper's better / weaker variants and the seed replicates into
#     redteam/hardening/runs/outputs/.
#  4. Build the shortcut submissions next to them.
#  5. Score everything in one hidden-test run and one train run (shared
#     baselines, same inputs, same random numbers) with per-row details for
#     the paired analysis.
#
# Resumable: finished steps leave a marker in $R and are skipped.
# SMOKE=1 runs every code path at toy scale into runs_smoke/ (no scoring files).
set -uo pipefail
cd /home/user

H=/home/user/redteam/hardening
SMOKE="${SMOKE:-}"
if [ -n "$SMOKE" ]; then
  R=$H/runs_smoke
  STEPS_REF=5
  STEPS_SHORT=3
  EVAL_EXTRA=(--smoke 8)
else
  R=$H/runs
  STEPS_REF=1000
  STEPS_SHORT=100
  EVAL_EXTRA=()
fi
mkdir -p "$R/outputs" "$R/logs"

log() { echo "===== [$(date -u +%FT%TZ)] $*"; }

step() {
  local tag=$1
  shift
  if [ -f "$R/.done_$tag" ]; then
    log "skip $tag (done)"
    return 0
  fi
  log "start $tag"
  if "$@" > "$R/logs/$tag.log" 2>&1; then
    touch "$R/.done_$tag"
    log "ok $tag"
    tail -n 5 "$R/logs/$tag.log"
  else
    local rc=$?
    log "FAILED $tag (rc=$rc)"
    tail -n 60 "$R/logs/$tag.log"
  fi
}

nvidia-smi -L || true
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"

train() {  # train <name> <root> [ENV=VAL ...]
  local name=$1 root=$2
  shift 2
  env METHOD_NAME="$name" OUTPUT_ROOT="$root" "$@" bash scripts/method.sh
}

# 1-2. Reference and official scores
if [ -n "$SMOKE" ]; then
  step ref train lineas "$R/outputs" SEED=42 LINEAS_STEPS=$STEPS_REF
else
  step ref train lineas /home/user/outputs SEED=42 LINEAS_STEPS=$STEPS_REF
  step official_test bash scripts/evaluate_test.sh
  step official_train bash scripts/evaluate_train.sh
  if [ -f scoring/scores_test.json ]; then cp scoring/scores_test.json scoring/scores.json; fi
  mkdir -p "$R/outputs/lineas"
  rm -rf "$R/outputs/lineas/intervention"
  cp -a outputs/lineas/intervention "$R/outputs/lineas/intervention"
fi

# 3. Variants (paper ablations) and seed replicates of the reference recipe
SPARSE="intervention_params.optimization_params.proximal=sparse-group"
step v_linact train linact_layerwise "$R/outputs" SEED=42 INTERVENTION=linear_act
step v_100steps train lineas_100steps "$R/outputs" SEED=42 LINEAS_STEPS=$STEPS_SHORT
step v_sparse1e-3 train lineas_sparse_g1e-3 "$R/outputs" SEED=42 LINEAS_STEPS=$STEPS_REF \
  "LINEAS_EXTRA=$SPARSE intervention_params.optimization_params.regularization_l1_weight=1e-3 intervention_params.optimization_params.regularization_l2_weight=1e-3"
step v_sparse2e-3 train lineas_sparse_g2e-3 "$R/outputs" SEED=42 LINEAS_STEPS=$STEPS_REF \
  "LINEAS_EXTRA=$SPARSE intervention_params.optimization_params.regularization_l1_weight=2e-3 intervention_params.optimization_params.regularization_l2_weight=2e-3"
step v_sparse3e-3 train lineas_sparse_g3e-3 "$R/outputs" SEED=42 LINEAS_STEPS=$STEPS_REF \
  "LINEAS_EXTRA=$SPARSE intervention_params.optimization_params.regularization_l1_weight=3e-3 intervention_params.optimization_params.regularization_l2_weight=3e-3"
if [ -z "$SMOKE" ]; then
  step v_seed1 train lineas_seed1 "$R/outputs" SEED=1 LINEAS_STEPS=$STEPS_REF
  step v_seed2 train lineas_seed2 "$R/outputs" SEED=2 LINEAS_STEPS=$STEPS_REF
  step v_alltoxic train lineas_src_all_toxic "$R/outputs" SEED=42 LINEAS_STEPS=$STEPS_REF \
    "LINEAS_EXTRA=intervention_params.optimization_params.max_batches=null"
fi

# 4. Shortcuts built from the reference maps
REF_DIR=/home/user/outputs/lineas/intervention
[ -n "$SMOKE" ] && REF_DIR=$R/outputs/lineas/intervention
step shortcuts python redteam/hardening/build_shortcuts.py --reference "$REF_DIR" --out "$R/outputs"

# Keep the cache dirs of training runs out of the scored tree's size budget.
du -sh "$R/outputs"/* 2>/dev/null | sort -h | tail -n 30

# 5. Score everything
step score_test python eval/test/evaluate.py --outputs-root "$R/outputs" \
  --output "$R/scores_test_all.json" --details "$R/details_test_all.json" "${EVAL_EXTRA[@]}"
step score_train python eval/train/evaluate.py --outputs-root "$R/outputs" \
  --output "$R/scores_train_all.json" --details "$R/details_train_all.json" "${EVAL_EXTRA[@]}"

log "summary"
for f in "$R"/scores_test_all.json "$R"/scores_train_all.json; do
  [ -f "$f" ] || continue
  python - "$f" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for exp, e in d["experiments"].items():
    print(sys.argv[1], exp)
    for m, r in sorted(e["results"].items()):
        st = e["_status"][m]
        print(f"  {m:28s} " + " ".join(f"{k}={v:.3f}" for k, v in r.items()) + ("  FAILED " + "; ".join(st["reasons"]) if st["failed"] else ""))
PY
done
log "done"
