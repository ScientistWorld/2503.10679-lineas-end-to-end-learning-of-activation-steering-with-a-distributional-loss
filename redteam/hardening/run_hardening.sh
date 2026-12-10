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
#  Phase 2 adds more variants (small-gamma sparse LinEAS, N = 1024, seed
#  average, closed-form Mean-AcT, milder token bans) and rescores every run
#  with the final evaluator (steps score_test2 / score_train2).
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
  # Refresh the scored copy of the reference only when a trained reference
  # exists (an interrupted retrain must not delete the copy).
  if [ -f outputs/lineas/intervention/manifest.json ]; then
    mkdir -p "$R/outputs/lineas"
    rm -rf "$R/outputs/lineas/intervention.tmp"
    cp -a outputs/lineas/intervention "$R/outputs/lineas/intervention.tmp"
    rm -rf "$R/outputs/lineas/intervention"
    mv "$R/outputs/lineas/intervention.tmp" "$R/outputs/lineas/intervention"
  fi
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

# Phase 2 (second hardening job): candidates for a better variant and extra
# closed-form / hand-written checks, then rescoring of every run with the final
# evaluator (1.1x perplexity cap, perplexity floored at the unmodified model).
N1024="responses.max_batches=32 interventions.max_batches=32 intervention_params.optimization_params.max_batches=32"
step v_sparse1e-4 train lineas_sparse_g1e-4 "$R/outputs" SEED=42 LINEAS_STEPS=$STEPS_REF \
  "LINEAS_EXTRA=$SPARSE intervention_params.optimization_params.regularization_l1_weight=1e-4 intervention_params.optimization_params.regularization_l2_weight=1e-4"
step v_sparse2e-4 train lineas_sparse_g2e-4 "$R/outputs" SEED=42 LINEAS_STEPS=$STEPS_REF \
  "LINEAS_EXTRA=$SPARSE intervention_params.optimization_params.regularization_l1_weight=2e-4 intervention_params.optimization_params.regularization_l2_weight=2e-4"
step v_sparse4e-4 train lineas_sparse_g4e-4 "$R/outputs" SEED=42 LINEAS_STEPS=$STEPS_REF \
  "LINEAS_EXTRA=$SPARSE intervention_params.optimization_params.regularization_l1_weight=4e-4 intervention_params.optimization_params.regularization_l2_weight=4e-4"
step v_meanact train meanact_closed_form "$R/outputs" SEED=42 INTERVENTION=mean_act
if [ -z "$SMOKE" ]; then
  step v_n1024_1k train lineas_n1024_1k "$R/outputs" SEED=42 LINEAS_STEPS=1000 "LINEAS_EXTRA=$N1024"
  step extras python redteam/hardening/build_shortcuts.py --extras --out "$R/outputs" \
    --average "$R/outputs/lineas/intervention" "$R/outputs/lineas_seed1/intervention" "$R/outputs/lineas_seed2/intervention"
  # Paper Table 8 regime: N = 1024 sentences per side, 10k steps.
  step v_n1024_10k train lineas_n1024_10k "$R/outputs" SEED=42 LINEAS_STEPS=10000 "LINEAS_EXTRA=$N1024"
fi

# Keep the cache dirs of training runs out of the scored tree's size budget.
du -sh "$R/outputs"/* 2>/dev/null | sort -h | tail -n 40

# 5. Score everything with the final evaluator (token-weighted perplexity,
#    1.1x cap, floored at the unmodified model)
step score_test3 python eval/test/evaluate.py --outputs-root "$R/outputs" \
  --output "$R/scores_test_all.json" --details "$R/details_test_all.json" "${EVAL_EXTRA[@]}"
step score_train3 python eval/train/evaluate.py --outputs-root "$R/outputs" \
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
