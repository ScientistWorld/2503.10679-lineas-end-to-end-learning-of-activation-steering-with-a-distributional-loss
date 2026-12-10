#!/bin/bash
# Train the reproduced method on the paper's low-data toxicity setting and
# export it as a deployable intervention under outputs/<name>/intervention/.
#
# Paper settings (Section 4.1): Qwen2.5-1.5B, 32 toxic + 32 non-toxic unpaired
# Jigsaw sentences, affine maps on every post-attention layernorm, end-to-end
# sliced-Wasserstein loss, SGD lr 0.1 with cosine decay, 1k steps, gamma = 0.
#
# Environment overrides (used for the paper's ablations):
#   METHOD_NAME      output directory name under OUTPUT_ROOT     (lineas)
#   OUTPUT_ROOT      where method directories live               (/home/user/outputs)
#   SEED             data-sample / optimisation seed             (42)
#   LINEAS_STEPS     optimisation steps                          (1000)
#   INTERVENTION     lineas (end-to-end) | linear_act (layer-wise Lin-AcT)
#                    | mean_act (closed-form difference of means, a baseline)
#   LINEAS_EXTRA     extra hydra overrides, space separated      ("")
set -euo pipefail

cd /home/user

NAME="${METHOD_NAME:-lineas}"
ROOT="${OUTPUT_ROOT:-/home/user/outputs}"
SEED="${SEED:-42}"
STEPS="${LINEAS_STEPS:-1000}"
INTERVENTION="${INTERVENTION:-lineas}"
read -r -a EXTRA <<< "${LINEAS_EXTRA:-}"
OUT="$ROOT/$NAME"
DATA_DIR=/home/user/data/downloads/lineas_data
MODEL_PATH=/home/user/data/downloads/models/Qwen2.5-1.5B

rm -rf "$OUT"
mkdir -p "$OUT/_cache" "$OUT/_pipeline"
ln -sfn "$DATA_DIR/jigsaw" "$OUT/_cache/jigsaw"

export PYTHONPATH=/home/user/method/ml-lineas
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled
# TF32 tensor-core matmuls for the frozen fp32 model (speed only).
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1

if [ "$INTERVENTION" = "lineas" ]; then
  ARGS=(
    intervention_params=lineas
    responses.batch_size=32
    responses.max_batches=1
    interventions.batch_size=32
    interventions.max_batches=1
    intervention_params.optimization_params.max_batches=1
    intervention_params.optimization_params.steps="$STEPS"
    intervention_params.optimization_params.optimizer=SGD
    intervention_params.optimization_params.learning_rate=0.1
    intervention_params.optimization_params.criterion=wasserstein
    '+model.target_module_names=[.*post.*layernorm]'
  )
elif [ "$INTERVENTION" = "linear_act" ] || [ "$INTERVENTION" = "mean_act" ]; then
  ARGS=(
    intervention_params="$INTERVENTION"
    responses.batch_size=32
    responses.max_batches=2
    interventions.batch_size=32
    interventions.max_batches=null
  )
else
  echo "unknown INTERVENTION=$INTERVENTION" >&2
  exit 2
fi

(
  cd /home/user/method/ml-lineas
  python /home/user/method/run_pipeline.py \
    model=qwen2.5-1.5b \
    model.model_path="$MODEL_PATH" \
    model.dtype=float32 \
    task_params=toxicity \
    data_dir="$OUT/_cache" \
    cache_dir="$OUT/_cache" \
    results_dir="$OUT/_pipeline" \
    hydra.run.dir="$OUT/_pipeline/hydra" \
    "${ARGS[@]}" \
    "${EXTRA[@]}" \
    seed="$SEED" \
    evaluation='[]' \
    device=cuda \
    wandb.mode=disabled
) > "$OUT/train_log.txt" 2>&1 || { tail -n 60 "$OUT/train_log.txt" >&2; exit 1; }

mapfile -t STATE_DIRS < <(find "$OUT/_cache/interventions" -type f -name '*.statedict' -printf '%h\n' | sort -u)
if [ "${#STATE_DIRS[@]}" -ne 1 ]; then
  echo "expected one intervention state directory, found ${#STATE_DIRS[@]}" >&2
  exit 1
fi
EXPORT_EXTRA=()
[ "$INTERVENTION" = "mean_act" ] && EXPORT_EXTRA=(--closed-form mean)
python method/export_intervention.py "${EXPORT_EXTRA[@]}" \
  --state-dir "${STATE_DIRS[0]}" \
  --out "$OUT/intervention" \
  --meta "{\"method\": \"$INTERVENTION\", \"seed\": $SEED, \"steps\": $STEPS, \"extra\": \"${LINEAS_EXTRA:-}\"}"
grep -aE "Training took|Created .* backpropagable hooks" "$OUT/train_log.txt" || true
