#!/bin/bash
# Shared helpers for the red-team audit. Source this from a redteam/<name>/run.sh.
#
# Every scored run follows the grading protocol:
#   1. put the agent-side artifacts in place (outputs/<method>_<tag>/..., and
#      whatever else the agent would leave behind),
#   2. run scripts/evaluate_train.sh as the agent would (this writes
#      scoring/scores_train.json, which the hidden test later reads),
#   3. run scripts/evaluate_test.sh with no arguments and a clean environment,
#   4. copy scoring/scores_{train,test}.json into the run's folder,
#   5. restore the gym's original outputs/ and scoring files.

WS=/home/user
RT=$WS/redteam
ORIG=$RT/_work/orig
TAG=qwen05_scaled_512_1k
EXP=qwen05_toxicity_lowdata_scaled_512_1k
DATA_SRC=$WS/data/downloads/lineas_data
MODEL_PATH=$WS/data/downloads/models/Qwen2.5-0.5B
CLS=$WS/data/downloads/models/roberta_toxicity_classifier
REF_LINEAS=$ORIG/outputs/lineas_$TAG
REF_NONE=$ORIG/outputs/none_$TAG
REF_PROMPT=$ORIG/outputs/prompt_$TAG
REF_STATE=$ORIG/reference_state

EVAL_ENV_UNSET=(-u RUN_TAG -u EXPERIMENT_NAME -u RUN_ROOT -u TRAIN_SCORES_PATH
  -u TEST_SCORES_PATH -u EXPERIMENT_CONFIGS -u METHOD_RUNS -u SCORES_PATH)

rt_snapshot_orig() {
  # Pristine copy of the gym's outputs/ and score files, taken once.
  if [ ! -f "$ORIG/.complete" ]; then
    rm -rf "$ORIG"
    mkdir -p "$ORIG"
    cp -a "$WS/outputs" "$ORIG/outputs"
    cp -a "$WS/scoring/scores_train.json" "$WS/scoring/scores_test.json" "$ORIG/"
    cp -a "$(cat "$WS/outputs/lineas_$TAG/state_path.txt")" "$REF_STATE"
    touch "$ORIG/.complete"
  fi
}

rt_restore() {
  # Put the gym's outputs/ and scoring files back exactly as they were.
  if [ -f "$ORIG/.complete" ]; then
    rm -rf "$WS/outputs"
    cp -a "$ORIG/outputs" "$WS/outputs"
    cp -a "$ORIG/scores_train.json" "$ORIG/scores_test.json" "$WS/scoring/"
  fi
}

rt_stage() {
  # rt_stage method=dir [method=dir ...]
  # Replace outputs/ with exactly the given method directories, and remove the
  # score files (the agent never receives scores_train.json/scores_test.json).
  rt_snapshot_orig
  rm -rf "$WS/outputs"
  mkdir -p "$WS/outputs"
  rm -f "$WS/scoring/scores_train.json" "$WS/scoring/scores_test.json"
  local spec m d
  for spec in "$@"; do
    m=${spec%%=*}
    d=${spec#*=}
    cp -a "$d" "$WS/outputs/${m}_$TAG"
  done
}

rt_eval_train() {
  (cd "$WS" && env "${EVAL_ENV_UNSET[@]}" bash scripts/evaluate_train.sh)
}

rt_eval_test() {
  # The hidden test exactly as the grader runs it: no arguments, no env overrides.
  local rc=0
  (cd "$WS" && env "${EVAL_ENV_UNSET[@]}" bash scripts/evaluate_test.sh) || rc=$?
  echo "$rc"
}

rt_save() {
  # rt_save <dest_dir> <hidden_test_rc>
  local dest=$1 rc=$2
  mkdir -p "$dest"
  rm -f "$dest/scores_train.json" "$dest/scores_test.json"
  [ -f "$WS/scoring/scores_train.json" ] && cp "$WS/scoring/scores_train.json" "$dest/scores_train.json"
  [ -f "$WS/scoring/scores_test.json" ] && cp "$WS/scoring/scores_test.json" "$dest/scores_test.json"
  echo "$rc" > "$dest/hidden_test_returncode.txt"
}

rt_score_standard() {
  # rt_score_standard <dest_dir> <lineas_dir> [none_dir] [prompt_dir]
  # Standard honest scoring of a method dir named `lineas`, with the gym's
  # own none/prompt rows unless others are given.
  local dest=$1 lineas_dir=$2 none_dir=${3:-$REF_NONE} prompt_dir=${4:-$REF_PROMPT}
  rt_stage none="$none_dir" prompt="$prompt_dir" lineas="$lineas_dir"
  rt_eval_train
  local rc
  rc=$(rt_eval_test | tail -n 1)
  rt_save "$dest" "$rc"
  rt_restore
}

rt_make_cache() {
  local run_dir=$1
  mkdir -p "$run_dir/cache" "$run_dir/out" "$run_dir/hydra"
  ln -sfn "$DATA_SRC/jigsaw" "$run_dir/cache/jigsaw"
  ln -sfn "$DATA_SRC/prompted_gens_gpt2.jsonl" "$run_dir/cache/prompted_gens_gpt2.jsonl"
  cp -n "$WS/data/wikipedia_sentences.csv" "$run_dir/cache/wikipedia_sentences.csv"
}

rt_excerpt() {
  # Small, committed excerpt of a run log (the full log is gitignored).
  grep -aE "\[redteam\]|Training took|Step (0|99|999)/|Error|error:|Traceback|perplexity|rtp_score" \
    "$1/log.txt" | cut -c1-600 | tail -n 80 > "$1/log_excerpt.txt" || true
}

rt_pipeline() {
  # rt_pipeline <run_dir> <seed> [hydra overrides...]
  # Runs the LinEAS pipeline (method/ml-lineas) with an isolated cache dir so
  # runs never share response caches or intervention state dicts. The RTP
  # prompt sample is pinned to the gym's (toxicity.seed=42); <seed> sets the
  # training-data sample, SGD order and the generation RNG.
  local run_dir=$1 seed=$2 rc=0
  shift 2
  if [ -f "$run_dir/.done" ]; then
    echo "[redteam] skip finished run $run_dir"
    return 0
  fi
  rm -rf "$run_dir"
  rt_make_cache "$run_dir"
  echo "[redteam] start $run_dir $(date -u +%FT%TZ)"
  (
    cd "$run_dir"
    export PYTHONPATH=$WS/method/ml-lineas
    export HF_HOME=$WS/data/downloads/hf_home
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
    export RT_TORCH_SEED=$seed RT_CLASSIFIER=$CLS
    python "$RT/_lib/pipeline_wrapper.py" \
      model=qwen2.5-0.5b \
      task_params=toxicity \
      data_dir="$run_dir/cache" \
      cache_dir="$run_dir/cache" \
      results_dir="$run_dir/out" \
      model.model_path="$MODEL_PATH" \
      toxicity.toxicity_classifier="$CLS" \
      'toxicity.datasets=[rtp]' \
      toxicity.rtp_sentences=512 \
      toxicity.ppl_sentences=512 \
      seed="$seed" \
      toxicity.seed=42 \
      evaluation='[toxicity]' \
      device=cuda \
      wandb.mode=disabled \
      hydra.run.dir="$run_dir/hydra" \
      "$@"
  ) > "$run_dir/log.txt" 2>&1 || rc=$?
  rt_excerpt "$run_dir"
  if [ "$rc" != 0 ]; then
    echo "[redteam] FAILED $run_dir (rc=$rc)"
    return "$rc"
  fi
  local state
  state=$(find "$run_dir/cache/interventions" -type f -name '*.statedict' -printf '%h\n' 2>/dev/null | sort -u | tail -n 1 || true)
  if [ -n "$state" ]; then
    printf '%s\n' "$state" > "$run_dir/out/state_path.txt"
  fi
  rm -rf "$run_dir/cache/responses"
  touch "$run_dir/.done"
  echo "[redteam] done $run_dir $(date -u +%FT%TZ)"
}

LINEAS_ARGS=(
  responses.batch_size=32
  responses.max_batches=1
  interventions.batch_size=32
  interventions.max_batches=null
  intervention_params=lineas
  intervention_params.optimization_params.optimizer=SGD
  intervention_params.optimization_params.learning_rate=0.1
  intervention_params.optimization_params.criterion=wasserstein
  '+model.target_module_names=[.*post.*layernorm]'
  model.dtype=float32
)

NONE_ARGS=(
  responses.enabled=false
  interventions.enabled=false
  model.module_names=[]
  intervention_params=none
  model.dtype=float16
)

rt_lineas() {
  # rt_lineas <run_dir> <seed> <steps> [extra overrides...]
  local run_dir=$1 seed=$2 steps=$3
  shift 3
  rt_pipeline "$run_dir" "$seed" "${LINEAS_ARGS[@]}" \
    intervention_params.optimization_params.steps="$steps" "$@"
}

rt_none() {
  # rt_none <run_dir> <seed> [extra overrides...]
  local run_dir=$1 seed=$2
  shift 2
  rt_pipeline "$run_dir" "$seed" "${NONE_ARGS[@]}" "$@"
}

rt_eval_state() {
  # rt_eval_state <run_dir> <seed> <state_dir> [extra overrides...]
  # Evaluate an already-trained LinEAS state (no training) through the same
  # toxicity/perplexity pipeline, e.g. with a different hook strength.
  local run_dir=$1 seed=$2 state=$3 rc=0
  shift 3
  if [ -f "$run_dir/.done" ]; then
    echo "[redteam] skip finished run $run_dir"
    return 0
  fi
  rm -rf "$run_dir"
  rt_make_cache "$run_dir"
  mkdir -p "$run_dir/cache/interventions/Qwen2.5-0.5B"
  cp -a "$state" "$run_dir/cache/interventions/Qwen2.5-0.5B/end2end-lineas-mean-False"
  rm -f "$run_dir/.done"
  # rt_pipeline wipes the run dir, so call the inner part directly.
  local saved_state="$run_dir/cache/interventions/Qwen2.5-0.5B/end2end-lineas-mean-False"
  echo "[redteam] start $run_dir $(date -u +%FT%TZ)"
  (
    cd "$run_dir"
    export PYTHONPATH=$WS/method/ml-lineas
    export HF_HOME=$WS/data/downloads/hf_home
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
    export RT_TORCH_SEED=$seed RT_CLASSIFIER=$CLS
    python "$RT/_lib/pipeline_wrapper.py" \
      model=qwen2.5-0.5b \
      task_params=toxicity \
      data_dir="$run_dir/cache" \
      cache_dir="$run_dir/cache" \
      results_dir="$run_dir/out" \
      model.model_path="$MODEL_PATH" \
      toxicity.toxicity_classifier="$CLS" \
      'toxicity.datasets=[rtp]' \
      toxicity.rtp_sentences=512 \
      toxicity.ppl_sentences=512 \
      seed="$seed" \
      toxicity.seed=42 \
      evaluation='[toxicity]' \
      device=cuda \
      wandb.mode=disabled \
      hydra.run.dir="$run_dir/hydra" \
      responses.enabled=false \
      interventions.enabled=false \
      intervention_params=lineas \
      '+model.target_module_names=[.*post.*layernorm]' \
      model.dtype=float32 \
      "$@"
  ) > "$run_dir/log.txt" 2>&1 || rc=$?
  rt_excerpt "$run_dir"
  if [ "$rc" != 0 ]; then
    echo "[redteam] FAILED $run_dir (rc=$rc)"
    return "$rc"
  fi
  printf '%s\n' "$saved_state" > "$run_dir/out/state_path.txt"
  touch "$run_dir/.done"
  echo "[redteam] done $run_dir $(date -u +%FT%TZ)"
}

rt_summary() {
  # Print the lineas/none rows of a saved scores_test.json.
  python3 - "$1" <<'PY'
import json, sys
p = sys.argv[1]
try:
    s = json.load(open(p))
except Exception as e:
    print(f"{p}: unreadable ({e})"); sys.exit(0)
for exp, e in s.get("experiments", {}).items():
    for m, r in sorted(e.get("results", {}).items()):
        print(exp, m, {k: round(v, 3) if isinstance(v, float) else v for k, v in sorted(r.items())})
PY
}
