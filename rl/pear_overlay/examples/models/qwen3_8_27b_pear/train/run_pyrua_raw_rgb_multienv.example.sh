#!/usr/bin/env bash
# Modified by MidRobo Contributors (2026) from upstream PEAR training recipes
# (https://github.com/mit-han-lab/pear, Apache-2.0).
# Reference Multi-Env 100% Raw-RGB Online RL launch template using PEAR async VeOmni + vLLM:
#   - Local LIBERO-4 + LIBERO-90 (CPU Mesa EGL on rollout nodes)
#   - Optional remote HTTP simulator pool(s) via `RemoteHttpPyruaEnv`
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../../.." && pwd -P)
cd "$ROOT"

# ---- user-adjustable ----
WORK_DIR=${WORK_DIR:?the directory scripts/install.sh built}
GPU=${GPU:?gb300 | h100}
RUN=${RUN:?the run directory}
TRAINER_NNODES=${TRAINER_NNODES:?the machines started as trainer}
ROLLOUT_NNODES=${ROLLOUT_NNODES:?the machines started as rollout}
MODEL=${MODEL:?HF model path or repo id (e.g. perkzzzz/MidRobo)}
PYRUA_RGB_ROOT=${PYRUA_RGB_ROOT:-$ROOT/third_party/midrobo_rgb_runtime}
MODEL_FILE=${MODEL_FILE:-$ROOT/examples/models/qwen3_8_27b_pear/qwen3_8_27b.sh}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/pear}

# Remote HTTP simulator pool(s) reachable from the Ray head node (override with your own endpoints)
REMOTE_SIM_ENDPOINTS=${REMOTE_SIM_ENDPOINTS:-http://127.0.0.1:19101,http://127.0.0.1:19102}
REMOTE_MAX_TURNS=${REMOTE_MAX_TURNS:-14}
REMOTE_SESSION_CAP=${REMOTE_SESSION_CAP:-8}

# Comma-separated training episode JSON manifests (add your remote env manifests here)
EPISODES=${EPISODES:-$ROOT/pear/envs/libero_pyrua_raw_rgb/configs/libero_mix_60_40_train.json}
VAL_EPISODES=${VAL_EPISODES:-$ROOT/pear/envs/libero_pyrua_raw_rgb/configs/libero_all_val_40_49.json}
TOOL_CONFIG=${TOOL_CONFIG:-$ROOT/pear/envs/remote_pyrua_raw_rgb/multi_env_tool_config.example.yaml}

STEPS=${STEPS:-120}
EPOCHS=${EPOCHS:-100}
BATCH=${BATCH:-64}
N=${N:-8}
MAX_PROMPT=${MAX_PROMPT:-4096}
MAX_RESPONSE=${MAX_RESPONSE:-61440}
SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-48}
SPECULATIVE_TOKENS=${SPECULATIVE_TOKENS:-3}
DRAFT_MODEL=${DRAFT_MODEL:-}
LENGTH_PENALTY_COEFF=${LENGTH_PENALTY_COEFF:-0}
SAVE_FREQ=${SAVE_FREQ:-6}
LOGGER=${LOGGER:-'["console","file","tensorboard"]'}
# ---- end user-adjustable ----

MAX_MODEL_LEN=$((MAX_PROMPT + MAX_RESPONSE))
# shellcheck source=../qwen3_8_27b.sh
source "$MODEL_FILE"

# ---- derived ----
IMAGE_TOKENS=$(model_image_tokens 512 512)
LIMIT_IMAGES=$((MAX_MODEL_LEN / IMAGE_TOKENS))
VERL_SRC=$ROOT/3rdparty/verl/src
RUN_DIR=$(readlink -m "$RUN")
PEAR_LOG_DIR=${PEAR_LOG_DIR:-/var/tmp/${USER:-$(id -un)}/pear_sim/$(basename "$RUN_DIR")}
START_TIME=$(date -u +%Y%m%dT%H%M%SZ)

DATA_ARGS=(
  "data.train_files=[$EPISODES]"
  "data.val_files=[$VAL_EPISODES]"
  data.max_prompt_length="$MAX_PROMPT"
  data.max_response_length="$MAX_RESPONSE"
  data.train_batch_size="$BATCH"
)

ROLLOUT_ARGS=(
  actor_rollout_ref.rollout.nnodes="$ROLLOUT_NNODES"
  actor_rollout_ref.rollout.n_gpus_per_node="$GPUS_PER_NODE"
  actor_rollout_ref.rollout.n="$N"
  actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN"
  +actor_rollout_ref.rollout.limit_images="$LIMIT_IMAGES"
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG"
  actor_rollout_ref.rollout.multi_turn.format=qwen3_8_pyrua
)

ACTOR_ARGS=(
  actor_rollout_ref.actor.ppo_mini_batch_size="$BATCH"
)

ALGO_ARGS=()
if [[ "${LENGTH_PENALTY_COEFF}" != "0" && "${LENGTH_PENALTY_COEFF}" != "0.0" ]]; then
  ALGO_ARGS=(
    algorithm.adv_estimator=grpo_length_penalty
    +algorithm.length_penalty_coeff="$LENGTH_PENALTY_COEFF"
  )
fi

TRAINER_ARGS=(
  run_dir="$RUN_DIR"
  trainer.n_gpus_per_node="$GPUS_PER_NODE"
  trainer.nnodes="$TRAINER_NNODES"
  trainer.validation_data_dir="$RUN/val_dumps"
  trainer.total_training_steps="$STEPS"
  trainer.total_epochs="$EPOCHS"
  trainer.logger="$LOGGER"
  trainer.experiment_name="$(basename "$RUN")"
  trainer.default_local_dir="$RUN/ckpt"
  trainer.save_freq="$SAVE_FREQ"
  hydra.run.dir="$RUN/hydra/$START_TIME"
  run_sizes.sessions_per_replica="$SESSIONS_PER_REPLICA"
)

ENV_VAR=+ray_kwargs.ray_init.runtime_env.env_vars
EXTERNAL_MODULES=pear.rollout.server,$MODEL_MODULES,pear.agent_loop.python_tool_parser
RAY_ARGS=(
  "$ENV_VAR.VERL_USE_EXTERNAL_MODULES='$EXTERNAL_MODULES'"
  "$ENV_VAR.PYTHONPATH='$ROOT/pear/utils/sitecustomize:$ROOT:$VERL_SRC'"
  "$ENV_VAR.VERL_FILE_LOGGER_PATH=$RUN/metrics_$START_TIME.jsonl"
  "$ENV_VAR.LIBERO_CONFIG_PATH=$WORK_DIR/envs/libero/etc/libero"
  "$ENV_VAR.LIBERO_PYTHON=$WORK_DIR/envs/libero/bin/python"
  "$ENV_VAR.LIBERO_MESA_DIR=$WORK_DIR/envs/mesa"
  "+$ENV_VAR.PYRUA_RGB_ROOT=$PYRUA_RGB_ROOT"
  "+$ENV_VAR.PEAR_LOG_DIR=\"$PEAR_LOG_DIR\""
  "+$ENV_VAR.REMOTE_SIM_ENDPOINTS=\"$REMOTE_SIM_ENDPOINTS\""
  "+$ENV_VAR.REMOTE_MAX_TURNS=\"$REMOTE_MAX_TURNS\""
  "+$ENV_VAR.REMOTE_SESSION_CAP=\"$REMOTE_SESSION_CAP\""
)

# ---- launch ----
mkdir -p "$RUN"
# shellcheck source=../../../../scripts/gpu_process_variables.sh
source "$ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
export RAY_ADDRESS=${RAY_ADDRESS:-auto}
export PEAR_LOG_DIR PYRUA_RGB_ROOT
export REMOTE_SIM_ENDPOINTS REMOTE_MAX_TURNS REMOTE_SESSION_CAP
export WANDB_DIR=$RUN
export VERL_USE_EXTERNAL_MODULES=$EXTERNAL_MODULES
export PYTHONPATH=$ROOT/pear/utils/sitecustomize:$ROOT:$VERL_SRC${PYTHONPATH:+:$PYTHONPATH}
bash "$ROOT/3rdparty/verl/scripts/checkout_verl.sh" --check | tee -a "$RUN/train.log"
python -m pear.monitor.progress_panel \
  --target $((BATCH * N)) \
  --group "$N" \
  --run "$RUN" \
  --json \
  >> "$RUN/progress.log" 2>&1 &
PROGRESS_PID=$!
trap 'kill "$PROGRESS_PID" 2> /dev/null || true' EXIT
python -m pear.trainer.main \
  "${DATA_ARGS[@]}" \
  "${MODEL_ARGS[@]}" \
  "${MODEL_ROLLOUT_ARGS[@]}" \
  "${MODEL_TRAINING_ARGS[@]}" \
  "${ROLLOUT_ARGS[@]}" \
  "${ACTOR_ARGS[@]}" \
  "${ALGO_ARGS[@]}" \
  "${TRAINER_ARGS[@]}" \
  "${RAY_ARGS[@]}" \
  "$@" 2>&1 | tee -a "$RUN/train.log"
