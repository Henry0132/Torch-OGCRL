#!/usr/bin/env bash
# Run a fixed, explicitly budgeted comparison. Usage: STUDY_DIR=/absolute/path bash ... 5000
set -euo pipefail
steps=${1:-5000}
: "${STUDY_DIR:?Set STUDY_DIR to a new output directory}"
: "${PYTHON:=python}"
: "${OGBENCH_REFERENCE:?Path to OGBench v1.2.1 source}"
: "${OGBENCH_JAX_PYTHON:?Python of separate JAX environment}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
repo=$(pwd)
mkdir -p "$STUDY_DIR/torch" "$STUDY_DIR/jax"
env_name=pointmaze-medium-navigate-v0
for algo in gcbc gcivl gciql hiql qrl crl; do
    # --official resolves the environment's published task-specific settings;
    # the explicit budget is the sole training-size override.
    "$PYTHON" main.py --config "configs/$algo.yaml" --official \
        env_name="$env_name" seed=0 train.train_steps="$steps" train.log_interval="$steps" \
        train.eval_interval="$steps" train.save_interval="$steps" eval.seed=0 \
        save_dir="$STUDY_DIR/torch" run_name="$algo" > "$STUDY_DIR/torch/$algo.log" 2>&1
    alpha_args=()
    case "$algo" in
        gcivl) alpha_args+=(--agent.alpha=10.0) ;;
        gciql) alpha_args+=(--agent.alpha=0.003) ;;
        qrl) alpha_args+=(--agent.alpha=0.0003) ;;
        crl) alpha_args+=(--agent.alpha=0.03) ;;
        hiql) alpha_args+=(--agent.high_alpha=3.0 --agent.low_alpha=3.0) ;;
    esac
    (
        cd "$OGBENCH_REFERENCE/impls"
        export PYTHONPATH="$OGBENCH_REFERENCE/impls:$OGBENCH_REFERENCE"
        export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda,cpu OGBENCH_PAIRED_EVAL_SEED=0 WANDB_MODE=disabled
        "$OGBENCH_JAX_PYTHON" "$repo/experiments/run_official_jax.py" --env_name="$env_name" --seed=0 \
            --agent="agents/$algo.py" "${alpha_args[@]}" --train_steps="$steps" --log_interval="$steps" \
            --eval_interval="$steps" --save_interval="$steps" --eval_episodes=50 --eval_temperature=0 \
            --eval_on_cpu=1 --video_episodes=0 --save_dir="$STUDY_DIR/jax/$algo"
    ) > "$STUDY_DIR/jax/$algo.log" 2>&1
done
