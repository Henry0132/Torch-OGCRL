from __future__ import annotations

import argparse
import json
import sys
import time
from copy import copy, deepcopy
from pathlib import Path

if __package__ in {None, ""}:
    ROOT = Path(__file__).resolve().parents[1]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

import torch
from tqdm.auto import tqdm

from offline_gcrl.agents import AGENTS
from offline_gcrl.agents.base import BaseAgent
from offline_gcrl.config import load_config, make_run_name, save_config
from offline_gcrl.dataset import build_dataset
from offline_gcrl.envs import evaluate, make_ogbench_env_and_datasets
from offline_gcrl.evaluation import plot_value_function_grid
from offline_gcrl.utils import CSVLogger, MetricAccumulator, set_seed


DEFAULT_VISUAL_ENCODER = "impala"


def _looks_like_image_batch(observations) -> bool:
    shape = getattr(observations, "shape", None)
    return shape is not None and len(shape) >= 4


def configure_visual_encoder(config: dict, example_batch: dict | None = None) -> bool:
    model_cfg = config.setdefault("model", {})
    if model_cfg.get("encoder") is not None:
        return False

    env_name = str(config.get("env_name", ""))
    observations = None if example_batch is None else example_batch.get("observations")
    if env_name.startswith("visual-") or _looks_like_image_batch(observations):
        model_cfg["encoder"] = DEFAULT_VISUAL_ENCODER
        print(f"[INFO] Detected visual observations; defaulting model.encoder={DEFAULT_VISUAL_ENCODER}.")
        return True
    return False


def parse_args():
    parser = argparse.ArgumentParser(description="Train offline GCRL agents on OGBench.")
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    parser.add_argument("--official", action="store_true", help="Apply OGBench v1.2.1 benchmark settings before explicit overrides.")
    return parser.parse_known_args()


def maybe_init_wandb(config: dict):
    logging_cfg = config.get("logging", {})
    if not logging_cfg.get("use_wandb", False):
        return None
    try:
        import wandb
    except ImportError as exc:
        raise ImportError("Weights & Biases is enabled in config but `wandb` is not installed.") from exc

    wandb.init(
        project=logging_cfg.get("project", "OfflineGCRL-Pytorch"),
        group=logging_cfg.get("group"),
        name=config.get("run_name"),
        config=config,
    )
    return wandb


def resolve_device(config: dict) -> torch.device:
    requested = config.get("device", "cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def evaluation_copy(agent: BaseAgent, device: torch.device) -> BaseAgent:
    policy = copy(agent)
    policy.device = device
    policy.networks = deepcopy(agent.networks).to(device)
    policy.optimizers = {}
    return policy


def run_training(config: dict) -> Path:
    configure_visual_encoder(config)
    run_name = config.get("run_name") or make_run_name(config)
    run_dir = Path(config.get("save_dir", "outputs")) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    config["run_name"] = run_name
    save_config(config, run_dir / "config.yaml")

    wandb = maybe_init_wandb(config)
    if wandb is not None:
        wandb.config.update({"run_dir": str(run_dir)}, allow_val_change=True)

    frame_stack = config["dataset"].get("frame_stack")
    env, train_raw, val_raw = make_ogbench_env_and_datasets(config["env_name"], frame_stack=frame_stack)
    train_dataset = build_dataset(train_raw, config)
    val_dataset = build_dataset(val_raw, config)
    if train_dataset is None:
        raise RuntimeError("Training dataset could not be constructed.")

    set_seed(config["seed"])
    example_batch = train_dataset.sample(1)
    if configure_visual_encoder(config, example_batch):
        save_config(config, run_dir / "config.yaml")
        if wandb is not None:
            wandb.config.update({"model": config["model"]}, allow_val_change=True)
    device = resolve_device(config)
    agent_name = config["agent"]["name"].lower()
    if agent_name not in AGENTS:
        raise ValueError(f"Unsupported agent name: {agent_name}")
    agent = AGENTS[agent_name](example_batch, config, device)

    train_logger = CSVLogger(run_dir / "train.csv")
    eval_logger = CSVLogger(run_dir / "eval.csv")
    recent_metrics = MetricAccumulator()
    last_log_time = time.time()

    train_cfg = config["train"]
    eval_cfg = config["eval"]
    eval_device = torch.device(eval_cfg.get("device") or device)
    record_timing = train_cfg.get("record_timing", False)
    training_seconds = 0.0
    evaluation_seconds = 0.0
    if record_timing and device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    train_start = time.perf_counter()

    for step in tqdm(range(1, train_cfg["train_steps"] + 1), dynamic_ncols=True):
        batch = train_dataset.sample(config["agent"]["batch_size"])
        recent_metrics.add(agent.update_tensors(batch))

        if step % train_cfg["log_interval"] == 0:
            averaged = recent_metrics.mean()
            recent_metrics.clear()
            now = time.time()
            row = {
                "step": step,
                "time/seconds_per_log_interval": now - last_log_time,
                **{f"train/{key}": value for key, value in averaged.items()},
            }
            last_log_time = now
            train_logger.log(row)
            if wandb is not None:
                wandb.log(row, step=step)

        if step % train_cfg["eval_interval"] == 0 or (step == 1 and train_cfg.get("eval_at_start", False)):
            if record_timing:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                training_seconds += time.perf_counter() - train_start
            eval_start = time.perf_counter()
            eval_agent = agent if eval_device == device else evaluation_copy(agent, eval_device)
            task_infos = getattr(env.unwrapped, "task_infos", [])
            num_tasks = eval_cfg.get("num_tasks") or len(task_infos) or 1
            task_ids = list(range(1, num_tasks + 1))
            eval_row = {}
            overall_success = []
            task_iterator = tqdm(
                task_ids,
                dynamic_ncols=True,
                leave=True,
            )
            for task_id in task_iterator:
                stats, _, _ = evaluate(
                    eval_agent,
                    env,
                    task_id=task_id if task_infos else None,
                    config=config,
                    num_eval_episodes=eval_cfg["num_episodes"],
                    num_video_episodes=eval_cfg.get("video_episodes", 0),
                    video_frame_skip=eval_cfg.get("video_frame_skip", 3),
                    eval_temperature=eval_cfg.get("temperature", 0.0),
                    eval_gaussian=eval_cfg.get("gaussian"),
                    show_progress=True,
                    progress_desc=f"Task {task_id} episodes",
                )
                if "success" in stats:
                    overall_success.append(stats["success"])
                    eval_row[f"task{task_id}_success_rate"] = float(stats["success"])
                if "episode.length" in stats:
                    eval_row[f"task{task_id}_episode_length"] = stats["episode.length"]
            if overall_success:
                eval_row["overall_success_rate"] = float(sum(overall_success) / len(overall_success))
            eval_row["step"] = step
            eval_logger.log(eval_row)
            if eval_cfg.get("plot_value_map", False):
                for plot_task_id in task_ids:
                    try:
                        save_path = run_dir / f"value_map_{agent_name}_step{step}_task{plot_task_id}"
                        plot_value_function_grid(
                            agent=eval_agent,
                            agent_name=agent_name,
                            task_id=int(plot_task_id),
                            env=env,
                            grid_size=100,
                            output_path=str(save_path),
                            draw_maze_flag=True,
                            seed=eval_cfg.get("seed"),
                        )
                    except Exception as exc:
                        print(f"[WARN] Failed to plot value map for task {plot_task_id}: {exc}")
            if wandb is not None:
                wandb.log({f"eval/{key}": value for key, value in eval_row.items() if key != "step"}, step=step)
            del eval_agent
            evaluation_seconds += time.perf_counter() - eval_start
            train_start = time.perf_counter()

        if train_cfg.get("save_checkpoints", False) and (
            step == train_cfg["train_steps"] or step % train_cfg["save_interval"] == 0
        ):
            torch.save(agent.state_dict(), run_dir / f"checkpoint_{step}.pt")

    if recent_metrics:
        row = {
            "step": train_cfg["train_steps"],
            **{f"train/{key}": value for key, value in recent_metrics.mean().items()},
        }
        train_logger.log(row)
        if wandb is not None:
            wandb.log(row, step=train_cfg["train_steps"])

    if record_timing:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timing = {
            "training_loop_seconds": training_seconds + time.perf_counter() - train_start,
            "evaluation_seconds": evaluation_seconds,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "device": str(device),
            "eval_device": str(eval_device),
        }
        (run_dir / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    train_logger.close()
    eval_logger.close()
    env.close()
    if wandb is not None:
        wandb.finish()
    return run_dir


def main() -> None:
    args, overrides = parse_args()
    config = load_config(args.config, overrides, official=args.official)
    run_dir = run_training(config)
    print(f"Training run completed. Outputs saved to {run_dir}")


if __name__ == "__main__":
    main()
