from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

if __package__ in {None, ""}:
    ROOT = Path(__file__).resolve().parents[1]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

import torch
from tqdm.auto import tqdm

from offline_gcrl.agents import AGENTS
from offline_gcrl.config import load_config, make_run_name, save_config
from offline_gcrl.dataset import build_dataset
from offline_gcrl.envs import evaluate, make_ogbench_env_and_datasets
from offline_gcrl.utils import CSVLogger, average_metrics, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train offline GCRL agents on OGBench.")
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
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


def run_training(config: dict) -> Path:
    set_seed(config["seed"])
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

    example_batch = train_dataset.sample(2)
    device = resolve_device(config)
    agent_name = config["agent"]["name"].lower()
    if agent_name not in AGENTS:
        raise ValueError(f"Unsupported agent name: {agent_name}")
    agent = AGENTS[agent_name](example_batch, config, device)

    train_logger = CSVLogger(run_dir / "train.csv")
    eval_logger = CSVLogger(run_dir / "eval.csv")
    recent_metrics: list[dict[str, float]] = []
    last_log_time = time.time()

    train_cfg = config["train"]
    eval_cfg = config["eval"]

    for step in tqdm(range(1, train_cfg["train_steps"] + 1), dynamic_ncols=True):
        batch = train_dataset.sample(config["agent"]["batch_size"])
        metrics = agent.update(batch)
        recent_metrics.append(metrics)

        if step % train_cfg["log_interval"] == 0:
            averaged = average_metrics(recent_metrics)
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

        if step % train_cfg["eval_interval"] == 0:
            task_infos = getattr(getattr(env, "unwrapped", env), "task_infos", getattr(env, "task_infos", []))
            num_tasks = eval_cfg.get("num_tasks") or len(task_infos) or 1
            eval_row = {}
            overall_success = []
            task_iterator = tqdm(
                range(1, num_tasks + 1),
                dynamic_ncols=True,
                leave=True,
            )
            for task_id in task_iterator:
                stats, _, _ = evaluate(
                    agent,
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
            if overall_success:
                eval_row["overall_success_rate"] = float(sum(overall_success) / len(overall_success))
            eval_row["step"] = step
            eval_logger.log(eval_row)
            if wandb is not None:
                wandb.log({f"eval/{key}": value for key, value in eval_row.items() if key != "step"}, step=step)

        # if step % train_cfg["save_interval"] == 0:
        #     torch.save(agent.state_dict(), run_dir / f"checkpoint_{step}.pt")

    if recent_metrics:
        row = {
            "step": train_cfg["train_steps"],
            **{f"train/{key}": value for key, value in average_metrics(recent_metrics).items()},
        }
        train_logger.log(row)
        if wandb is not None:
            wandb.log(row, step=train_cfg["train_steps"])

    # torch.save(agent.state_dict(), run_dir / "checkpoint_final.pt")
    train_logger.close()
    eval_logger.close()
    if wandb is not None:
        wandb.finish()
    return run_dir


def main() -> None:
    args, overrides = parse_args()
    config = load_config(args.config, overrides)
    run_dir = run_training(config)
    print(f"Training run completed. Outputs saved to {run_dir}")


if __name__ == "__main__":
    main()
