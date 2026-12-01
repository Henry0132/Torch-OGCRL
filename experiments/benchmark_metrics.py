"""Compare per-step scalar transfers and deferred metric logging on the same updated baseline."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from offline_gcrl.agents import AGENTS
from offline_gcrl.config import load_config
from offline_gcrl.dataset import build_dataset
from offline_gcrl.envs import make_ogbench_env_and_datasets
from offline_gcrl.utils import MetricAccumulator, average_metrics, set_seed


def measure(name, config, dataset, mode, warmup, steps, device):
    set_seed(0)
    agent = AGENTS[name](dataset.sample(1), config, device)
    for _ in range(warmup):
        agent.update_tensors(dataset.sample(config["agent"]["batch_size"]))
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    window = MetricAccumulator()
    rows = []
    for _ in range(steps):
        metrics = agent.update_tensors(dataset.sample(config["agent"]["batch_size"]))
        if mode == "per_scalar":
            rows.append({key: value.item() for key, value in metrics.items()})
        else:
            window.add(metrics)
    logged = average_metrics(rows) if mode == "per_scalar" else window.mean()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    result = dict(seconds=elapsed, updates_per_s=steps / elapsed,
                  samples_per_s=steps * config["agent"]["batch_size"] / elapsed,
                  ms_per_update=1000 * elapsed / steps, peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                  metrics=logged)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--env-name", default="pointmaze-medium-navigate-v0")
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    device = torch.device("cuda")
    env, raw, _ = make_ogbench_env_and_datasets(args.env_name)
    env.close()
    report = dict(env_name=args.env_name, gpu=torch.cuda.get_device_name(device), torch=torch.__version__,
                  cuda=torch.version.cuda, warmup=args.warmup, timed_updates=args.steps, repeats=args.repeats,
                  methods={})
    for name in AGENTS:
        config = load_config(f"configs/{name}.yaml", [f"env_name={args.env_name}"], official=True)
        dataset = build_dataset(raw, config)
        runs = {"per_scalar": [], "deferred": []}
        for repeat in range(args.repeats):
            for mode in (("per_scalar", "deferred") if repeat % 2 == 0 else ("deferred", "per_scalar")):
                result = measure(name, config, dataset, mode, args.warmup, args.steps, device)
                runs[mode].append(result)
                print(name, repeat, mode, result["updates_per_s"], flush=True)
            a, b = (runs[mode][-1]["metrics"] for mode in runs)
            assert all(abs(a[k]-b[k]) <= 1e-7 * max(1,abs(a[k])) for k in a), (name, a, b)
        summaries = {mode: {k: statistics.median(run[k] for run in values)
                              for k in ("updates_per_s", "samples_per_s", "ms_per_update", "peak_allocated_bytes")}
                     for mode, values in runs.items()}
        report["methods"][name] = dict(config=config, runs=runs, medians=summaries,
                                       speedup=summaries["deferred"]["updates_per_s"]/summaries["per_scalar"]["updates_per_s"])
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
