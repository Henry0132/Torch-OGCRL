"""Bounded real-data CUDA benchmark; never saves or modifies model checkpoints."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from offline_gcrl.agents import AGENTS
from offline_gcrl.config import load_config
from offline_gcrl.dataset import build_dataset
from offline_gcrl.envs import make_ogbench_env_and_datasets
from offline_gcrl.utils import set_seed, to_device


def other_gpu_jobs():
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True)
    rows = [row.split(",") for row in result.stdout.splitlines() if row.strip()]
    return {"count": sum(int(row[0]) != os.getpid() for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", nargs="+", choices=AGENTS, default=list(AGENTS))
    parser.add_argument("--reference-root", type=Path, help="Optional pristine 68c81a4 checkout")
    parser.add_argument("--env", default="antmaze-giant-navigate-v0")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("training_throughput.json"))
    args = parser.parse_args()
    if args.steps < 1 or args.warmup < 0:
        parser.error("steps must be positive and warmup nonnegative")
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA")
    torch.set_num_threads(1)
    set_seed(0)
    report = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
              "dtype": "float32", "tf32": torch.backends.cuda.matmul.allow_tf32,
              "cpu_threads": torch.get_num_threads(), "environment": args.env,
              "timed_updates": args.steps, "warmup_updates": args.warmup,
              "scope": "dataset sampling + update + CUDA synchronization; no load/evaluation/checkpoint time; shared GPU timings are conditional",
              "agents": {}}
    env, raw, _ = make_ogbench_env_and_datasets(args.env)
    try:
        for name in args.agents:
            cfg = load_config(ROOT / f"configs/{name}.yaml")
            cfg["env_name"] = args.env
            dataset = build_dataset(raw, cfg)
            sample = dataset.sample(cfg["agent"]["batch_size"])
            current = AGENTS[name](sample, cfg, "cuda")
            variants = {"current": current}
            item = {"batch_size": cfg["agent"]["batch_size"], "rounds": []}
            if args.reference_root:
                spec = importlib.util.spec_from_file_location("reference_" + name,
                    args.reference_root / f"offline_gcrl/agents/{name}.py")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                old = getattr(module, type(current).__name__)(sample, cfg, "cuda")
                # The reference class imports current shared modules: restore its
                # original transfer method; all other shared math is unchanged.
                old.to_batch = lambda b: to_device(b, torch.device("cuda"))
                old.networks.load_state_dict(current.networks.state_dict())
                errors = []
                for _ in range(5):
                    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
                    before = old.update(sample)
                    torch.set_rng_state(cpu_rng)
                    torch.cuda.set_rng_state(cuda_rng)
                    after = current.update(sample)
                    parameter_error = max((value - current.networks.state_dict()[key]).abs().max().item()
                                          for key, value in old.networks.state_dict().items())
                    metric_error = max(abs(before[key] - after[key]) for key in before)
                    errors.append({"parameter_max_abs": parameter_error, "metric_max_abs": metric_error})
                    if parameter_error > 2e-6 or metric_error > 2e-5:
                        raise AssertionError((name, errors[-1]))
                item["five_update_equivalence"] = errors
                variants["reference"] = old
                order = ["reference", "current", "current", "reference"]
            else:
                order = ["current", "current"]
            for label in order:
                agent = variants[label]
                for _ in range(args.warmup):
                    agent.update(dataset.sample(cfg["agent"]["batch_size"]))
                timings = []
                jobs_before = other_gpu_jobs()
                for _ in range(args.steps):
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    metrics = agent.update(dataset.sample(cfg["agent"]["batch_size"]))
                    torch.cuda.synchronize()
                    timings.append(time.perf_counter() - started)
                    if not all(math.isfinite(value) for value in metrics.values()):
                        raise RuntimeError(f"Nonfinite benchmark metric in {name}")
                row = {"implementation": label, "median_seconds": statistics.median(timings),
                       "seconds": timings, "other_jobs_before": jobs_before,
                       "other_jobs_after": other_gpu_jobs()}
                item["rounds"].append(row)
                print(json.dumps({"agent": name, **row}), flush=True)
            report["agents"][name] = item
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            del variants, current, agent
            if args.reference_root:
                del old
            torch.cuda.empty_cache()
    finally:
        env.close()


if __name__ == "__main__":
    main()
