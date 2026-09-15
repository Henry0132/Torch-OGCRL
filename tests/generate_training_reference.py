"""Run in the pristine upstream checkout to regenerate the numerical fixture."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from helpers import batch, cases
from offline_gcrl.agents import AGENTS


def main():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if commit != "68c81a4a971d8be1a136c276324e06942936ba4a" or any(
        subprocess.run(["git", "diff", *options, "--quiet", "--", "offline_gcrl"]).returncode
        for options in ([], ["--cached"])
    ):
        raise RuntimeError("Generate this fixture only from unmodified upstream 68c81a4")
    torch.set_num_threads(1)
    arrays, configurations = {}, {}
    for label, cfg in cases():
        torch.manual_seed(123)
        agent = AGENTS[cfg["agent"]["name"]](batch(), cfg, "cpu")
        configurations[label] = cfg
        for key, value in agent.networks.state_dict().items():
            arrays[f"{label}/initial/{key}"] = value.detach().numpy().copy()
        for step in range(1, 4):
            torch.manual_seed(1000 + step)
            metrics = agent.update(batch())
            for key, value in metrics.items():
                arrays[f"{label}/step{step}/metrics/{key}"] = np.array(value)
            for key, value in agent.networks.state_dict().items():
                arrays[f"{label}/step{step}/params/{key}"] = value.detach().numpy().copy()
    path = ROOT / "tests/fixtures/training_reference.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    metadata = {"commit": commit,
                "torch": torch.__version__, "numpy": np.__version__, "cases": configurations,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "scope": "Pristine upstream agents, CPU float32, initialization and three Adam/EMA updates; manual seed 123 before construction and 1000+step before each update"}
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
