from pathlib import Path

import numpy as np

from offline_gcrl.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def batch():
    rng = np.random.default_rng(37)
    result = {key: rng.normal(size=(7, 7)).astype(np.float32) for key in (
        "observations", "next_observations", "actor_goals", "value_goals",
        "low_actor_goals", "high_actor_goals", "high_actor_targets")}
    result.update(actions=rng.uniform(-1, 1, (7, 3)).astype(np.float32),
                  masks=np.ones(7, np.float32), rewards=-np.ones(7, np.float32))
    return result


def cases():
    for name in ("gcbc", "gcivl", "gciql", "hiql", "qrl", "crl"):
        cfg = load_config(ROOT / f"configs/{name}.yaml")
        cfg["device"] = "cpu"
        for key in cfg["model"]:
            if key.endswith("hidden_dims"):
                cfg["model"][key] = [16, 16]
        if name == "qrl":
            cfg["agent"]["latent_dim"] = 16
        yield name, cfg
        if "actor_loss" in cfg["agent"]:
            import copy
            for loss in ("awr", "ddpgbc"):
                variant = copy.deepcopy(cfg)
                variant["agent"]["actor_loss"] = loss
                variant["agent"]["const_std"] = False
                yield name + "_" + loss + "_learned_std", variant
        if name == "qrl":
            import copy
            variant = copy.deepcopy(cfg)
            variant["agent"]["quasimetric_type"] = "mrn"
            yield "qrl_mrn", variant
