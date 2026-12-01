"""Launch the pinned, unmodified OGBench JAX agents with local-only logging.

Set PYTHONPATH to the reference impls and package root. The optional paired
evaluation seed matches Torch-OGCRL's explicit reset protocol.
"""
from __future__ import annotations

import os
import sys

import numpy as np

# The reference's main module must win over the local Torch main.
import main as reference
from absl import app

PAIRED_SEED = os.environ.get("OGBENCH_PAIRED_EVAL_SEED")
original_evaluate = reference.evaluate
original_setup = reference.setup_wandb


class PairedReset:
    def __init__(self, env, task, seed):
        self.env, self.task, self.seed = env, task, seed
        self.episode = 0

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, **kwargs):
        seed = int(np.random.SeedSequence([self.seed, self.task or 0, self.episode]).generate_state(1)[0])
        self.episode += 1
        np.random.seed(seed)
        self.env.unwrapped.np_random = np.random.default_rng(seed)
        self.env.action_space.seed(seed)
        return self.env.reset(**kwargs)


def evaluate(*, agent, env, task_id=None, **kwargs):
    if PAIRED_SEED is None:
        return original_evaluate(agent=agent, env=env, task_id=task_id, **kwargs)
    state = np.random.get_state()
    try:
        return original_evaluate(agent=agent, env=PairedReset(env, task_id, int(PAIRED_SEED)),
                                 task_id=task_id, **kwargs)
    finally:
        np.random.set_state(state)


def setup_wandb(**kwargs):
    return original_setup(**kwargs, mode="disabled")


if __name__ == "__main__":
    if not reference.__file__.endswith("impls/main.py"):
        raise RuntimeError(f"Expected official impls/main.py, got {reference.__file__}")
    reference.evaluate = evaluate
    reference.setup_wandb = setup_wandb
    app.run(reference.main)
