"""Picklable CPU environments for real spawn-worker tests (no model imports)."""
import random
import signal
import time

import gymnasium
import numpy as np


class RoutingEnv(gymnasium.Env):
    def __init__(self, task_count=2, failure=None):
        self.observation_space = gymnasium.spaces.Box(-np.inf, np.inf, shape=(7,), dtype=np.float32)
        self.action_space = gymnasium.spaces.Box(-1, 1, shape=(3,), dtype=np.float32)
        self.task_infos = [{"name": f"task{i}"} for i in range(task_count)]
        self.failure = failure
        self.reset_seeds = []

    def reset(self, *, seed=None, options=None):
        if self.failure == "hang_reset":
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            while True:
                time.sleep(1)
        if self.failure == "reset":
            raise RuntimeError("intentional reset failure")
        self.reset_seeds.append((options["task_id"], seed))
        super().reset(seed=seed)
        self.seed_value, self.t = seed, 0
        self.task_id = options["task_id"]
        self.limit = 1 + seed % 3
        self.state = np.random.uniform(-0.5, 0.5, 7).astype(np.float32)
        self.state[0] = self.task_id * 0.1
        goal = np.random.uniform(-0.5, 0.5, 7).astype(np.float32)
        goal[0] = self.task_id * 0.2
        return self.state.copy(), {"goal": goal}

    def render(self):
        return np.zeros((8, 8, 3), dtype=np.uint8)

    def step(self, action):
        if self.failure == "step":
            raise RuntimeError("intentional step failure")
        noise = np.random.uniform(-0.01, 0.01, 7) + random.random() * 0.001
        self.state = (self.state + np.pad(action, (0, 4)) * 0.01 + noise).astype(np.float32)
        self.t += 1
        done = self.t == self.limit
        return self.state.copy(), 0., bool(done and self.seed_value % 2 == 0), bool(done and self.seed_value % 2 == 1), {
            "success": float(self.seed_value % 2 == 0), "task_id": self.task_id,
            "applied_action": np.asarray(action).copy()}
