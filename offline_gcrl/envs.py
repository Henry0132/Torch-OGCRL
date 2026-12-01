from __future__ import annotations

import collections
import time
from collections import defaultdict
from typing import Any

import gymnasium
import numpy as np
from gymnasium.spaces import Box
from tqdm.auto import tqdm

from offline_gcrl.utils import flatten_dict


class EpisodeMonitor(gymnasium.Wrapper):
    def __init__(self, env: gymnasium.Env):
        super().__init__(env)
        self.total_timesteps = 0
        self._reset_stats()

    def _reset_stats(self) -> None:
        self.reward_sum = 0.0
        self.episode_length = 0
        self.start_time = time.time()

    def reset(self, *args: Any, **kwargs: Any):
        self._reset_stats()
        return self.env.reset(*args, **kwargs)

    def step(self, action: np.ndarray):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.reward_sum += reward
        self.episode_length += 1
        self.total_timesteps += 1
        info["total"] = {"timesteps": self.total_timesteps}
        if terminated or truncated:
            info["episode"] = {
                "return": self.reward_sum,
                "length": self.episode_length,
                "duration": time.time() - self.start_time,
            }
        return observation, reward, terminated, truncated, info


class FrameStackWrapper(gymnasium.Wrapper):
    def __init__(self, env: gymnasium.Env, num_stack: int):
        super().__init__(env)
        self.num_stack = num_stack
        self.frames: collections.deque[np.ndarray] = collections.deque(maxlen=num_stack)
        low = np.concatenate([self.observation_space.low] * num_stack, axis=-1)
        high = np.concatenate([self.observation_space.high] * num_stack, axis=-1)
        self.observation_space = Box(low=low, high=high, dtype=self.observation_space.dtype)

    def _get_observation(self) -> np.ndarray:
        if len(self.frames) != self.num_stack:
            raise RuntimeError("Frame stack is not full yet.")
        return np.concatenate(list(self.frames), axis=-1)

    def reset(self, **kwargs: Any):
        observation, info = self.env.reset(**kwargs)
        for _ in range(self.num_stack):
            self.frames.append(observation)
        if "goal" in info:
            info["goal"] = np.concatenate([info["goal"]] * self.num_stack, axis=-1)
        return self._get_observation(), info

    def step(self, action: np.ndarray):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(observation)
        return self._get_observation(), reward, terminated, truncated, info


def make_ogbench_env_and_datasets(dataset_name: str, frame_stack: int | None = None):
    try:
        import ogbench
    except ImportError as exc:
        raise ImportError(
            "OGBench is not installed. Run `pip install -e .[ogbench]` or install it from GitHub first."
        ) from exc

    env, train_dataset, val_dataset = ogbench.make_env_and_datasets(dataset_name, compact_dataset=True)
    env = EpisodeMonitor(env)
    if frame_stack is not None:
        env = FrameStackWrapper(env, frame_stack)
    env.reset()
    return env, train_dataset, val_dataset


def reset_task(env: gymnasium.Env, task_id: int | None, render_goal: bool, seed: int | None = None):
    options = {"task_id": task_id, "render_goal": render_goal}
    if seed is None:
        return env.reset(options=options)
    # OGBench draws XY noise from global NumPy, poses from the environment
    # generator, and goal-stabilization actions from the action space.
    sampling_state = np.random.get_state()
    try:
        np.random.seed(seed)
        env.unwrapped.np_random = np.random.default_rng(seed)
        env.action_space.seed(seed)
        return env.reset(options=options)
    finally:
        np.random.set_state(sampling_state)


def evaluate(
    agent: Any,
    env: gymnasium.Env,
    *,
    task_id: int | None,
    config: dict[str, Any],
    num_eval_episodes: int,
    num_video_episodes: int = 0,
    video_frame_skip: int = 3,
    eval_temperature: float = 0.0,
    eval_gaussian: float | None = None,
    show_progress: bool = False,
    progress_desc: str | None = None,
):
    trajectories = []
    renders = []
    stats = defaultdict(list)
    total_episodes = num_eval_episodes + num_video_episodes

    episode_iterator = range(total_episodes)
    if show_progress:
        episode_iterator = tqdm(
            episode_iterator,
            dynamic_ncols=True,
            leave=False,
        )

    for episode_idx in episode_iterator:
        trajectory = defaultdict(list)
        should_render = episode_idx >= num_eval_episodes
        seed = config["eval"].get("seed")
        if seed is not None:
            seed = int(np.random.SeedSequence([seed, task_id or 0, episode_idx]).generate_state(1)[0])
        observation, info = reset_task(env, task_id, should_render, seed)
        goal = info.get("goal")
        goal_frame = info.get("goal_rendered")
        done = False
        step = 0
        render = []

        while not done:
            action = agent.sample_actions(
                observation[None],
                None if goal is None else goal[None],
                temperature=eval_temperature,
            )[0]
            action = np.asarray(action)
            if eval_gaussian is not None:
                action = np.random.normal(action, eval_gaussian)
            action = np.clip(action, -1.0, 1.0)

            next_observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            step += 1

            if should_render and (step % video_frame_skip == 0 or done):
                frame = env.render().copy()
                if goal_frame is not None:
                    render.append(np.concatenate([goal_frame, frame], axis=0))
                else:
                    render.append(frame)

            transition = {
                "observation": observation,
                "next_observation": next_observation,
                "action": action,
                "reward": reward,
                "done": done,
                "info": info,
            }
            for key, value in transition.items():
                trajectory[key].append(value)
            observation = next_observation

        if episode_idx < num_eval_episodes:
            flat_info = flatten_dict(info)
            for key, value in flat_info.items():
                stats[key].append(value)
            trajectories.append(trajectory)
        else:
            renders.append(np.asarray(render))

    averaged = {key: float(np.mean(values)) for key, values in stats.items()}
    return averaged, trajectories, renders
