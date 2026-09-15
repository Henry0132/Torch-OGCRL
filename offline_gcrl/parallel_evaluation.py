"""CPU environment workers with one batched policy in the parent process."""
from __future__ import annotations

from collections import defaultdict
from functools import partial
import math
import multiprocessing as mp
import os
import random
import time
import traceback

import numpy as np
import gymnasium



class SeededEpisodes(gymnasium.Wrapper):
    def __init__(self, env, seeds):
        super().__init__(env)
        self.seeds = seeds
        self.episode = 0

    def reset(self, **kwargs):
        seed = self.seeds[self.episode]
        self.episode += 1
        # OGBench also uses global NumPy and action_space RNG while constructing goals.
        random.seed(seed)
        np.random.seed(seed)
        self.action_space.seed(seed)
        return self.env.reset(seed=seed, **kwargs)


def validate_parallel_config(config):
    cfg = config.get("eval", {})
    count = cfg.get("num_envs", 1)
    if type(count) is not int or count < 1:
        raise ValueError("eval.num_envs must be a positive integer")
    timeout = cfg.get("worker_timeout", 120.0)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("eval.worker_timeout must be positive finite seconds")
    if count > 1:
        if config.get("dataset", {}).get("frame_stack") is not None or config.get("model", {}).get("encoder") is not None:
            raise ValueError("Parallel evaluation currently supports state vectors without frame stack/visual encoders")
        if cfg.get("video_episodes", 0):
            raise ValueError("Parallel evaluation does not support video_episodes; use serial evaluation for video")
    return count, float(timeout)


def _make_env(env_name):
    import ogbench
    return ogbench.make_env_and_datasets(env_name, env_only=True)


def _environment_worker(connection, factory):
    """Only environment construction/stepping lives here; never a policy or CUDA model."""
    from gymnasium.spaces import Box
    from offline_gcrl.envs import EpisodeMonitor

    env = None
    try:
        env = EpisodeMonitor(factory())
        for space in (env.observation_space, env.action_space):
            if not isinstance(space, Box) or len(space.shape) != 1 or not np.issubdtype(space.dtype, np.floating):
                raise ValueError("Parallel evaluation requires floating vector observations and continuous vector actions")
        connection.send((True, (env.observation_space.shape, env.action_space.shape,
                                len(getattr(env.unwrapped, "task_infos", [])))))
        done = True
        while True:
            command, payload = connection.recv()
            if command == "close":
                break
            if command == "reset":
                seed, task_id = payload
                random.seed(seed)
                np.random.seed(seed)
                env.action_space.seed(seed)
                # Serial SeededEpisodes applies these exact reset options and RNG seeds.
                value = env.reset(seed=seed, options={"task_id": task_id, "render_goal": False})
                done = False
            elif command == "step":
                if done:
                    raise RuntimeError("Cannot step a finished episode before an explicit reset")
                action, gaussian = payload
                if gaussian is not None:
                    action = np.random.normal(action, gaussian)
                action = np.clip(action, -1.0, 1.0)
                observation, reward, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)
                value = (observation, reward, terminated, truncated, info, action)
            else:
                raise ValueError(f"Unknown worker command: {command}")
            connection.send((True, value))
    except EOFError:
        pass
    except BaseException:
        try:
            connection.send((False, traceback.format_exc()))
        except (OSError, EOFError):
            pass
    finally:
        if env is not None:
            env.close()
        connection.close()


class _EnvironmentPool:
    def __init__(self, count, factory, timeout):
        self.connections, self.processes = [], []
        self.timeout = timeout
        context = mp.get_context("spawn")  # Never fork an initialized CUDA process.
        thread_vars = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        previous = {key: os.environ.get(key) for key in thread_vars}
        try:
            # Spawned interpreters import NumPy/PyTorch; avoid a BLAS thread pool per worker.
            for key in thread_vars:
                os.environ[key] = "1"
            for index in range(count):
                parent, child = context.Pipe()
                process = context.Process(target=_environment_worker, args=(child, factory),
                                          name=f"ogcrl-eval-{index}", daemon=True)
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self.connections.append(parent)
                self.processes.append(process)
            self.specs = [self.receive(i, "startup") for i in range(count)]
            if any(spec != self.specs[0] for spec in self.specs):
                raise ValueError("Parallel environment spaces/task counts do not match")
        except BaseException:
            self.close()
            raise
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def send(self, index, command, value):
        try:
            self.connections[index].send((command, value))
        except (OSError, EOFError) as exc:
            raise RuntimeError(f"Environment worker {index} failed during {command}") from exc

    def receive(self, index, context):
        connection = self.connections[index]
        try:
            if not connection.poll(self.timeout):
                raise TimeoutError(f"Environment worker {index} timed out during {context}")
            ok, value = connection.recv()
        except TimeoutError:
            raise
        except (OSError, EOFError) as exc:
            raise RuntimeError(f"Environment worker {index} exited during {context}") from exc
        if not ok:
            raise RuntimeError(f"Environment worker {index} failed during {context}:\n{value}")
        return value

    def close(self):
        for connection in self.connections:
            try:
                connection.send(("close", None))
            except (OSError, EOFError):
                pass
            connection.close()
        for process in self.processes:
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()  # Only workers created by this pool.
                process.join(timeout=2)
            if process.is_alive():
                process.kill()  # A stuck native environment may ignore SIGTERM.
                process.join(timeout=2)


def evaluate_parallel(agent, config, task_infos, *, env_factory=None, on_episode=None):
    """Evaluate all task/episode jobs, batching only currently active environments.

    on_episode(job, final_info, records) may stream completed trajectories.
    Per-step arrays are retained only when save_trajectories is requested.
    """
    from tqdm.auto import tqdm
    from offline_gcrl.utils import flatten_dict

    requested, timeout = validate_parallel_config(config)
    cfg = config["eval"]
    episodes = cfg["num_episodes"]
    task_count = cfg.get("num_tasks") or len(task_infos) or 1
    if type(episodes) is not int or episodes < 1 or type(task_count) is not int or task_count < 1:
        raise ValueError("Positive eval.num_episodes and eval.num_tasks are required")
    if task_infos and task_count > len(task_infos):
        raise ValueError("eval.num_tasks exceeds available environment tasks")
    seed = cfg.get("seed", config.get("seed", 0))
    if type(seed) is not int or seed < 0 or seed + task_count * episodes > 2**32:
        raise ValueError("Episode seeds must fit NumPy's uint32 seed range")
    temperature, gaussian = cfg.get("temperature", 0.0), cfg.get("gaussian")
    if not isinstance(temperature, (int, float)) or not math.isfinite(temperature):
        raise ValueError("eval.temperature must be finite")
    if gaussian is not None and (not isinstance(gaussian, (int, float)) or not math.isfinite(gaussian) or gaussian < 0):
        raise ValueError("eval.gaussian must be nonnegative finite or null")
    capture = cfg.get("save_trajectories", False)
    jobs = [{"task_id": task, "episode": episode,
             "episode_seed": seed + (task - 1) * episodes + episode}
            for episode in range(episodes) for task in range(1, task_count + 1)]
    count = min(requested, len(jobs))
    factory = env_factory or partial(_make_env, config["env_name"])
    started = time.perf_counter()
    pool = _EnvironmentPool(count, factory, timeout)
    progress = None
    completed, environment_steps, policy_calls = [], 0, 0
    try:
        observation_shape, action_shape, available_tasks = pool.specs[0]
        if available_tasks != len(task_infos):
            raise ValueError("Worker task count differs from the parent environment")
        slots, next_job = {}, 0

        def assign(index):
            nonlocal next_job
            job = jobs[next_job]
            next_job += 1
            slots[index] = {"job": job, "steps": 0, "records": []}
            pool.send(index, "reset", (job["episode_seed"], job["task_id"] if task_infos else None))

        def reset_result(index):
            observation, info = pool.receive(index, "reset")
            goal = info.get("goal")
            if (np.shape(observation) != observation_shape or np.shape(goal) != observation_shape
                    or not np.isfinite(observation).all() or not np.isfinite(goal).all()):
                raise ValueError(f"Worker {index} reset requires finite full observation/goal vectors")
            slots[index].update(observation=observation, goal=goal)

        for index in range(count):
            assign(index)
        for index in slots:
            reset_result(index)
        print(f"[eval] {count} CPU environment workers; {task_count} tasks x {episodes} episodes; "
              "one policy model with batched forwards", flush=True)
        progress = tqdm(total=len(jobs), desc="Evaluation episodes", dynamic_ncols=True)
        while slots:
            active = sorted(slots)
            observations = np.stack([slots[i]["observation"] for i in active])
            goals = np.stack([slots[i]["goal"] for i in active])
            actions = np.asarray(agent.sample_actions(observations, goals, temperature=temperature))
            policy_calls += 1
            if actions.shape != (len(active), *action_shape) or not np.isfinite(actions).all():
                raise ValueError(f"Policy must return finite actions with shape {(len(active), *action_shape)}")
            for row, index in enumerate(active):
                pool.send(index, "step", (actions[row], gaussian))
            reset_slots = []
            completed_before = len(completed)
            for row, index in enumerate(active):
                observation, reward, terminated, truncated, info, action = pool.receive(index, "step")
                slot, done = slots[index], bool(terminated or truncated)
                if np.shape(observation) != observation_shape or not np.isfinite(observation).all():
                    raise ValueError(f"Worker {index} returned invalid observation")
                if capture:
                    record = {**slot["job"], "step": slot["steps"]}
                    record["transition"] = {"observation": slot["observation"], "next_observation": observation,
                        "action": action, "reward": reward, "done": done, "info": info}
                    slot["records"].append(record)
                slot["steps"] += 1
                environment_steps += 1
                slot["observation"] = observation
                if done:
                    item = {**slot["job"], "length": slot["steps"], "terminated": bool(terminated),
                            "truncated": bool(truncated), "stats": flatten_dict(info)}
                    completed.append(item)
                    if on_episode is not None:
                        on_episode(item, info, slot["records"])
                    del slots[index]
                    if next_job < len(jobs):
                        assign(index)
                        reset_slots.append(index)
            if len(completed) > completed_before:
                # Publish the whole completed batch, so the first ETA is not based on one lane.
                progress.update(len(completed) - completed_before)
            for index in reset_slots:
                reset_result(index)
    finally:
        if progress is not None:
            progress.close()
        pool.close()
    completed.sort(key=lambda item: (item["task_id"], item["episode"]))
    stats, seeds = {}, {}
    for task in range(1, task_count + 1):
        values = defaultdict(list)
        selected = [item for item in completed if item["task_id"] == task]
        for item in selected:
            for key, value in item["stats"].items():
                values[key].append(value)
        stats[str(task)] = {key: float(np.mean(value)) for key, value in values.items()}
        seeds[str(task)] = [item["episode_seed"] for item in selected]
    return {"task_stats": stats, "episode_seeds": seeds, "episodes": completed,
            "num_envs": count, "policy_forward_calls": policy_calls, "environment_steps": environment_steps,
            "elapsed_seconds": time.perf_counter() - started,
            "worker_pids": [process.pid for process in pool.processes]}
