from __future__ import annotations

from functools import partial
import json
import multiprocessing as mp
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from parallel_fixtures import RoutingEnv
from offline_gcrl.agents import AGENTS
from offline_gcrl.config import load_config
from offline_gcrl.envs import EpisodeMonitor, evaluate
from offline_gcrl.parallel_evaluation import evaluate_parallel, validate_parallel_config
from offline_gcrl.parallel_evaluation import SeededEpisodes
from helpers import ROOT, batch


class RoutingPolicy:
    def __init__(self):
        self.batch_sizes = []

    def sample_actions(self, observations, goals, *, temperature=0):
        self.batch_sizes.append(len(observations))
        return (observations[:, :3] + goals[:, :3]) * 3


def config():
    return {"env_name": "test-state-env", "seed": 0, "model": {"encoder": None},
            "dataset": {"frame_stack": None}, "eval": {
                "num_envs": 4, "num_tasks": 2, "num_episodes": 3, "seed": 40,
                "temperature": 0.0, "gaussian": None, "save_trajectories": True}}


def serial_reference(agent, cfg, factory):
    env = EpisodeMonitor(factory())
    stats, records = {}, {}
    try:
        for task_id in range(1, cfg["eval"]["num_tasks"] + 1):
            seeds = [cfg["eval"]["seed"] + (task_id - 1) * cfg["eval"]["num_episodes"] + i
                     for i in range(cfg["eval"]["num_episodes"])]
            stats[str(task_id)], trajectories, _ = evaluate(agent, SeededEpisodes(env, seeds),
                task_id=task_id, config=cfg, num_eval_episodes=cfg["eval"]["num_episodes"],
                eval_temperature=cfg["eval"]["temperature"], eval_gaussian=cfg["eval"]["gaussian"])
            for episode, trajectory in enumerate(trajectories):
                records[(task_id, episode)] = trajectory
    finally:
        env.close()
    return stats, records


class ParallelTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "SIGTERM resistance is POSIX-specific")
    def test_timeout_kills_worker_ignoring_termination(self):
        before = {p.pid for p in mp.active_children()}
        cfg = config()
        cfg["eval"].update(num_envs=1, worker_timeout=3)
        try:
            with self.assertRaisesRegex(TimeoutError, "reset"):
                evaluate_parallel(RoutingPolicy(), cfg, RoutingEnv().task_infos,
                                  env_factory=partial(RoutingEnv, failure="hang_reset"))
            self.assertEqual({p.pid for p in mp.active_children()}, before)
        finally:
            for process in mp.active_children():
                if process.pid not in before:
                    process.kill()
                    process.join(timeout=2)

    def test_seeded_serial_main_preserves_video_episodes(self):
        import main

        with tempfile.TemporaryDirectory() as directory:
            cfg = load_config(ROOT / "configs/hiql.yaml")
            cfg.update(save_dir=directory, run_name="serial_video", device="cpu")
            cfg["train"].update(train_steps=1, log_interval=1, eval_interval=1)
            cfg["eval"].update(num_envs=1, num_tasks=2, num_episodes=1,
                               video_episodes=1, seed=40, plot_value_map=False)
            dataset = mock.Mock()
            dataset.sample.return_value = batch()
            policy = RoutingPolicy()
            policy.update = lambda batch: {"loss": 0.0}
            env = RoutingEnv()
            with mock.patch("main.make_ogbench_env_and_datasets", return_value=(env, {}, {})), \
                 mock.patch("main.build_dataset", return_value=dataset), \
                 mock.patch.dict(main.AGENTS, {"hiql": mock.Mock(return_value=policy)}):
                main.run_training(cfg)
            self.assertEqual(env.reset_seeds, [(1, 40), (1, 42), (2, 41), (2, 43)])

    def test_routing_seeds_noise_partial_batches_and_terminal_semantics(self):
        for gaussian in (None, 0.05):
            cfg = config()
            # Six jobs on five lanes forces an incomplete final batch for these lengths.
            cfg["eval"]["num_envs"] = 5
            cfg["eval"]["gaussian"] = gaussian
            expected_stats, reference = serial_reference(RoutingPolicy(), cfg, RoutingEnv)
            policy, observed = RoutingPolicy(), {}
            before = {p.pid for p in mp.active_children()}
            result = evaluate_parallel(policy, cfg, RoutingEnv().task_infos, env_factory=RoutingEnv,
                on_episode=lambda job, info, records: observed.update({(job["task_id"], job["episode"]): records}))
            self.assertEqual({p.pid for p in mp.active_children()}, before)
            self.assertEqual(result["episode_seeds"], {"1": [40, 41, 42], "2": [43, 44, 45]})
            self.assertEqual(set(observed), set(reference))
            self.assertEqual(len(result["episodes"]), 6)
            self.assertEqual(result["environment_steps"], sum(len(x["action"]) for x in reference.values()))
            self.assertLess(result["policy_forward_calls"], result["environment_steps"])
            self.assertEqual(policy.batch_sizes[0], 5)
            self.assertTrue(any(size < 5 for size in policy.batch_sizes))
            for key, records in observed.items():
                for step, record in enumerate(records):
                    for field in ("observation", "next_observation", "action", "done"):
                        np.testing.assert_allclose(record["transition"][field], reference[key][field][step], atol=1e-6, rtol=1e-6)
            for task in expected_stats:
                for key in ("success", "task_id", "applied_action", "episode.length", "episode.return"):
                    self.assertAlmostEqual(result["task_stats"][task][key], expected_stats[task][key], places=6)
            self.assertTrue(any(item["terminated"] for item in result["episodes"]))
            self.assertTrue(any(item["truncated"] for item in result["episodes"]))

    def test_worker_errors_cleanup_and_invalid_modes(self):
        before = {p.pid for p in mp.active_children()}
        for failure in ("reset", "step"):
            cfg = config()
            cfg["eval"]["num_envs"] = 2
            with self.assertRaisesRegex(RuntimeError, f"intentional {failure} failure"):
                evaluate_parallel(RoutingPolicy(), cfg, RoutingEnv().task_infos,
                                  env_factory=partial(RoutingEnv, failure=failure))
            self.assertEqual({p.pid for p in mp.active_children()}, before)
        for value in (0, -1, True, 1.5):
            cfg = config(); cfg["eval"]["num_envs"] = value
            with self.assertRaises(ValueError):
                validate_parallel_config(cfg)
        for key, value in (("frame_stack", 2),):
            cfg = config(); cfg["dataset"][key] = value
            with self.assertRaisesRegex(ValueError, "state vectors"):
                validate_parallel_config(cfg)
        cfg = config(); cfg["eval"]["video_episodes"] = 1
        with self.assertRaisesRegex(ValueError, "video"):
            validate_parallel_config(cfg)

    def test_all_six_baselines_use_batched_policy_interface(self):
        for name in ("gcbc", "gcivl", "gciql", "hiql", "qrl", "crl"):
            with self.subTest(agent=name):
                cfg = load_config(ROOT / f"configs/{name}.yaml")
                cfg["model"]["actor_hidden_dims"] = [16, 16]
                if "value_hidden_dims" in cfg["model"]:
                    cfg["model"]["value_hidden_dims"] = [16, 16]
                cfg["eval"].update(num_envs=2, num_tasks=1, num_episodes=2, seed=40, temperature=0., gaussian=None,
                                   save_trajectories=True)
                agent = AGENTS[name](batch(), cfg, "cpu")
                expected_stats, reference = serial_reference(agent, cfg, partial(RoutingEnv, task_count=1))
                observed = {}
                result = evaluate_parallel(agent, cfg, RoutingEnv(task_count=1).task_infos,
                    env_factory=partial(RoutingEnv, task_count=1),
                    on_episode=lambda job, info, records: observed.update({(1, job["episode"]): records}))
                self.assertEqual(result["task_stats"]["1"]["success"], expected_stats["1"]["success"])
                for key, records in observed.items():
                    for step, record in enumerate(records):
                        np.testing.assert_allclose(record["transition"]["action"], reference[key]["action"][step], atol=2e-5, rtol=2e-5)
                print(f"EVIDENCE parallel {name}: seeded serial actions/success matched")

    def test_baseline_main_keeps_serial_default_and_dispatches_opt_in(self):
        import main

        with tempfile.TemporaryDirectory() as directory:
            for num_envs in (1, 2):
                cfg = load_config(ROOT / "configs/hiql.yaml")
                cfg.update(save_dir=directory, run_name=f"baseline_{num_envs}", device="cpu")
                cfg["train"].update(train_steps=1, log_interval=1, eval_interval=1)
                cfg["eval"].update(num_envs=num_envs, num_tasks=1, num_episodes=1, plot_value_map=False)
                dataset = mock.Mock(); dataset.sample.return_value = batch()
                agent = mock.Mock(); agent.update.return_value = {"loss": 0.0}
                with mock.patch("main.make_ogbench_env_and_datasets", return_value=(RoutingEnv(task_count=1), {}, {})), \
                     mock.patch("main.build_dataset", return_value=dataset), \
                     mock.patch.dict(main.AGENTS, {"hiql": mock.Mock(return_value=agent)}), \
                     mock.patch("main.evaluate", return_value=({"success": 1.}, [], [])) as serial, \
                     mock.patch("main.evaluate_parallel", return_value={"task_stats": {"1": {"success": 1.}}}) as parallel:
                    output = main.run_training(cfg)
                self.assertEqual(serial.call_count, int(num_envs == 1))
                self.assertEqual(parallel.call_count, int(num_envs == 2))
                self.assertEqual(len((output / "eval.csv").read_text().splitlines()), 2)
