import unittest
from copy import deepcopy

import numpy as np
import torch

from offline_gcrl.agents import AGENTS
from offline_gcrl.config import load_config


def metric_config(name, *, visual=False, branch=None, metric=None, const_std=True):
    cfg = load_config(f"configs/{name}.yaml")
    cfg["agent"]["const_std"] = const_std
    cfg["model"]["actor_hidden_dims"] = [16]
    if name != "gcbc":
        cfg["model"]["value_hidden_dims"] = [16]
        cfg["agent"]["latent_dim"] = 16
        cfg["agent"]["actor_loss"] = branch or cfg["agent"]["actor_loss"]
    if name == "qrl":
        cfg["agent"]["quasimetric_type"] = metric or "iqe"
    cfg["model"]["encoder"] = "impala_debug" if visual else None
    return cfg


def synthetic_batch(visual=False):
    rng = np.random.default_rng(41)
    def ob():
        if visual:
            return rng.integers(0, 256, size=(4, 13, 16, 3), dtype=np.uint8)
        return rng.uniform(-1, 1, size=(4, 5)).astype(np.float32)
    return dict(observations=ob(), next_observations=ob(), value_goals=ob(), actor_goals=ob(),
                actions=rng.uniform(-.9, .9, size=(4, 2)).astype(np.float32))


class MetricAgentTest(unittest.TestCase):
    def test_update_checkpoint_and_gradient_isolation(self):
        torch.set_num_threads(1)
        cases = [("gcbc", None, None)]
        cases += [("qrl", branch, metric) for branch in ("awr", "ddpgbc") for metric in ("iqe", "mrn")]
        cases += [("crl", branch, None) for branch in ("awr", "ddpgbc")]
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            for visual in (False, True):
                for name, branch, metric in cases:
                    with self.subTest(device=device, visual=visual, name=name, branch=branch, metric=metric):
                        cfg = metric_config(name, visual=visual, branch=branch, metric=metric, const_std=False)
                        batch = synthetic_batch(visual)
                        torch.manual_seed(13)
                        agent = AGENTS[name](batch, cfg, device)
                        actor = agent.networks["actor"]
                        if name != "gcbc":
                            actor_loss, _ = agent.actor_loss(agent.to_batch(batch))
                            actor_loss.backward()
                            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in actor.parameters()))
                            self.assertTrue(all(p.grad is None for key, value in agent.networks.items()
                                                if key != "actor" for p in value.parameters()))
                        metrics = agent.update_tensors(batch)
                        self.assertTrue(all(v.ndim == 0 and not v.requires_grad and v.isfinite()
                                            for v in metrics.values()))
                        copy = AGENTS[name](batch, cfg, device)
                        copy.load_state_dict(deepcopy(agent.state_dict()))
                        s, g = batch["observations"], batch["actor_goals"]
                        np.testing.assert_array_equal(agent.sample_actions(s, g, temperature=0),
                                                      copy.sample_actions(s, g, temperature=0))
                        self.assertEqual(copy.steps, 1)

    def test_crl_ensemble_encoders_are_shared(self):
        cfg = metric_config("crl", visual=True, branch="awr")
        agent = AGENTS["crl"](synthetic_batch(True), cfg, "cpu")
        critic, value = agent.networks["critic"], agent.networks["value"].head
        self.assertIsNotNone(critic.state_encoder)
        self.assertIsNot(critic.state_encoder, critic.goal_encoder)
        self.assertIsNone(critic.q1.state_encoder)
        self.assertIsNone(critic.q2.state_encoder)
        self.assertIsNot(critic.state_encoder, value.state_encoder)
        self.assertIsNot(critic.goal_encoder, value.goal_encoder)
