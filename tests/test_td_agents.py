"""Regression checks for IVL, IQL and hierarchical target and gradient semantics."""
import copy
import unittest

import numpy as np
import torch
from offline_gcrl.agents import AGENTS
from offline_gcrl.config import load_config
from offline_gcrl.evaluation import _compute_agent_values
from offline_gcrl.utils import set_seed


def fixture(visual=False):
    rng = np.random.default_rng(123)
    fields = ("observations", "next_observations", "value_goals", "actor_goals", "low_actor_goals",
              "high_actor_goals", "high_actor_targets")
    if visual:
        batch = {key: rng.integers(0, 256, (3, 16, 17, 3), dtype=np.uint8) for key in fields}
    else:
        batch = {key: rng.normal(size=(3, 4)).astype(np.float32) for key in fields}
    batch.update(actions=rng.uniform(-.8, .8, (3, 2)).astype(np.float32),
                 rewards=np.array([-1., -1., 0.], dtype=np.float32),
                 masks=np.array([1., 1., 0.], dtype=np.float32))
    return batch


def construct(name, batch, device="cpu", overrides=()):
    base = ["model.actor_hidden_dims=[8,8]", "model.value_hidden_dims=[8,8]"]
    config = load_config(f"configs/{name}.yaml", base + list(overrides))
    set_seed(0)
    return AGENTS[name](batch, config, device)


class TDAgentsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_gcivl_two_heads_and_expectile(self):
        batch = fixture()
        agent = construct("gcivl", batch)
        self.assertEqual(agent.config["agent"]["expectile"], .9)
        b = agent.to_batch(batch)
        v1, v2 = agent.networks["value"](b["observations"], b["value_goals"])
        t1, t2 = agent.networks["target_value"](b["observations"], b["value_goals"])
        n1, n2 = agent.networks["target_value"](b["next_observations"], b["value_goals"])
        r, d = b["rewards"], b["masks"] * agent.config["agent"]["discount"]
        advantage = r + d * torch.minimum(n1, n2) - (t1 + t2) / 2
        weight = torch.where(advantage >= 0., .9, .1)
        loss = (weight * (r + d * n1 - v1).square()).mean() + (weight * (r + d * n2 - v2).square()).mean()
        torch.testing.assert_close(agent.value_loss(b)[0], loss)
        plotted, _ = _compute_agent_values(agent, "gcivl", b["observations"], b["value_goals"])
        np.testing.assert_allclose(plotted, ((v1+v2)/2).detach().numpy())

    def test_gcivl_rejects_legacy_single_value_checkpoint(self):
        agent = construct("gcivl", fixture())
        state = copy.deepcopy(agent.state_dict())
        # Represent the old GCValueNet structure without a second value head.
        legacy = {}
        for key, value in state["networks"].items():
            if key.startswith(("value.q2.", "target_value.q2.")):
                continue
            legacy[key.replace("value.q1.", "value.")] = value
        state["networks"] = legacy
        with self.assertRaises(RuntimeError):
            agent.load_state_dict(state)

    def test_pre_update_target_multiple_steps_and_checkpoint(self):
        batch = fixture()
        for name, pairs in (
            ("gcivl", (("value","target_value"),)),
            ("gciql", (("critic","target_critic"),)),
            ("hiql", (("value","target_value"),)),
        ):
            with self.subTest(agent=name):
                agent = construct(name, batch)
                tau = agent.config["agent"]["tau"]
                for _ in range(3):
                    expected = {}
                    for online, target in pairs:
                        expected[target] = [p.detach().clone()*tau+t.detach().clone()*(1-tau)
                                            for p,t in zip(agent.networks[online].parameters(),agent.networks[target].parameters())]
                    agent.update_tensors(batch)
                    for target, wanted in expected.items():
                        for p, w in zip(agent.networks[target].parameters(), wanted):
                            torch.testing.assert_close(p,w,atol=1e-7,rtol=1e-6)
                saved = copy.deepcopy(agent.state_dict())
                restored = construct(name,batch)
                restored.load_state_dict(saved)
                self.assertEqual(agent.steps,restored.steps)
                for key, parameter in restored.networks.state_dict().items():
                    torch.testing.assert_close(parameter,agent.networks.state_dict()[key],atol=0,rtol=0)

    def test_gciql_ddpgbc_critic_gradient_isolation(self):
        batch = fixture()
        for const_std in (True,False):
            agent = construct("gciql",batch,overrides=("agent.actor_loss=ddpgbc",f"agent.const_std={str(const_std).lower()}","agent.alpha=0.0"))
            b = agent.to_batch(batch)
            agent.actor_loss(b)[0].backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().max() > 0 for p in agent.networks["actor"].parameters()))
            for module in ("critic","target_critic","value"):
                self.assertTrue(all(p.grad is None for p in agent.networks[module].parameters()))

    def test_hiql_representation_grad_switch_and_visual_update(self):
        for visual in (False, True):
            batch = fixture(visual)
            encoder = "impala_debug" if visual else "null"
            for rep_grad in (False,True):
                agent = construct("hiql",batch,overrides=(f"model.encoder={encoder}",f"agent.low_actor_rep_grad={str(rep_grad).lower()}","model.rep_dim=3"))
                agent.low_actor_loss(agent.to_batch(batch))[0].backward()
                self.assertEqual(any(p.grad is not None and p.grad.abs().max() > 0 for p in agent.networks["goal_rep"].parameters()),rep_grad)
                self.assertFalse(any("target_goal_rep" in k for k in agent.networks.keys()))
                self.assertTrue(all(torch.isfinite(x) for x in agent.update_tensors(batch).values()))
                if visual:
                    target = [p.detach().clone() for p in agent.networks["target_value_state_encoder"].parameters()]
                    online = [p.detach().clone() for p in agent.networks["value_state_encoder"].parameters()]
                    tau = agent.config["agent"]["tau"]
                    agent.update_tensors(batch)
                    for p,t,o in zip(agent.networks["target_value_state_encoder"].parameters(),target,online):
                        torch.testing.assert_close(p,t*(1-tau)+o*tau,atol=1e-7,rtol=1e-6)

    def test_all_three_agents_visual_batch(self):
        batch = fixture(True)
        for name in ("gcivl","gciql","hiql"):
            with self.subTest(agent=name):
                agent = construct(name,batch,overrides=("model.encoder=impala_debug",))
                self.assertTrue(all(torch.isfinite(x) for x in agent.update_tensors(batch).values()))


if __name__ == "__main__":
    unittest.main()
