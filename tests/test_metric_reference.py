"""Numerical parity tests for GCBC, QRL and CRL against OGBench v1.2.1.

Requires OGBENCH_REFERENCE and OGBENCH_JAX_PYTHON; ordinary Torch-OGCRL
installations do not need JAX. The former points to the pinned checkout.
"""
from __future__ import annotations

import json
from copy import deepcopy
import math
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from offline_gcrl.agents import AGENTS
from offline_gcrl.dataset import build_dataset
from offline_gcrl.networks import DiagGaussian
from reference_alignment import actor_mapping, array_for, impala_mapping, load_parameters, mlp_mapping, reference_available, run_reference
from test_metric_agents import metric_config, synthetic_batch


def metric_mapping(agent, name):
    networks = agent.networks
    mapping = actor_mapping("actor", "modules_actor", networks["actor"])
    if name == "gcbc":
        return mapping
    if name == "qrl":
        value = networks["value"]
        mapping.update(mlp_mapping("value.phi", "modules_value/phi", value.phi))
        if value.encoder is not None:
            mapping.update(impala_mapping("value.encoder", "modules_value/encoder", value.encoder))
        if hasattr(value, "alpha"):
            mapping["value.alpha.value"] = ("modules_value/alpha/value", None, "identity")
        mapping["lam.log_value"] = ("modules_lam/log_value", None, "identity")
        if "dynamics" in networks:
            mapping.update(mlp_mapping("dynamics", "modules_dynamics", networks["dynamics"]))
        return mapping

    critic = networks["critic"]
    for index, head in enumerate((critic.q1, critic.q2)):
        for key in ("phi", "psi"):
            mapping.update(mlp_mapping(f"critic.q{index + 1}.{key}", f"modules_critic/{key}",
                                       getattr(head, key), head=index))
    if critic.state_encoder is not None:
        mapping.update(impala_mapping("critic.state_encoder", "modules_critic/state_encoder", critic.state_encoder))
        mapping.update(impala_mapping("critic.goal_encoder", "modules_critic/goal_encoder", critic.goal_encoder))
    if "value" in networks:
        head = networks["value"].head
        for key in ("phi", "psi"):
            mapping.update(mlp_mapping(f"value.head.{key}", f"modules_value/{key}", getattr(head, key)))
        if head.state_encoder is not None:
            mapping.update(impala_mapping("value.head.state_encoder", "modules_value/state_encoder", head.state_encoder))
            mapping.update(impala_mapping("value.head.goal_encoder", "modules_value/goal_encoder", head.goal_encoder))
    return mapping


@torch.no_grad()
def forward_outputs(agent, batch, sample_noise=None):
    name = agent.config["agent"]["name"]
    net = agent.networks
    obs, goals, actions = batch["observations"], batch["actor_goals"], batch["actions"]
    dist = net["actor"](obs, goals)
    out = dict(actor_mean=dist.mode(), actor_std=dist.scale_diag,
               log_prob=dist.log_prob(actions))
    if name == "qrl":
        value = net["value"]
        v, phi, psi = value(obs, goals, info=True)
        out.update(value=v, phi=phi, psi=psi, value_goal=value(obs, batch["value_goals"]),
                   next_value=value(batch["next_observations"], goals),
                   d_pos=value(obs, batch["next_observations"]), lam=net["lam"]())
        if "dynamics" in net:
            q_actions = dist.mode() if sample_noise is None else dist.mode() + dist.scale_diag * sample_noise
            q_actions = q_actions.clamp(-1, 1)
            pred_phi = phi + net["dynamics"](torch.cat([phi, q_actions], dim=-1))
            out["q"] = -value(pred_phi, psi, is_phi=True)
            out["q_actions"] = q_actions
        else:
            out["advantage"] = out["value"] - out["next_value"]
            out["weights"] = (out["advantage"] * agent.config["agent"]["alpha"]).exp().clamp(max=100.)
    if name == "crl":
        critic = net["critic"]
        v, phi, psi = critic(obs, batch["value_goals"], actions=actions, info=True)
        out.update(critic=v, phi=phi, psi=psi,
                   logits=torch.einsum("ebd,ecd->bce", phi, psi) / math.sqrt(phi.shape[-1]))
        if "value" in net:
            vfn = net["value"]
            v, phi, psi = vfn(obs, batch["value_goals"], info=True)
            out.update(value=v, value_phi=phi, value_psi=psi,
                       value_logits=torch.einsum("bd,cd->bc", phi, psi) / math.sqrt(phi.shape[-1]))
            out["advantage"] = torch.minimum(*critic(obs, goals, actions=actions)) - vfn(obs, goals)
            out["weights"] = (out["advantage"] * agent.config["agent"]["alpha"]).exp().clamp(max=100.)
        else:
            q_actions = dist.mode() if sample_noise is None else dist.mode() + dist.scale_diag * sample_noise
            q_actions = q_actions.clamp(-1, 1)
            out["q"] = torch.minimum(*critic(obs, goals, actions=q_actions))
            out["q_actions"] = q_actions
    return out


@unittest.skipUnless(reference_available(), "Set OGBENCH_REFERENCE and OGBENCH_JAX_PYTHON for reference checks")
class MetricReferenceTest(unittest.TestCase):
    def verify(self, name, cfg, batch, label, steps=3):
        torch.set_num_threads(1)
        archive = run_reference(name, batch, cfg, steps=steps)
        device = os.environ.get("OGBENCH_REFERENCE_TORCH_DEVICE", "cpu")
        agent = AGENTS[name](batch, cfg, device)
        mapping = metric_mapping(agent, name)
        load_parameters(agent, archive, mapping)
        tbatch = agent.to_batch(batch)
        # The additional identical-gradient trajectory isolates Adam's arithmetic.
        # It does not replace the native forward/gradient/update trajectory.
        shadow = deepcopy(agent)
        errors, violations, step_errors = {}, [], {}

        def compare(category, field, actual, wanted, *, atol=1e-5, rtol=1e-4):
            actual = np.asarray(actual.detach().cpu() if isinstance(actual, torch.Tensor) else actual)
            if field.endswith("actor_std"):
                wanted = np.broadcast_to(wanted, actual.shape)
            self.assertEqual(actual.shape, wanted.shape, (label, field))
            difference = np.abs(actual - wanted)
            err = float(np.max(difference))
            errors[category] = max(err, errors.get(category, 0.))
            errors_at_step = step_errors.setdefault(step, {})
            errors_at_step[category] = max(err, errors_at_step.get(category, 0.))
            mismatch = ~np.isclose(actual, wanted, rtol=rtol, atol=atol)
            if mismatch.any():
                index = np.unravel_index(np.argmax(np.where(mismatch, difference, -1)), actual.shape)
                violation = dict(step=step, category=category, field=field, count=int(mismatch.sum()),
                                 n=actual.size, actual=float(actual[index]), reference=float(wanted[index]),
                                 abs_error=float(difference[index]),
                                 index=[int(k) for k in index])
                if category == "parameter":
                    param = dict(agent.networks.named_parameters())[field]
                    g = array_for(archive, prefix+"grad", field, mapping)
                    violation.update(torch_grad=float(param.grad.detach().cpu().numpy()[index]),
                                     reference_grad=float(g[index]))
                violations.append(violation)

        for step in range(1, steps + 1):
            prefix = f"step{step}/"
            noise = torch.as_tensor(archive[prefix + "sample_noise"], device=agent.device) if prefix + "sample_noise" in archive else None
            for key, value in forward_outputs(agent, tbatch, noise).items():
                compare("forward", prefix + key, value, archive[prefix + key])
            if noise is None:
                metrics = agent.update_tensors(batch)
            else:
                with patch.object(DiagGaussian, "rsample", lambda d: d.mode() + d.scale_diag * noise):
                    metrics = agent.update_tensors(batch)
            for key, value in metrics.items():
                refkey = prefix + ("loss" if key == "loss" else "metrics/" + ("actor/" if name == "gcbc" else "") + key)
                compare("loss" if key == "loss" or key.endswith("loss") else "metric", key, value, archive[refkey])
            optimizer = next(iter(agent.optimizers.values()))
            for path, param in agent.networks.named_parameters():
                compare("gradient", path, param.grad, array_for(archive, prefix+"grad", path, mapping))
                compare("parameter", path, param, array_for(archive, prefix+"params", path, mapping))
                compare("adam_mu", path, optimizer.state[param]["exp_avg"], array_for(archive, prefix+"adam_mu", path, mapping))
                compare("adam_nu", path, optimizer.state[param]["exp_avg_sq"], array_for(archive, prefix+"adam_nu", path, mapping))
            shadow_optimizer = next(iter(shadow.optimizers.values()))
            shadow_optimizer.zero_grad(set_to_none=True)
            for path, param in shadow.networks.named_parameters():
                grad = array_for(archive, prefix+"grad", path, mapping)
                param.grad = torch.as_tensor(grad.copy(), dtype=param.dtype, device=param.device)
            shadow_optimizer.step()
            for path, param in shadow.networks.named_parameters():
                compare("identical_grad_adam_parameter", path, param, array_for(archive, prefix+"params", path, mapping))
                compare("identical_grad_adam_mu", path, shadow_optimizer.state[param]["exp_avg"],
                        array_for(archive, prefix+"adam_mu", path, mapping))
                compare("identical_grad_adam_nu", path, shadow_optimizer.state[param]["exp_avg_sq"],
                        array_for(archive, prefix+"adam_nu", path, mapping))
        print(json.dumps(dict(case=label, device=device, steps=steps, passed=not violations,
                              step_errors=step_errors, **errors, violations=violations)), flush=True)
        self.assertFalse(violations, f"{label}: {len(violations)} tensors exceeded fixed tolerances")

    def test_state_branches(self):
        batch = synthetic_batch()
        cases = [("gcbc", None, None, True), ("gcbc", None, None, False)]
        cases += [("qrl", branch, metric, branch == "awr")
                  for branch in ("awr", "ddpgbc") for metric in ("iqe", "mrn")]
        cases += [("crl", "awr", None, True), ("crl", "ddpgbc", None, False)]
        for name, branch, metric, std in cases:
            label = f"synthetic-state/{name}/{branch}/{metric}/const_std-{std}"
            with self.subTest(case=label):
                self.verify(name, metric_config(name, branch=branch, metric=metric, const_std=std), batch, label)

    def test_visual_branches(self):
        batch = synthetic_batch(True)
        for name, branch, metric in (("gcbc", None, None), ("qrl", "ddpgbc", "iqe"), ("crl", "awr", None)):
            label = f"synthetic-visual/{name}/{branch}/{metric}"
            with self.subTest(case=label):
                self.verify(name, metric_config(name, visual=True, branch=branch, metric=metric), batch, label)

    def test_real_pointmaze_batch(self):
        from ogbench.utils import load_dataset
        dataset = Path(os.environ.get("OGBENCH_DATASET_DIR", Path.home() / ".ogbench/data"))
        path = dataset / "pointmaze-medium-navigate-v0.npz"
        if not path.is_file():
            self.skipTest("Local PointMaze Medium dataset unavailable")
        raw = load_dataset(str(path), compact_dataset=True)
        for name in ("gcbc", "qrl", "crl"):
            cfg = metric_config(name)
            np.random.seed(7)
            batch = build_dataset(raw, cfg).sample(8)
            label = f"real-pointmaze/{name}"
            with self.subTest(case=label):
                self.verify(name, cfg, batch, label)

    def test_real_visual_antmaze_batch(self):
        from ogbench.utils import load_dataset
        dataset = Path(os.environ.get("OGBENCH_DATASET_DIR", Path.home() / ".ogbench/data"))
        path = dataset / "visual-antmaze-medium-navigate-v0-val.npz"
        if not path.is_file():
            self.skipTest("Local visual AntMaze Medium validation dataset unavailable")
        raw = load_dataset(str(path), ob_dtype=np.uint8, compact_dataset=True)
        for name in ("gcbc", "qrl", "crl"):
            cfg = metric_config(name, visual=True)
            np.random.seed(7)
            batch = build_dataset(raw, cfg).sample(4)
            label = f"real-visual-antmaze/{name}"
            with self.subTest(case=label):
                self.verify(name, cfg, batch, label)
