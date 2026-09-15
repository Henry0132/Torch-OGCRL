from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn

from offline_gcrl.utils import metrics_to_python
from offline_gcrl.agents.base import BaseAgent, make_concat_gc_encoder_factory
from offline_gcrl.networks import (
    ExpScalarParameter,
    GCActor,
    GCIQEValue,
    GCMRNValue,
    MLP,
    build_visual_encoder,
    default_init,
)
from offline_gcrl.utils import freeze_parameters


def _reset_module_parameters(module: nn.Module | None, scale: float = 1.0) -> None:
    if module is None:
        return
    for child in module.modules():
        if isinstance(child, (nn.Linear, nn.Conv2d)):
            default_init(scale)(child.weight)
            if child.bias is not None:
                nn.init.zeros_(child.bias)


def _reset_qrl_value(value: nn.Module) -> None:
    _reset_module_parameters(getattr(value, "encoder", None), scale=1.0)
    _reset_module_parameters(getattr(value, "phi", None), scale=1.0)


def _reset_qrl_actor(actor: GCActor) -> None:
    _reset_module_parameters(getattr(actor, "gc_encoder", None), scale=1.0)
    _reset_module_parameters(actor.backbone, scale=1.0)
    _reset_module_parameters(actor.mean, scale=1e-2)
    if actor.state_dependent_std:
        _reset_module_parameters(actor.log_std, scale=1e-2)
    elif not actor.const_std:
        nn.init.zeros_(actor.log_std_parameter)


def _reset_qrl_dynamics(dynamics: nn.Module | None) -> None:
    _reset_module_parameters(dynamics, scale=1.0)


class QRLAgent(BaseAgent):
    def __init__(self, example_batch: dict[str, Any], config: dict[str, Any], device: str | torch.device):
        super().__init__(config, device)
        agent_cfg = config["agent"]
        model_cfg = config["model"]
        encoder_name = model_cfg.get("encoder")
        action_dim = example_batch["actions"].shape[-1]

        value_encoder = build_visual_encoder(encoder_name)
        if agent_cfg["quasimetric_type"] == "iqe":
            self.networks["value"] = GCIQEValue(
                hidden_dims=model_cfg["value_hidden_dims"],
                latent_dim=agent_cfg["latent_dim"],
                dim_per_component=agent_cfg["dim_per_component"],
                encoder=value_encoder,
                layer_norm=agent_cfg["layer_norm"],
            )
        elif agent_cfg["quasimetric_type"] == "mrn":
            self.networks["value"] = GCMRNValue(
                hidden_dims=model_cfg["value_hidden_dims"],
                latent_dim=agent_cfg["latent_dim"],
                encoder=value_encoder,
                layer_norm=agent_cfg["layer_norm"],
            )
        else:
            raise ValueError(f"Unsupported quasimetric type: {agent_cfg['quasimetric_type']}")

        encoder_factory = make_concat_gc_encoder_factory(encoder_name)
        self.networks["actor"] = GCActor(
            hidden_dims=model_cfg["actor_hidden_dims"],
            action_dim=action_dim,
            gc_encoder=None if encoder_factory is None else encoder_factory(),
            const_std=agent_cfg["const_std"],
        )
        self.networks["lam"] = ExpScalarParameter(1.0)
        if agent_cfg["actor_loss"] == "ddpgbc":
            self.networks["dynamics"] = MLP(
                (*model_cfg["value_hidden_dims"], agent_cfg["latent_dim"]),
                activate_final=False,
                layer_norm=agent_cfg["layer_norm"],
            )
        self.finalize_setup(example_batch)

        with torch.no_grad():
            batch = self.to_batch(example_batch)
            self.networks["value"](batch["observations"], batch["value_goals"])
            self.networks["value"](batch["observations"], batch["next_observations"])
            self.networks["actor"](batch["observations"], batch["actor_goals"])
            self.networks["lam"]()
            if "dynamics" in self.networks:
                _, ob_reps, _ = self.networks["value"](batch["observations"], batch["actor_goals"], info=True)
                self.networks["dynamics"](torch.cat([ob_reps, batch["actions"]], dim=-1))
        self._reset_parameters()

        trainable = list(self.networks["value"].parameters()) + list(self.networks["actor"].parameters()) + list(
            self.networks["lam"].parameters()
        )
        if "dynamics" in self.networks:
            trainable += list(self.networks["dynamics"].parameters())
        self.optimizers["agent"] = torch.optim.Adam(trainable, lr=agent_cfg["lr"])

    def _reset_parameters(self) -> None:
        _reset_qrl_value(self.networks["value"])
        _reset_qrl_actor(self.networks["actor"])
        if "dynamics" in self.networks:
            _reset_qrl_dynamics(self.networks["dynamics"])

    def value_loss(self, batch: dict[str, torch.Tensor], *, tensor_metrics: bool = False) -> tuple[torch.Tensor, dict[str, float | torch.Tensor]]:
        d_neg = self.networks["value"](batch["observations"], batch["value_goals"])
        d_pos = self.networks["value"](batch["observations"], batch["next_observations"])
        lam = self.networks["lam"]()
        d_neg_loss = (100.0 * F.softplus(5.0 - d_neg / 100.0)).mean()
        d_pos_loss = F.relu(d_pos - 1.0).square().mean()
        value_loss = d_neg_loss + d_pos_loss * lam.detach()
        lam_loss = lam * (self.config["agent"]["eps"] - d_pos_loss.detach())
        total_loss = value_loss + lam_loss
        metrics = {
            "total_loss": total_loss,
            "value_loss": value_loss,
            "lam_loss": lam_loss,
            "d_neg_loss": d_neg_loss,
            "d_neg_mean": d_neg.mean(),
            "d_neg_max": d_neg.max(),
            "d_neg_min": d_neg.min(),
            "d_pos_loss": d_pos_loss,
            "d_pos_mean": d_pos.mean(),
            "d_pos_max": d_pos.max(),
            "d_pos_min": d_pos.min(),
            "lam": lam,
        }
        return total_loss, metrics if tensor_metrics else metrics_to_python(metrics)

    def dynamics_loss(self, batch: dict[str, torch.Tensor], *, tensor_metrics: bool = False) -> tuple[torch.Tensor, dict[str, float | torch.Tensor]]:
        _, ob_reps, next_ob_reps = self.networks["value"](batch["observations"], batch["next_observations"], info=True)
        pred_next_ob_reps = ob_reps + self.networks["dynamics"](torch.cat([ob_reps, batch["actions"]], dim=-1))
        dist1 = self.networks["value"](next_ob_reps, pred_next_ob_reps, is_phi=True)
        dist2 = self.networks["value"](pred_next_ob_reps, next_ob_reps, is_phi=True)
        loss = 0.5 * (dist1 + dist2).mean()
        metrics = {"dynamics_loss": loss}
        return loss, metrics if tensor_metrics else metrics_to_python(metrics)

    def actor_loss(self, batch: dict[str, torch.Tensor], *, tensor_metrics: bool = False) -> tuple[torch.Tensor, dict[str, float | torch.Tensor]]:
        dist = self.networks["actor"](batch["observations"], batch["actor_goals"], validate_args=False if tensor_metrics else None)
        log_prob = dist.log_prob(batch["actions"])

        if self.config["agent"]["actor_loss"] == "awr":
            with torch.no_grad():
                v = -self.networks["value"](batch["observations"], batch["actor_goals"])
                nv = -self.networks["value"](batch["next_observations"], batch["actor_goals"])
                advantage = nv - v
                weights = torch.exp(advantage * self.config["agent"]["alpha"]).clamp(max=100.0)
            loss = -(weights * log_prob).mean()
            metrics = {
                "actor_loss": loss,
                "adv": advantage.mean(),
                "bc_log_prob": log_prob.mean(),
                "mse": ((dist.mode() - batch["actions"]) ** 2).mean(),
                "std": dist.scale_diag.mean(),
            }
            return loss, metrics if tensor_metrics else metrics_to_python(metrics)

        if self.config["agent"]["actor_loss"] != "ddpgbc":
            raise ValueError(f"Unsupported actor loss: {self.config['agent']['actor_loss']}")

        q_actions = dist.mode().clamp(-1.0, 1.0) if self.config["agent"]["const_std"] else dist.rsample().clamp(-1.0, 1.0)
        with freeze_parameters(self.networks["value"], self.networks["dynamics"]):
            _, ob_reps, goal_reps = self.networks["value"](batch["observations"], batch["actor_goals"], info=True)
            ob_reps = ob_reps.detach()
            goal_reps = goal_reps.detach()
            pred_next_ob_reps = ob_reps + self.networks["dynamics"](torch.cat([ob_reps, q_actions], dim=-1))
            q = -self.networks["value"](pred_next_ob_reps, goal_reps, is_phi=True)
        q_loss = -q.mean() / (q.abs().mean().detach() + 1e-6)
        bc_loss = -(self.config["agent"]["alpha"] * log_prob).mean()
        loss = q_loss + bc_loss
        metrics = {
            "actor_loss": loss,
            "q_loss": q_loss,
            "bc_loss": bc_loss,
            "q_mean": q.mean(),
            "q_abs_mean": q.abs().mean(),
            "bc_log_prob": log_prob.mean(),
            "mse": ((dist.mode() - batch["actions"]) ** 2).mean(),
            "std": dist.scale_diag.mean(),
        }
        return loss, metrics if tensor_metrics else metrics_to_python(metrics)

    def update(self, batch: dict[str, Any]) -> dict[str, float]:
        batch = self.to_batch(batch)
        self.train()
        value_loss, value_metrics = self.value_loss(batch, tensor_metrics=True)
        if "dynamics" in self.networks:
            dynamics_loss, dynamics_metrics = self.dynamics_loss(batch, tensor_metrics=True)
        else:
            dynamics_loss, dynamics_metrics = batch["observations"].new_zeros(()), {}
        actor_loss, actor_metrics = self.actor_loss(batch, tensor_metrics=True)
        total_loss = value_loss + dynamics_loss + actor_loss

        self.optimizers["agent"].zero_grad(set_to_none=True)
        total_loss.backward()
        self.optimizers["agent"].step()
        self.steps += 1

        metrics = {"loss": total_loss}
        metrics.update({f"value/{key}": value for key, value in value_metrics.items()})
        metrics.update({f"actor/{key}": value for key, value in actor_metrics.items()})
        metrics.update({f"dynamics/{key}": value for key, value in dynamics_metrics.items()})
        return metrics_to_python(metrics)

    @torch.no_grad()
    def sample_actions(
        self,
        observations: np.ndarray | torch.Tensor,
        goals: np.ndarray | torch.Tensor | None = None,
        *,
        temperature: float = 1.0,
    ) -> np.ndarray:
        self.eval()
        observations = self.prepare_observations(observations)
        goals = self.prepare_goals(goals)
        dist = self.networks["actor"](observations, goals, temperature=max(temperature, 1e-6))
        actions = dist.mode() if temperature <= 0 else dist.sample()
        return actions.clamp(-1.0, 1.0).cpu().numpy()
