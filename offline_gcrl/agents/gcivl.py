from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch

from offline_gcrl.utils import metrics_to_python
from offline_gcrl.agents.base import BaseAgent, make_concat_gc_encoder_factory
from offline_gcrl.networks import GCActor, GCValueNet
from offline_gcrl.utils import soft_update


class GCIVLAgent(BaseAgent):
    """Goal-conditioned implicit V-learning (GCIVL).

    This is the action-free counterpart to GCIQL: it fits a goal-conditioned
    value function with an expectile-style bootstrap target and extracts the
    actor with an AWR objective based on V(s', g) - V(s, g).
    """

    def __init__(self, example_batch: dict[str, Any], config: dict[str, Any], device: str | torch.device):
        super().__init__(config, device)
        agent_cfg = config["agent"]
        model_cfg = config["model"]
        action_dim = example_batch["actions"].shape[-1]
        encoder_factory = make_concat_gc_encoder_factory(model_cfg.get("encoder"))

        self.networks["value"] = GCValueNet(
            hidden_dims=model_cfg["value_hidden_dims"],
            gc_encoder=None if encoder_factory is None else encoder_factory(),
            layer_norm=agent_cfg["layer_norm"],
        )
        self.networks["target_value"] = copy.deepcopy(self.networks["value"])
        self.networks["actor"] = GCActor(
            hidden_dims=model_cfg["actor_hidden_dims"],
            action_dim=action_dim,
            gc_encoder=None if encoder_factory is None else encoder_factory(),
            const_std=agent_cfg["const_std"],
        )
        self.finalize_setup(example_batch)

        with torch.no_grad():
            batch = self.to_batch(example_batch)
            self.networks["value"](batch["observations"], batch["value_goals"])
            self.networks["target_value"](batch["observations"], batch["value_goals"])
            self.networks["actor"](batch["observations"], batch["actor_goals"])
            self.networks["target_value"].load_state_dict(self.networks["value"].state_dict())

        self.optimizers["agent"] = torch.optim.Adam(
            list(self.networks["value"].parameters()) + list(self.networks["actor"].parameters()),
            lr=agent_cfg["lr"],
        )

    @staticmethod
    def expectile_loss(advantage: torch.Tensor, diff: torch.Tensor, expectile: float) -> torch.Tensor:
        weight = torch.where(advantage >= 0, expectile, 1.0 - expectile)
        return weight * diff.square()

    def value_loss(self, batch: dict[str, torch.Tensor], *, tensor_metrics: bool = False) -> tuple[torch.Tensor, dict[str, float | torch.Tensor]]:
        with torch.no_grad():
            next_v_t = self.networks["target_value"](batch["next_observations"], batch["value_goals"])
            q = batch["rewards"] + self.config["agent"]["discount"] * batch["masks"] * next_v_t
            v_t = self.networks["target_value"](batch["observations"], batch["value_goals"])
            advantage = q - v_t

        v = self.networks["value"](batch["observations"], batch["value_goals"])
        loss = self.expectile_loss(advantage, q - v, self.config["agent"]["expectile"]).mean()
        metrics = {
            "value_loss": loss,
            "v_mean": v.mean(),
            "v_max": v.max(),
            "v_min": v.min(),
        }
        return loss, metrics if tensor_metrics else metrics_to_python(metrics)

    def actor_loss(self, batch: dict[str, torch.Tensor], *, tensor_metrics: bool = False) -> tuple[torch.Tensor, dict[str, float | torch.Tensor]]:
        with torch.no_grad():
            v = self.networks["value"](batch["observations"], batch["actor_goals"])
            nv = self.networks["value"](batch["next_observations"], batch["actor_goals"])
            advantage = nv - v
            weights = torch.exp(advantage * self.config["agent"]["alpha"]).clamp(max=100.0)

        dist = self.networks["actor"](batch["observations"], batch["actor_goals"], validate_args=False if tensor_metrics else None)
        log_prob = dist.log_prob(batch["actions"])
        loss = -(weights * log_prob).mean()
        metrics = {
            "actor_loss": loss,
            "adv": advantage.mean(),
            "bc_log_prob": log_prob.mean(),
            "mse": ((dist.mode() - batch["actions"]) ** 2).mean(),
            "std": dist.scale_diag.mean(),
        }
        return loss, metrics if tensor_metrics else metrics_to_python(metrics)

    def update(self, batch: dict[str, Any]) -> dict[str, float]:
        batch = self.to_batch(batch)
        self.train()
        value_loss, value_metrics = self.value_loss(batch, tensor_metrics=True)
        actor_loss, actor_metrics = self.actor_loss(batch, tensor_metrics=True)
        total_loss = value_loss + actor_loss

        self.optimizers["agent"].zero_grad(set_to_none=True)
        total_loss.backward()
        self.optimizers["agent"].step()
        soft_update(self.networks["target_value"], self.networks["value"], self.config["agent"]["tau"])
        self.steps += 1

        metrics = {"loss": total_loss}
        metrics.update({f"value/{key}": value for key, value in value_metrics.items()})
        metrics.update({f"actor/{key}": value for key, value in actor_metrics.items()})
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
