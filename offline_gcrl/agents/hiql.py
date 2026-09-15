from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from offline_gcrl.utils import metrics_to_python
from offline_gcrl.agents.base import BaseAgent, make_concat_gc_encoder_factory
from offline_gcrl.networks import GCActor, GCValueNet, Identity, LengthNormalize, MLP, TwinGCValue, build_visual_encoder
from offline_gcrl.utils import soft_update


class HIQLAgent(BaseAgent):
    def __init__(self, example_batch: dict[str, Any], config: dict[str, Any], device: str | torch.device):
        super().__init__(config, device)
        agent_cfg = config["agent"]
        model_cfg = config["model"]
        encoder_name = model_cfg.get("encoder")
        action_dim = example_batch["actions"].shape[-1]

        goal_rep_layers: list[nn.Module] = []
        visual_goal_encoder = build_visual_encoder(encoder_name)
        if visual_goal_encoder is not None:
            goal_rep_layers.append(visual_goal_encoder)
        goal_rep_layers.append(
            MLP(
                (*model_cfg["value_hidden_dims"], model_cfg["rep_dim"]),
                activate_final=False,
                layer_norm=agent_cfg["layer_norm"],
            )
        )
        goal_rep_layers.append(LengthNormalize())

        self.networks["goal_rep"] = nn.Sequential(*goal_rep_layers)
        self.networks["value_state_encoder"] = build_visual_encoder(encoder_name) or Identity()
        self.networks["target_value_state_encoder"] = copy.deepcopy(self.networks["value_state_encoder"])
        self.networks["low_actor_state_encoder"] = build_visual_encoder(encoder_name) or Identity()
        self.networks["value"] = TwinGCValue(
            hidden_dims=model_cfg["value_hidden_dims"],
            gc_encoder_factory=None,
            layer_norm=agent_cfg["layer_norm"],
        )
        self.networks["target_value"] = copy.deepcopy(self.networks["value"])
        self.networks["low_actor"] = GCActor(
            hidden_dims=model_cfg["actor_hidden_dims"],
            action_dim=action_dim,
            gc_encoder=None,
            const_std=agent_cfg["const_std"],
        )
        high_encoder_factory = make_concat_gc_encoder_factory(encoder_name)
        self.networks["high_actor"] = GCActor(
            hidden_dims=model_cfg["actor_hidden_dims"],
            action_dim=model_cfg["rep_dim"],
            gc_encoder=None if high_encoder_factory is None else high_encoder_factory(),
            const_std=agent_cfg["const_std"],
        )
        self.finalize_setup(example_batch)

        with torch.no_grad():
            batch = self.to_batch(example_batch)
            goal_rep = self.goal_rep(batch["observations"], batch["value_goals"])
            self.networks["value_state_encoder"](batch["observations"])
            self.networks["target_value_state_encoder"](batch["observations"])
            self.networks["value"](self.networks["value_state_encoder"](batch["observations"]), goal_rep)
            self.networks["target_value"](self.networks["target_value_state_encoder"](batch["observations"]), goal_rep)
            self.networks["low_actor"](
                self.networks["low_actor_state_encoder"](batch["observations"]),
                self.goal_rep(batch["observations"], batch["low_actor_goals"]),
            )
            self.networks["high_actor"](batch["observations"], batch["high_actor_goals"])
            self.networks["target_value"].load_state_dict(self.networks["value"].state_dict())
            self.networks["target_value_state_encoder"].load_state_dict(
                self.networks["value_state_encoder"].state_dict()
            )

        trainable = (
            list(self.networks["goal_rep"].parameters())
            + list(self.networks["value_state_encoder"].parameters())
            + list(self.networks["value"].parameters())
            + list(self.networks["low_actor_state_encoder"].parameters())
            + list(self.networks["low_actor"].parameters())
            + list(self.networks["high_actor"].parameters())
        )
        self.optimizers["agent"] = torch.optim.Adam(trainable, lr=agent_cfg["lr"])

    @staticmethod
    def expectile_loss(advantage: torch.Tensor, diff: torch.Tensor, expectile: float) -> torch.Tensor:
        weight = torch.where(advantage >= 0, expectile, 1.0 - expectile)
        return weight * diff.square()

    def goal_rep(self, observations: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
        return self.networks["goal_rep"](torch.cat([observations, goals], dim=-1))

    def value_outputs(
        self,
        observations: torch.Tensor,
        goals: torch.Tensor,
        *,
        use_target: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state_encoder = self.networks["target_value_state_encoder"] if use_target else self.networks["value_state_encoder"]
        value_net = self.networks["target_value"] if use_target else self.networks["value"]
        return value_net(state_encoder(observations), self.goal_rep(observations, goals))

    def value_loss(self, batch: dict[str, torch.Tensor], *, tensor_metrics: bool = False) -> tuple[torch.Tensor, dict[str, float | torch.Tensor]]:
        with torch.no_grad():
            next_v1_t, next_v2_t = self.value_outputs(batch["next_observations"], batch["value_goals"], use_target=True)
            next_v_t = torch.minimum(next_v1_t, next_v2_t)
            q = batch["rewards"] + self.config["agent"]["discount"] * batch["masks"] * next_v_t

            v1_t, v2_t = self.value_outputs(batch["observations"], batch["value_goals"], use_target=True)
            v_t = 0.5 * (v1_t + v2_t)
            advantage = q - v_t

            q1 = batch["rewards"] + self.config["agent"]["discount"] * batch["masks"] * next_v1_t
            q2 = batch["rewards"] + self.config["agent"]["discount"] * batch["masks"] * next_v2_t

        v1, v2 = self.value_outputs(batch["observations"], batch["value_goals"], use_target=False)
        v = 0.5 * (v1 + v2)
        loss1 = self.expectile_loss(advantage, q1 - v1, self.config["agent"]["expectile"]).mean()
        loss2 = self.expectile_loss(advantage, q2 - v2, self.config["agent"]["expectile"]).mean()
        loss = loss1 + loss2
        metrics = {
            "value_loss": loss,
            "v_mean": v.mean(),
            "v_max": v.max(),
            "v_min": v.min(),
        }
        return loss, metrics if tensor_metrics else metrics_to_python(metrics)

    def low_actor_loss(self, batch: dict[str, torch.Tensor], *, tensor_metrics: bool = False) -> tuple[torch.Tensor, dict[str, float | torch.Tensor]]:
        with torch.no_grad():
            v1, v2 = self.value_outputs(batch["observations"], batch["low_actor_goals"])
            nv1, nv2 = self.value_outputs(batch["next_observations"], batch["low_actor_goals"])
            v = 0.5 * (v1 + v2)
            nv = 0.5 * (nv1 + nv2)
            advantage = nv - v
            weights = torch.exp(advantage * self.config["agent"]["low_alpha"]).clamp(max=100.0)

        goal_reps = self.goal_rep(batch["observations"], batch["low_actor_goals"])
        if not self.config["agent"]["low_actor_rep_grad"]:
            goal_reps = goal_reps.detach()
        low_state = self.networks["low_actor_state_encoder"](batch["observations"])
        dist = self.networks["low_actor"](low_state, goal_reps, validate_args=False if tensor_metrics else None)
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

    def high_actor_loss(self, batch: dict[str, torch.Tensor], *, tensor_metrics: bool = False) -> tuple[torch.Tensor, dict[str, float | torch.Tensor]]:
        with torch.no_grad():
            v1, v2 = self.value_outputs(batch["observations"], batch["high_actor_goals"])
            nv1, nv2 = self.value_outputs(batch["high_actor_targets"], batch["high_actor_goals"])
            v = 0.5 * (v1 + v2)
            nv = 0.5 * (nv1 + nv2)
            advantage = nv - v
            weights = torch.exp(advantage * self.config["agent"]["high_alpha"]).clamp(max=100.0)

        dist = self.networks["high_actor"](batch["observations"], batch["high_actor_goals"], validate_args=False if tensor_metrics else None)
        target = self.goal_rep(batch["observations"], batch["high_actor_targets"]).detach()
        log_prob = dist.log_prob(target)
        loss = -(weights * log_prob).mean()
        metrics = {
            "actor_loss": loss,
            "adv": advantage.mean(),
            "bc_log_prob": log_prob.mean(),
            "mse": ((dist.mode() - target) ** 2).mean(),
            "std": dist.scale_diag.mean(),
        }
        return loss, metrics if tensor_metrics else metrics_to_python(metrics)

    def update(self, batch: dict[str, Any]) -> dict[str, float]:
        batch = self.to_batch(batch)
        self.train()
        value_loss, value_metrics = self.value_loss(batch, tensor_metrics=True)
        low_actor_loss, low_metrics = self.low_actor_loss(batch, tensor_metrics=True)
        high_actor_loss, high_metrics = self.high_actor_loss(batch, tensor_metrics=True)
        total_loss = value_loss + low_actor_loss + high_actor_loss

        self.optimizers["agent"].zero_grad(set_to_none=True)
        total_loss.backward()
        self.optimizers["agent"].step()
        soft_update(self.networks["target_value"], self.networks["value"], self.config["agent"]["tau"])
        soft_update(
            self.networks["target_value_state_encoder"],
            self.networks["value_state_encoder"],
            self.config["agent"]["tau"],
        )
        self.steps += 1

        metrics = {"loss": total_loss}
        metrics.update({f"value/{key}": value for key, value in value_metrics.items()})
        metrics.update({f"low_actor/{key}": value for key, value in low_metrics.items()})
        metrics.update({f"high_actor/{key}": value for key, value in high_metrics.items()})
        return metrics_to_python(metrics)

    @torch.no_grad()
    def sample_actions(
        self,
        observations: np.ndarray | torch.Tensor,
        goals: np.ndarray | torch.Tensor | None = None,
        *,
        temperature: float = 1.0,
    ) -> np.ndarray:
        if goals is None:
            raise ValueError("HIQL requires goals for action sampling.")
        self.eval()
        observations = self.prepare_observations(observations)
        goals = self.prepare_goals(goals)
        high_dist = self.networks["high_actor"](observations, goals, temperature=max(temperature, 1e-6))
        goal_reps = high_dist.mode() if temperature <= 0 else high_dist.sample()
        goal_reps = goal_reps / goal_reps.norm(dim=-1, keepdim=True).clamp_min(1e-6) * math.sqrt(goal_reps.shape[-1])
        low_state = self.networks["low_actor_state_encoder"](observations)
        low_dist = self.networks["low_actor"](low_state, goal_reps, temperature=max(temperature, 1e-6))
        actions = low_dist.mode() if temperature <= 0 else low_dist.sample()
        return actions.clamp(-1.0, 1.0).cpu().numpy()
