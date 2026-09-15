from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from offline_gcrl.utils import metrics_to_python
from offline_gcrl.agents.base import BaseAgent, make_concat_gc_encoder_factory
from offline_gcrl.networks import GCActor, GCBilinearValue, TwinGCBilinearCritic, build_visual_encoder
from offline_gcrl.utils import freeze_parameters


class CRLAgent(BaseAgent):
    def __init__(self, example_batch: dict[str, Any], config: dict[str, Any], device: str | torch.device):
        super().__init__(config, device)
        agent_cfg = config["agent"]
        model_cfg = config["model"]
        encoder_name = model_cfg.get("encoder")
        action_dim = example_batch["actions"].shape[-1]

        state_encoder_factory = None if encoder_name is None else (lambda: build_visual_encoder(encoder_name))
        goal_encoder_factory = None if encoder_name is None else (lambda: build_visual_encoder(encoder_name))
        self.networks["critic"] = TwinGCBilinearCritic(
            hidden_dims=model_cfg["value_hidden_dims"],
            latent_dim=agent_cfg["latent_dim"],
            state_encoder_factory=state_encoder_factory,
            goal_encoder_factory=goal_encoder_factory,
            layer_norm=agent_cfg["layer_norm"],
            value_exp=False,
        )
        if agent_cfg["actor_loss"] == "awr":
            self.networks["value"] = GCBilinearValue(
                hidden_dims=model_cfg["value_hidden_dims"],
                latent_dim=agent_cfg["latent_dim"],
                state_encoder=build_visual_encoder(encoder_name),
                goal_encoder=build_visual_encoder(encoder_name),
                layer_norm=agent_cfg["layer_norm"],
                value_exp=False,
            )

        actor_encoder_factory = make_concat_gc_encoder_factory(encoder_name)
        self.networks["actor"] = GCActor(
            hidden_dims=model_cfg["actor_hidden_dims"],
            action_dim=action_dim,
            gc_encoder=None if actor_encoder_factory is None else actor_encoder_factory(),
            const_std=agent_cfg["const_std"],
        )
        self.finalize_setup(example_batch)

        with torch.no_grad():
            batch = self.to_batch(example_batch)
            self.networks["critic"](batch["observations"], batch["value_goals"], actions=batch["actions"])
            self.networks["actor"](batch["observations"], batch["actor_goals"])
            if "value" in self.networks:
                self.networks["value"](batch["observations"], batch["actor_goals"])

        trainable = list(self.networks["critic"].parameters()) + list(self.networks["actor"].parameters())
        if "value" in self.networks:
            trainable += list(self.networks["value"].parameters())
        self.optimizers["agent"] = torch.optim.Adam(trainable, lr=agent_cfg["lr"])

    def contrastive_loss(self, batch: dict[str, torch.Tensor], module_name: str, *, tensor_metrics: bool = False) -> tuple[torch.Tensor, dict[str, float | torch.Tensor]]:
        batch_size = batch["observations"].shape[0]
        actions = batch["actions"] if module_name == "critic" else None
        value_fn = self.networks[module_name]
        v, phi, psi = value_fn(batch["observations"], batch["value_goals"], actions=actions, info=True)
        if phi.ndim == 2:
            phi = phi.unsqueeze(0)
            psi = psi.unsqueeze(0)
            v = v.unsqueeze(0)

        logits = torch.einsum("ebd,ecd->bce", phi, psi) / math.sqrt(phi.shape[-1])
        labels = torch.eye(batch_size, device=self.device).unsqueeze(-1).expand_as(logits)
        loss = F.binary_cross_entropy_with_logits(logits, labels)

        exp_v = v.exp()
        logits_mean = logits.mean(dim=-1)
        identity = torch.eye(batch_size, device=self.device)
        correct = logits_mean.argmax(dim=1) == torch.arange(batch_size, device=self.device)
        logits_pos = (logits_mean * identity).sum() / identity.sum()
        logits_neg = (logits_mean * (1.0 - identity)).sum() / (1.0 - identity).sum()

        metrics = {
            "contrastive_loss": loss,
            "v_mean": exp_v.mean(),
            "v_max": exp_v.max(),
            "v_min": exp_v.min(),
            "binary_accuracy": ((logits_mean > 0) == identity.bool()).float().mean(),
            "categorical_accuracy": correct.float().mean(),
            "logits_pos": logits_pos,
            "logits_neg": logits_neg,
            "logits": logits_mean.mean(),
        }
        return loss, metrics if tensor_metrics else metrics_to_python(metrics)

    def actor_loss(self, batch: dict[str, torch.Tensor], *, tensor_metrics: bool = False) -> tuple[torch.Tensor, dict[str, float | torch.Tensor]]:
        dist = self.networks["actor"](batch["observations"], batch["actor_goals"], validate_args=False if tensor_metrics else None)
        log_prob = dist.log_prob(batch["actions"])

        if self.config["agent"]["actor_loss"] == "awr":
            with torch.no_grad():
                v = self.networks["value"](batch["observations"], batch["actor_goals"])
                q1, q2 = self.networks["critic"](batch["observations"], batch["actor_goals"], actions=batch["actions"])
                advantage = torch.minimum(q1, q2) - v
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
        with freeze_parameters(self.networks["critic"]):
            q1, q2 = self.networks["critic"](batch["observations"], batch["actor_goals"], actions=q_actions)
        q = torch.minimum(q1, q2)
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
        critic_loss, critic_metrics = self.contrastive_loss(batch, "critic", tensor_metrics=True)
        if "value" in self.networks:
            value_loss, value_metrics = self.contrastive_loss(batch, "value", tensor_metrics=True)
        else:
            value_loss, value_metrics = batch["observations"].new_zeros(()), {}
        actor_loss, actor_metrics = self.actor_loss(batch, tensor_metrics=True)
        total_loss = critic_loss + value_loss + actor_loss

        self.optimizers["agent"].zero_grad(set_to_none=True)
        total_loss.backward()
        self.optimizers["agent"].step()
        self.steps += 1

        metrics = {"loss": total_loss}
        metrics.update({f"critic/{key}": value for key, value in critic_metrics.items()})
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
