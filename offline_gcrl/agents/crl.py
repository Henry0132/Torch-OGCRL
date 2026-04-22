from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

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

    def contrastive_loss(self, batch: dict[str, torch.Tensor], module_name: str) -> tuple[torch.Tensor, dict[str, float]]:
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

        return loss, {
            "contrastive_loss": float(loss.item()),
            "v_mean": float(exp_v.mean().item()),
            "v_max": float(exp_v.max().item()),
            "v_min": float(exp_v.min().item()),
            "binary_accuracy": float(((logits_mean > 0) == identity.bool()).float().mean().item()),
            "categorical_accuracy": float(correct.float().mean().item()),
            "logits_pos": float(logits_pos.item()),
            "logits_neg": float(logits_neg.item()),
            "logits": float(logits_mean.mean().item()),
        }

    def actor_loss(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        dist = self.networks["actor"](batch["observations"], batch["actor_goals"])
        log_prob = dist.log_prob(batch["actions"])

        if self.config["agent"]["actor_loss"] == "awr":
            with torch.no_grad():
                v = self.networks["value"](batch["observations"], batch["actor_goals"])
                q1, q2 = self.networks["critic"](batch["observations"], batch["actor_goals"], actions=batch["actions"])
                advantage = torch.minimum(q1, q2) - v
                weights = torch.exp(advantage * self.config["agent"]["alpha"]).clamp(max=100.0)
            loss = -(weights * log_prob).mean()
            return loss, {
                "actor_loss": float(loss.item()),
                "adv": float(advantage.mean().item()),
                "bc_log_prob": float(log_prob.mean().item()),
                "mse": float(((dist.mode() - batch["actions"]) ** 2).mean().item()),
                "std": float(dist.scale_diag.mean().item()),
            }

        if self.config["agent"]["actor_loss"] != "ddpgbc":
            raise ValueError(f"Unsupported actor loss: {self.config['agent']['actor_loss']}")

        q_actions = dist.mode().clamp(-1.0, 1.0) if self.config["agent"]["const_std"] else dist.rsample().clamp(-1.0, 1.0)
        with freeze_parameters(self.networks["critic"]):
            q1, q2 = self.networks["critic"](batch["observations"], batch["actor_goals"], actions=q_actions)
        q = torch.minimum(q1, q2)
        q_loss = -q.mean() / (q.abs().mean().detach() + 1e-6)
        bc_loss = -(self.config["agent"]["alpha"] * log_prob).mean()
        loss = q_loss + bc_loss
        return loss, {
            "actor_loss": float(loss.item()),
            "q_loss": float(q_loss.item()),
            "bc_loss": float(bc_loss.item()),
            "q_mean": float(q.mean().item()),
            "q_abs_mean": float(q.abs().mean().item()),
            "bc_log_prob": float(log_prob.mean().item()),
            "mse": float(((dist.mode() - batch["actions"]) ** 2).mean().item()),
            "std": float(dist.scale_diag.mean().item()),
        }

    def update(self, batch: dict[str, Any]) -> dict[str, float]:
        batch = self.to_batch(batch)
        self.train()
        critic_loss, critic_metrics = self.contrastive_loss(batch, "critic")
        if "value" in self.networks:
            value_loss, value_metrics = self.contrastive_loss(batch, "value")
        else:
            value_loss, value_metrics = torch.tensor(0.0, device=self.device), {}
        actor_loss, actor_metrics = self.actor_loss(batch)
        total_loss = critic_loss + value_loss + actor_loss

        self.optimizers["agent"].zero_grad(set_to_none=True)
        total_loss.backward()
        self.optimizers["agent"].step()
        self.steps += 1

        metrics = {"loss": float(total_loss.item())}
        metrics.update({f"critic/{key}": value for key, value in critic_metrics.items()})
        metrics.update({f"value/{key}": value for key, value in value_metrics.items()})
        metrics.update({f"actor/{key}": value for key, value in actor_metrics.items()})
        return metrics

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
