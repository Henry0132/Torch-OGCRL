from __future__ import annotations

from typing import Any

import numpy as np
import torch

from offline_gcrl.utils import metrics_to_python
from offline_gcrl.agents.base import BaseAgent, make_concat_gc_encoder_factory
from offline_gcrl.networks import GCActor


class GCBCAgent(BaseAgent):
    def __init__(self, example_batch: dict[str, Any], config: dict[str, Any], device: str | torch.device):
        super().__init__(config, device)
        agent_cfg = config["agent"]
        model_cfg = config["model"]
        action_dim = example_batch["actions"].shape[-1]
        encoder_factory = make_concat_gc_encoder_factory(model_cfg.get("encoder"))
        actor = GCActor(
            hidden_dims=model_cfg["actor_hidden_dims"],
            action_dim=action_dim,
            gc_encoder=None if encoder_factory is None else encoder_factory(),
            const_std=agent_cfg["const_std"],
        )
        self.networks["actor"] = actor
        self.finalize_setup(example_batch)

        with torch.no_grad():
            batch = self.to_batch(example_batch)
            self.networks["actor"](batch["observations"], batch["actor_goals"])

        self.optimizers["actor"] = torch.optim.Adam(self.networks.parameters(), lr=agent_cfg["lr"])

    def update(self, batch: dict[str, Any]) -> dict[str, float]:
        batch = self.to_batch(batch)
        self.train()
        dist = self.networks["actor"](batch["observations"], batch["actor_goals"], validate_args=False)
        log_prob = dist.log_prob(batch["actions"])
        loss = -log_prob.mean()

        self.optimizers["actor"].zero_grad(set_to_none=True)
        loss.backward()
        self.optimizers["actor"].step()
        self.steps += 1

        metrics = {
            "loss": loss,
            "actor_loss": loss,
            "bc_log_prob": log_prob.mean(),
            "mse": ((dist.mode() - batch["actions"]) ** 2).mean(),
            "std": dist.scale_diag.mean(),
        }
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
