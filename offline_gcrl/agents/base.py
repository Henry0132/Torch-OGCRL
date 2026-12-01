from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from offline_gcrl.networks import GCEncoder, build_visual_encoder
from offline_gcrl.utils import to_device


def make_concat_gc_encoder_factory(encoder_name: str | None):
    if encoder_name is None:
        return None

    def factory():
        return GCEncoder(concat_encoder=build_visual_encoder(encoder_name))

    return factory


def _looks_like_image_batch(tensor: torch.Tensor) -> bool:
    return tensor.ndim >= 4


class BaseAgent(ABC):
    def __init__(self, config: dict[str, Any], device: str | torch.device):
        self.config = config
        self.device = torch.device(device)
        self.networks = nn.ModuleDict()
        self.optimizers: dict[str, torch.optim.Optimizer] = {}
        self.steps = 0
        self._observation_ndim: int | None = None
        self._goal_ndim: int | None = None

    def train(self) -> None:
        self.networks.train()

    def eval(self) -> None:
        self.networks.eval()

    def to_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        return to_device(batch, self.device, non_blocking=True)

    def finalize_setup(self, example_batch: dict[str, Any]) -> None:
        observations = torch.as_tensor(example_batch["observations"], device=self.device)
        goals = torch.as_tensor(example_batch.get("actor_goals", example_batch["observations"]), device=self.device)
        if _looks_like_image_batch(observations) and self.config.get("model", {}).get("encoder") is None:
            raise ValueError(
                "Image observations require `model.encoder` to be set, for example `model.encoder=impala`."
            )
        self._observation_ndim = observations.ndim
        self._goal_ndim = goals.ndim
        self.networks.to(self.device)

    def prepare_observations(self, observations: np.ndarray | torch.Tensor) -> torch.Tensor:
        tensor = to_device(observations, self.device)
        if self._observation_ndim is not None and tensor.ndim == self._observation_ndim - 1:
            tensor = tensor.unsqueeze(0)
        return tensor

    def prepare_goals(self, goals: np.ndarray | torch.Tensor | None) -> torch.Tensor | None:
        if goals is None:
            return None
        tensor = to_device(goals, self.device)
        if self._goal_ndim is not None and tensor.ndim == self._goal_ndim - 1:
            tensor = tensor.unsqueeze(0)
        return tensor

    def state_dict(self) -> dict[str, Any]:
        return {
            "networks": self.networks.state_dict(),
            "optimizers": {key: optimizer.state_dict() for key, optimizer in self.optimizers.items()},
            "steps": self.steps,
            "config": self.config,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.networks.load_state_dict(state_dict["networks"])
        for key, optimizer_state in state_dict.get("optimizers", {}).items():
            if key in self.optimizers:
                self.optimizers[key].load_state_dict(optimizer_state)
        self.steps = state_dict.get("steps", 0)

    def update(self, batch: dict[str, Any]) -> dict[str, float]:
        """One update, with Python scalars for interactive and existing callers."""
        metrics = self.update_tensors(batch)
        return dict(zip(metrics, torch.stack(list(metrics.values())).tolist()))

    @abstractmethod
    def update_tensors(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    @abstractmethod
    def sample_actions(
        self,
        observations: np.ndarray | torch.Tensor,
        goals: np.ndarray | torch.Tensor | None = None,
        *,
        temperature: float = 1.0,
    ) -> np.ndarray:
        raise NotImplementedError
