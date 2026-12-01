from __future__ import annotations

import csv
import random
from contextlib import contextmanager
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def to_device(value: Any, device: torch.device, *, non_blocking: bool = False) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=non_blocking)
    if isinstance(value, np.ndarray):
        tensor = torch.from_numpy(value)
        if tensor.dtype == torch.float64:
            tensor = tensor.float()
        return tensor.to(device, non_blocking=non_blocking)
    if isinstance(value, Mapping):
        return {key: to_device(item, device, non_blocking=non_blocking) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        converted = [to_device(item, device, non_blocking=non_blocking) for item in value]
        return type(value)(converted)
    return value


def soft_update(target: torch.nn.Module, source: torch.nn.Module, tau: float) -> None:
    with torch.no_grad():
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.data.mul_(1.0 - tau).add_(source_param.data, alpha=tau)


def clip_action(actions: torch.Tensor) -> torch.Tensor:
    """Clip actions with the reference's half-gradient at either boundary."""
    return torch.maximum(torch.minimum(actions, actions.new_tensor(1.0)), actions.new_tensor(-1.0))


@contextmanager
def freeze_parameters(*modules: torch.nn.Module | None):
    params: list[torch.nn.Parameter] = []
    original_flags: list[bool] = []
    for module in modules:
        if module is None:
            continue
        for parameter in module.parameters():
            params.append(parameter)
            original_flags.append(parameter.requires_grad)
            parameter.requires_grad_(False)
    try:
        yield
    finally:
        for parameter, requires_grad in zip(params, original_flags):
            parameter.requires_grad_(requires_grad)


def flatten_dict(data: Mapping[str, Any], prefix: str = "", sep: str = ".") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in data.items():
        full_key = f"{prefix}{sep}{key}" if prefix else key
        if isinstance(value, Mapping):
            flat.update(flatten_dict(value, prefix=full_key, sep=sep))
        else:
            flat[full_key] = value
    return flat


def average_metrics(metrics: list[dict[str, float]]) -> dict[str, float]:
    if not metrics:
        return {}
    keys = metrics[0].keys()
    return {key: float(np.mean([metric[key] for metric in metrics])) for key in keys}


class MetricAccumulator:
    """Average same-schema scalar metrics with one device transfer per window."""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.keys: tuple[str, ...] = ()
        self.total: torch.Tensor | None = None
        self.count = 0

    def __bool__(self) -> bool:
        return self.count > 0

    @torch.no_grad()
    def add(self, metrics: dict[str, torch.Tensor]) -> None:
        keys = self.keys or tuple(metrics)
        values = torch.stack([metrics[key] for key in keys])
        if values.device.type == "mps":  # Metal does not support a float64 sum.
            values = values.cpu()
        if self.total is None:
            self.keys = keys
            self.total = values.double()
        else:
            self.total.add_(values)
        self.count += 1

    def mean(self) -> dict[str, float]:
        if self.total is None:
            return {}
        return dict(zip(self.keys, (self.total / self.count).tolist()))


class CSVLogger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("w", newline="", encoding="utf-8")
        self.writer: csv.DictWriter[str] | None = None

    def log(self, row: Mapping[str, Any]) -> None:
        normalized = {key: _to_python_scalar(value) for key, value in row.items()}
        if self.writer is None:
            self.writer = csv.DictWriter(self.handle, fieldnames=list(normalized.keys()))
            self.writer.writeheader()
        self.writer.writerow(normalized)
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


def _to_python_scalar(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()
        return value.detach().cpu().numpy().tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value
