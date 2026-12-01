from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml


def _parse_override_value(raw: str) -> Any:
    return yaml.safe_load(raw)


def _set_nested(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    cursor = config
    for key in keys[:-1]:
        if key not in cursor or not isinstance(cursor[key], dict):
            cursor[key] = {}
        cursor = cursor[key]
    cursor[keys[-1]] = value


def apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    merged = deepcopy(config)
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Override must look like key=value, got: {override}")
        key, raw_value = override.split("=", 1)
        _set_nested(merged, key, _parse_override_value(raw_value))
    return merged


def load_config(path: str | Path, overrides: list[str] | None = None, *, official: bool = False) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config file must contain a mapping, got: {path}")
    if official:
        selected = apply_overrides(config, overrides or [])
        env, agent = selected["env_name"], selected["agent"]["name"]
        table_path = files("offline_gcrl").joinpath("ogbench_v1.2.1.yaml")
        table = yaml.safe_load(table_path.read_text(encoding="utf-8"))
        profile = table["profiles"][table["environments"][env]]
        defaults = {
            "train.save_checkpoints": True, "train.eval_at_start": True,
            "train.record_timing": True, "eval.device": "cpu", "eval.plot_value_map": False,
            "eval.num_tasks": None, "eval.video_episodes": 0, "eval.seed": None,
        }
        settings = {**defaults, **profile["common"], **profile["agents"].get(agent, {})}
        for key, value in settings.items():
            _set_nested(config, key, value)
    return apply_overrides(config, overrides or [])


def save_config(config: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def make_run_name(config: dict[str, Any]) -> str:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    algo = config["agent"]["name"]
    env_name = config["env_name"].replace("/", "-")
    return f"{algo}-{env_name}-{timestamp}"
