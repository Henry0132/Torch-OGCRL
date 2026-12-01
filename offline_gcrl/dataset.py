from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def _dataset_size(data: dict[str, np.ndarray]) -> int:
    return max(len(value) for value in data.values())


def _random_crop(images: np.ndarray, crop_offsets: np.ndarray, padding: int = 3) -> np.ndarray:
    padded = np.pad(images, ((0, 0), (padding, padding), (padding, padding), (0, 0)), mode="edge")
    height, width = images.shape[1:3]
    cropped = []
    for image, (h0, w0) in zip(padded, crop_offsets):
        cropped.append(image[h0 : h0 + height, w0 : w0 + width])
    return np.asarray(cropped)


class ReplayBuffer:
    """Compact replay dataset that can infer next observations when omitted."""

    def __init__(self, data: dict[str, np.ndarray]):
        if "observations" not in data:
            raise KeyError("Dataset must contain `observations`.")
        self.data = data
        self.size = _dataset_size(data)
        self.valid_indices = None
        if "valids" in data:
            self.valid_indices = np.flatnonzero(data["valids"] > 0)

    @classmethod
    def from_raw(cls, raw: Any) -> "ReplayBuffer":
        if isinstance(raw, ReplayBuffer):
            return raw
        if raw is None:
            raise ValueError("Raw dataset is None.")
        return cls({key: np.asarray(value) for key, value in raw.items()})

    def replace(self, **updates: np.ndarray) -> "ReplayBuffer":
        new_data = dict(self.data)
        new_data.update(updates)
        return ReplayBuffer(new_data)

    def get_random_indices(self, num_indices: int) -> np.ndarray:
        if self.valid_indices is not None:
            choices = np.random.randint(len(self.valid_indices), size=num_indices)
            return self.valid_indices[choices]
        return np.random.randint(self.size, size=num_indices)

    def get_subset(self, indices: np.ndarray) -> dict[str, np.ndarray]:
        batch = {key: value[indices] for key, value in self.data.items()}
        if "next_observations" not in batch:
            next_indices = np.minimum(indices + 1, self.size - 1)
            batch["next_observations"] = self.data["observations"][next_indices]
        return batch

    def sample(self, batch_size: int, indices: np.ndarray | None = None) -> dict[str, np.ndarray]:
        if indices is None:
            indices = self.get_random_indices(batch_size)
        return self.get_subset(indices)


@dataclass
class GCDataset:
    dataset: ReplayBuffer
    config: dict[str, Any]
    preprocess_frame_stack: bool = True

    def __post_init__(self) -> None:
        self.size = self.dataset.size
        self.terminal_locs = np.flatnonzero(self.dataset.data["terminals"] > 0)
        self.initial_locs = np.concatenate([[0], self.terminal_locs[:-1] + 1])
        if self.terminal_locs[-1] != self.size - 1:
            raise ValueError("Expected compact OGBench trajectories to end in terminal states.")

        dataset_cfg = self.config["dataset"]
        if not np.isclose(
            dataset_cfg["value_p_curgoal"] + dataset_cfg["value_p_trajgoal"] + dataset_cfg["value_p_randomgoal"], 1.0
        ):
            raise ValueError("Value goal probabilities must sum to 1.")
        if not np.isclose(
            dataset_cfg["actor_p_curgoal"] + dataset_cfg["actor_p_trajgoal"] + dataset_cfg["actor_p_randomgoal"], 1.0
        ):
            raise ValueError("Actor goal probabilities must sum to 1.")

        frame_stack = dataset_cfg.get("frame_stack")
        if frame_stack is not None:
            if "next_observations" in self.dataset.data:
                raise ValueError("Frame stacking expects compact datasets without `next_observations`.")
            if self.preprocess_frame_stack:
                stacked_observations = self.get_stacked_observations(np.arange(self.size))
                self.dataset = self.dataset.replace(observations=stacked_observations)

    def sample(
        self,
        batch_size: int,
        indices: np.ndarray | None = None,
        evaluation: bool = False,
    ) -> dict[str, np.ndarray]:
        dataset_cfg = self.config["dataset"]
        if indices is None:
            indices = self.dataset.get_random_indices(batch_size)

        batch = self.dataset.sample(batch_size, indices)
        if dataset_cfg.get("frame_stack") is not None:
            batch["observations"] = self.get_observations(indices)
            batch["next_observations"] = self.get_observations(indices + 1)

        value_goal_indices = self.sample_goals(
            indices,
            dataset_cfg["value_p_curgoal"],
            dataset_cfg["value_p_trajgoal"],
            dataset_cfg["value_p_randomgoal"],
            dataset_cfg["value_geom_sample"],
        )
        actor_goal_indices = self.sample_goals(
            indices,
            dataset_cfg["actor_p_curgoal"],
            dataset_cfg["actor_p_trajgoal"],
            dataset_cfg["actor_p_randomgoal"],
            dataset_cfg["actor_geom_sample"],
        )

        batch["value_goals"] = self.get_observations(value_goal_indices)
        batch["actor_goals"] = self.get_observations(actor_goal_indices)
        successes = (indices == value_goal_indices).astype(np.float32)
        batch["masks"] = 1.0 - successes
        batch["rewards"] = successes - (1.0 if dataset_cfg["gc_negative"] else 0.0)

        if dataset_cfg.get("p_aug") is not None and not evaluation and np.random.rand() < dataset_cfg["p_aug"]:
            self.augment(batch, ["observations", "next_observations", "value_goals", "actor_goals"])

        return batch

    def sample_goals(
        self,
        indices: np.ndarray,
        p_curgoal: float,
        p_trajgoal: float,
        p_randomgoal: float,
        geom_sample: bool,
    ) -> np.ndarray:
        del p_randomgoal
        batch_size = len(indices)
        random_goal_indices = self.dataset.get_random_indices(batch_size)
        final_state_indices = self.terminal_locs[np.searchsorted(self.terminal_locs, indices)]

        if geom_sample:
            offsets = np.random.geometric(p=1.0 - self.config["agent"]["discount"], size=batch_size)
            traj_goal_indices = np.minimum(indices + offsets, final_state_indices)
        else:
            distances = np.random.rand(batch_size)
            traj_goal_indices = np.round(
                np.minimum(indices + 1, final_state_indices) * distances
                + final_state_indices * (1.0 - distances)
            ).astype(np.int64)

        if p_curgoal == 1.0:
            return indices

        goal_indices = np.where(
            np.random.rand(batch_size) < p_trajgoal / (1.0 - p_curgoal),
            traj_goal_indices,
            random_goal_indices,
        )
        goal_indices = np.where(np.random.rand(batch_size) < p_curgoal, indices, goal_indices)
        return goal_indices

    def augment(self, batch: dict[str, np.ndarray], keys: list[str], padding: int = 3) -> None:
        sample = batch[keys[0]]
        crop_offsets = np.random.randint(0, 2 * padding + 1, size=(len(sample), 2))
        for key in keys:
            if batch[key].ndim == 4:
                batch[key] = _random_crop(batch[key], crop_offsets, padding=padding)

    def get_observations(self, indices: np.ndarray) -> np.ndarray:
        frame_stack = self.config["dataset"].get("frame_stack")
        clipped = np.minimum(indices, self.size - 1)
        if frame_stack is None or self.preprocess_frame_stack:
            return self.dataset.data["observations"][clipped]
        return self.get_stacked_observations(clipped)

    def get_stacked_observations(self, indices: np.ndarray) -> np.ndarray:
        frame_stack = self.config["dataset"]["frame_stack"]
        clipped = np.minimum(indices, self.size - 1)
        initial_state_indices = self.initial_locs[np.searchsorted(self.initial_locs, clipped, side="right") - 1]
        stacked = []
        for offset in reversed(range(frame_stack)):
            current_indices = np.maximum(clipped - offset, initial_state_indices)
            stacked.append(self.dataset.data["observations"][current_indices])
        return np.concatenate(stacked, axis=-1)


@dataclass
class HGCDataset(GCDataset):
    def sample(
        self,
        batch_size: int,
        indices: np.ndarray | None = None,
        evaluation: bool = False,
    ) -> dict[str, np.ndarray]:
        dataset_cfg = self.config["dataset"]
        if indices is None:
            indices = self.dataset.get_random_indices(batch_size)

        batch = self.dataset.sample(batch_size, indices)
        if dataset_cfg.get("frame_stack") is not None:
            batch["observations"] = self.get_observations(indices)
            batch["next_observations"] = self.get_observations(indices + 1)

        value_goal_indices = self.sample_goals(
            indices,
            dataset_cfg["value_p_curgoal"],
            dataset_cfg["value_p_trajgoal"],
            dataset_cfg["value_p_randomgoal"],
            dataset_cfg["value_geom_sample"],
        )
        batch["value_goals"] = self.get_observations(value_goal_indices)

        successes = (indices == value_goal_indices).astype(np.float32)
        batch["masks"] = 1.0 - successes
        batch["rewards"] = successes - (1.0 if dataset_cfg["gc_negative"] else 0.0)

        final_state_indices = self.terminal_locs[np.searchsorted(self.terminal_locs, indices)]
        low_goal_indices = np.minimum(indices + dataset_cfg["subgoal_steps"], final_state_indices)
        batch["low_actor_goals"] = self.get_observations(low_goal_indices)

        if dataset_cfg["actor_geom_sample"]:
            offsets = np.random.geometric(p=1.0 - self.config["agent"]["discount"], size=batch_size)
            high_traj_goal_indices = np.minimum(indices + offsets, final_state_indices)
        else:
            distances = np.random.rand(batch_size)
            high_traj_goal_indices = np.round(
                np.minimum(indices + 1, final_state_indices) * distances
                + final_state_indices * (1.0 - distances)
            ).astype(np.int64)
        high_traj_target_indices = np.minimum(indices + dataset_cfg["subgoal_steps"], high_traj_goal_indices)

        high_random_goal_indices = self.dataset.get_random_indices(batch_size)
        high_random_target_indices = np.minimum(indices + dataset_cfg["subgoal_steps"], final_state_indices)
        pick_random = np.random.rand(batch_size) < dataset_cfg["actor_p_randomgoal"]

        high_goal_indices = np.where(pick_random, high_random_goal_indices, high_traj_goal_indices)
        high_target_indices = np.where(pick_random, high_random_target_indices, high_traj_target_indices)

        batch["high_actor_goals"] = self.get_observations(high_goal_indices)
        batch["high_actor_targets"] = self.get_observations(high_target_indices)

        if dataset_cfg.get("p_aug") is not None and not evaluation and np.random.rand() < dataset_cfg["p_aug"]:
            self.augment(
                batch,
                [
                    "observations",
                    "next_observations",
                    "value_goals",
                    "low_actor_goals",
                    "high_actor_goals",
                    "high_actor_targets",
                ],
            )
        return batch


def build_dataset(raw_dataset: Any, config: dict[str, Any]) -> GCDataset | None:
    if raw_dataset is None:
        return None
    dataset = ReplayBuffer.from_raw(raw_dataset)
    dataset_type = config["dataset"]["type"].lower()
    preprocess = config["dataset"].get("preprocess_frame_stack", True)
    if dataset_type in {"gc", "gcdataset"}:
        return GCDataset(dataset=dataset, config=config, preprocess_frame_stack=preprocess)
    if dataset_type in {"hgc", "hgcdataset"}:
        return HGCDataset(dataset=dataset, config=config, preprocess_frame_stack=preprocess)
    raise ValueError(f"Unsupported dataset type: {config['dataset']['type']}")
