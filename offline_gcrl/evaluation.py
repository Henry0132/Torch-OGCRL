from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from offline_gcrl.envs import reset_task


def draw_maze(env: Any, ax=None):
    """Draw OGBench maze walls on a Matplotlib axes."""
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    if ax is None:
        ax = plt.gca()

    env_u = env.unwrapped
    maze_map = env_u.maze_map
    S = float(env_u._maze_unit)
    offset_x = float(env_u._offset_x)
    offset_y = float(env_u._offset_y)

    for i, row in enumerate(maze_map):
        for j, struct in enumerate(row):
            if struct == 1:
                x = j * S - offset_x - S / 2
                y = i * S - offset_y - S / 2
                rect = patches.Rectangle(
                    (x, y),
                    S,
                    S,
                    facecolor="grey",
                    edgecolor="none",
                    alpha=1.0,
                )
                ax.add_patch(rect)

    return ax


def _infer_agent_device(agent: Any) -> torch.device:
    networks = getattr(agent, "networks", {})
    for network in networks.values():
        try:
            return next(network.parameters()).device
        except StopIteration:
            continue
    return torch.device(getattr(agent, "device", "cpu"))


def _to_numpy_1d(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy().reshape(-1)


def _actor_mode_actions(agent: Any, obs_t: torch.Tensor, goal_t: torch.Tensor) -> torch.Tensor:
    dist = agent.networks["actor"](obs_t, goal_t)
    return dist.mode().clamp(-1.0, 1.0)


def _compute_agent_values(
    agent: Any,
    agent_name: str,
    obs_t: torch.Tensor,
    goal_t: torch.Tensor,
) -> tuple[np.ndarray, str]:
    agent_name = agent_name.lower()

    with torch.no_grad():
        if agent_name == "qrl":
            d = agent.networks["value"](obs_t, goal_t)
            return -_to_numpy_1d(d), "-d(s,g)"

        if agent_name == "hiql":
            v1, v2 = agent.value_outputs(obs_t, goal_t)
            return _to_numpy_1d((v1 + v2) / 2), "V(s,g)"

        if agent_name == "crl":
            if "value" in agent.networks:
                v = agent.networks["value"](obs_t, goal_t)
                return _to_numpy_1d(v), "V(s,g)"
            actions = _actor_mode_actions(agent, obs_t, goal_t)
            q1, q2 = agent.networks["critic"](obs_t, goal_t, actions=actions)
            return _to_numpy_1d(torch.minimum(q1, q2)), "Q(s,pi(s,g),g)"

        if agent_name == "gciql":
            actions = _actor_mode_actions(agent, obs_t, goal_t)
            q1, q2 = agent.networks["critic"](obs_t, goal_t, actions=actions)
            return _to_numpy_1d(torch.minimum(q1, q2)), "Q(s,pi(s,g),g)"

        if agent_name == "gcivl":
            v1, v2 = agent.networks["value"](obs_t, goal_t)
            return _to_numpy_1d((v1 + v2) / 2), "V(s,g)"

    raise ValueError(f"Unsupported agent_name: {agent_name}")


def _output_stem(output_path: str | Path) -> Path:
    path = Path(output_path)
    if path.suffix.lower() in {".png", ".pdf"}:
        path = path.with_suffix("")
    return path


def plot_value_function_grid(
    agent: Any,
    agent_name: str,
    task_id: int,
    env: Any,
    grid_size: int = 100,
    output_path: str | Path = "value_function",
    draw_maze_flag: bool = True,
    seed: int | None = None,
) -> None:
    import matplotlib.pyplot as plt
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    _, info = reset_task(env, task_id, False, seed)
    goal = info.get("goal")
    if goal is None:
        raise ValueError("Environment did not return goal information.")
    goal = np.asarray(goal, dtype=np.float32)

    env_u = env.unwrapped
    S = float(env_u._maze_unit)
    rows, cols = len(env_u.maze_map), len(env_u.maze_map[0])
    offset_x = float(env_u._offset_x)
    offset_y = float(env_u._offset_y)

    x_min = 0 * S - offset_x - S / 2
    x_max = cols * S - offset_x - S / 2
    y_min = 0 * S - offset_y - S / 2
    y_max = rows * S - offset_y - S / 2

    x_values = np.linspace(x_min, x_max, grid_size)
    y_values = np.linspace(y_min, y_max, grid_size)
    X, Y = np.meshgrid(x_values, y_values)
    positions = np.stack([X.ravel(), Y.ravel()], axis=1).astype(np.float32)

    N = positions.shape[0]
    goal_remaining = goal[2:]
    observations = np.hstack([positions, np.tile(goal_remaining, (N, 1))]).astype(np.float32)
    goals = np.tile(goal.reshape(1, -1), (N, 1)).astype(np.float32)

    device = _infer_agent_device(agent)
    obs_t = torch.as_tensor(observations, dtype=torch.float32, device=device)
    goal_t = torch.as_tensor(goals, dtype=torch.float32, device=device)

    agent.eval()
    values, colorbar_label = _compute_agent_values(agent, agent_name, obs_t, goal_t)
    if values.shape[0] != N:
        raise ValueError(f"Expected {N} values, got {values.shape[0]}.")

    value_grid = values.reshape(grid_size, grid_size)
    finite_values = value_grid[np.isfinite(value_grid)]
    if finite_values.size == 0:
        raise ValueError("Value grid contains no finite values.")

    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(
        value_grid,
        extent=[x_min, x_max, y_min, y_max],
        origin="lower",
        cmap="plasma",
        zorder=1,
    )
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4%", pad=0.05)
    fig.colorbar(im, cax=cax, label=colorbar_label)

    vmin = float(np.nanmin(finite_values))
    vmax = float(np.nanmax(finite_values))
    if vmax > vmin:
        contour_levels = np.linspace(vmin, vmax, 50)
        ax.contour(
            X,
            Y,
            value_grid,
            levels=contour_levels,
            colors="black",
            linewidths=0.5,
            zorder=2,
        )

    if draw_maze_flag:
        draw_maze(env, ax)
        for patch in ax.patches:
            patch.set_zorder(3)

    goal_position = goal[:2]
    ax.plot(goal_position[0], goal_position[1], "ro", markersize=10, label="Goal", zorder=4)

    ax.axis("off")
    ax.set_title(f"{agent_name} - Goal-Conditioned Value Map")
    ax.legend(loc="lower left")

    stem = _output_stem(output_path)
    stem.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(stem) + ".png", format="png", bbox_inches="tight", pad_inches=0, dpi=150)
    plt.savefig(str(stem) + ".pdf", format="pdf", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
