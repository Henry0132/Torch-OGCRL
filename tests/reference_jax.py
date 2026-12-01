"""Export official OGBench agent numerics in a separate JAX process.

The caller supplies one identical batch and a resolved Torch-OGCRL config.
No torch import is needed in the verification environment.
"""
import argparse
import importlib
import json

import jax
import numpy as np
from flax.traverse_util import flatten_dict


def official_config(name, local):
    module = importlib.import_module("agents." + name)
    cfg = module.get_config()
    for source in (local["agent"], local["model"], local["dataset"]):
        for key, value in source.items():
            if key in cfg:
                cfg[key] = tuple(value) if isinstance(value, list) else value
    return module, cfg


def forward_outputs(agent, batch, actor_rng):
    """Inspect the un-updated model on the same examples used by the loss."""
    select = agent.network.select
    name = agent.config["agent_name"]
    if name in ("gcivl", "gciql", "hiql"):
        from reference_jax_td import forward_outputs as td_forward
        return td_forward(agent, batch, actor_rng)
    obs, goals, actions = batch["observations"], batch["actor_goals"], batch["actions"]
    dist = select("actor")(obs, goals)
    out = dict(actor_mean=dist.mode(), actor_std=dist.scale_diag,
               log_prob=dist.log_prob(actions))
    if name == "qrl":
        value = select("value")
        v, phi, psi = value(obs, goals, info=True)
        out.update(value=v, phi=phi, psi=psi, value_goal=value(obs, batch["value_goals"]),
                   next_value=value(batch["next_observations"], goals),
                   d_pos=value(obs, batch["next_observations"]), lam=select("lam")())
        if agent.config["actor_loss"] == "ddpgbc":
            q_actions = dist.mode() if agent.config["const_std"] else dist.sample(seed=actor_rng)
            if not agent.config["const_std"]:
                out["sample_noise"] = (q_actions - dist.mode()) / dist.scale_diag
            q_actions = np.clip(q_actions, -1, 1)
            dyn = select("dynamics")
            pred_phi = phi + dyn(np.concatenate([phi, q_actions], axis=-1))
            out["q"] = -value(pred_phi, psi, is_phi=True)
            out["q_actions"] = q_actions
        else:
            advantage = out["value"] - out["next_value"]
            out["advantage"] = advantage
            out["weights"] = np.minimum(np.exp(np.asarray(advantage) * agent.config["alpha"]), 100.)
    if name == "crl":
        critic = select("critic")
        v, phi, psi = critic(obs, batch["value_goals"], actions, info=True)
        out.update(critic=v, phi=phi, psi=psi,
                   logits=np.einsum("ebd,ecd->bce", phi, psi) / np.sqrt(phi.shape[-1]))
        if agent.config["actor_loss"] == "awr":
            vfn = select("value")
            v, phi, psi = vfn(obs, batch["value_goals"], info=True)
            out.update(value=v, value_phi=phi, value_psi=psi,
                       value_logits=np.einsum("bd,cd->bc", phi, psi) / np.sqrt(phi.shape[-1]))
            advantage = np.asarray(critic(obs, goals, actions)).min(axis=0) - vfn(obs, goals)
            out["advantage"] = advantage
            out["weights"] = np.minimum(np.exp(np.asarray(advantage) * agent.config["alpha"]), 100.)
        else:
            q_actions = dist.mode() if agent.config["const_std"] else dist.sample(seed=actor_rng)
            if not agent.config["const_std"]:
                out["sample_noise"] = (q_actions - dist.mode()) / dist.scale_diag
            q_actions = np.clip(q_actions, -1, 1)
            out["q"] = np.asarray(critic(obs, goals, q_actions)).min(axis=0)
            out["q_actions"] = q_actions
    return out


def dump(args):
    with open(args.config) as file:
        module, config = official_config(args.agent, json.load(file))
    with np.load(args.batch, allow_pickle=False) as archive:
        batch = dict(archive)
    agent_class = getattr(module, args.agent.upper() + "Agent")
    agent = agent_class.create(args.seed, batch["observations"], batch["actions"], config)
    out = {}

    def tree(section, values):
        for path, value in flatten_dict(values).items():
            out[section + "/" + "/".join(path)] = np.asarray(value)

    tree("params", agent.network.params)
    if args.isolate_adam:
        adam = agent.network.opt_state[0]
        out["adam_count"] = np.asarray(adam.count)
        tree("adam_mu", adam.mu)
        tree("adam_nu", adam.nu)
        adam_step = jax.jit(lambda network, grads: network.apply_gradients(grads=grads))
    for step in range(1, args.steps + 1):
        prefix = f"step{step}"
        _, update_rng = jax.random.split(agent.rng)
        _, actor_rng = jax.random.split(update_rng)
        for key, value in forward_outputs(agent, batch, actor_rng).items():
            out[f"{prefix}/{key}"] = np.asarray(value)
        (loss, metrics), grads = jax.value_and_grad(agent.total_loss, argnums=1, has_aux=True)(
            batch, agent.network.params, rng=update_rng
        )
        out[f"{prefix}/loss"] = np.asarray(loss)
        tree(f"{prefix}/grad", grads)
        for key, value in metrics.items():
            out[f"{prefix}/metrics/{key}"] = np.asarray(value)

        if args.isolate_adam:
            # Isolate the official Adam call with the exact exported gradient, rather
            # than assuming an independently compiled full update uses that gradient.
            isolated = adam_step(agent.network, grads)
            adam = isolated.opt_state[0]
            tree(f"{prefix}/isolated_params", isolated.params)
            tree(f"{prefix}/isolated_adam_mu", adam.mu)
            tree(f"{prefix}/isolated_adam_nu", adam.nu)
            out[f"{prefix}/isolated_adam_count"] = np.asarray(adam.count)

        # Use the actual released implementation for the optimizer and target update.
        agent, _ = agent.update(batch)
        tree(f"{prefix}/params", agent.network.params)
        adam = agent.network.opt_state[0]
        tree(f"{prefix}/adam_mu", adam.mu)
        tree(f"{prefix}/adam_nu", adam.nu)
        if args.isolate_adam:
            out[f"{prefix}/adam_count"] = np.asarray(adam.count)
    np.savez_compressed(args.output, **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", required=True)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--isolate-adam", action="store_true")
    dump(parser.parse_args())
