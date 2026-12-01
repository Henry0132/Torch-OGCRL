"""Forward diagnostics for the official TD-based agents."""
import jax.numpy as jnp


def forward_outputs(agent, batch, actor_rng):
    """Compute individual forward quantities with the released parameters."""
    cfg = agent.config
    obs, nxt = batch["observations"], batch["next_observations"]
    rewards, discount = batch["rewards"], cfg["discount"] * batch["masks"]
    actions, vg = batch["actions"], batch["value_goals"]
    get = agent.network.select
    value = get("value")
    current, following = value(obs, vg), value(nxt, vg)
    out = dict(value=current, next_value=following)
    if cfg["agent_name"] == "gciql":
        critic = get("critic")
        target = get("target_critic")(obs, vg, actions)
        out.update(critic=critic(obs, vg, actions), target_critic=target,
                   value_advantage=jnp.minimum(*target)-current, target_q=rewards+discount*following)
    else:
        target = get("target_value")(obs, vg)
        target_next = get("target_value")(nxt, vg)
        out.update(target_value=target, target_next_value=target_next,
                   value_advantage=rewards+discount*jnp.minimum(*target_next)-target.mean(axis=0),
                   target_q1=rewards+discount*target_next[0], target_q2=rewards+discount*target_next[1])

    def actor_values(prefix, dist, labels):
        return {prefix+"mean": dist.mode(), prefix+"std": dist.scale_diag, prefix+"log_prob": dist.log_prob(labels)}

    def awr(prefix, advantage, alpha):
        return {prefix+"advantage": advantage, prefix+"weights": jnp.minimum(jnp.exp(advantage * alpha), 100.)}

    if cfg["agent_name"] == "hiql":
        lg, hg, ht = (batch[key] for key in ("low_actor_goals","high_actor_goals","high_actor_targets"))
        goal_rep = get("goal_rep")(jnp.concatenate([obs, lg], axis=-1))
        high_target = get("goal_rep")(jnp.concatenate([obs, ht], axis=-1))
        out.update(goal_rep=goal_rep, high_target=high_target)
        out.update(actor_values("low_actor_", get("low_actor")(obs, goal_rep, goal_encoded=True), actions))
        out.update(actor_values("high_actor_", get("high_actor")(obs, hg), high_target))
        out.update(awr("low_", value(nxt, lg).mean(axis=0)-value(obs, lg).mean(axis=0), cfg["low_alpha"]))
        out.update(awr("high_", value(ht, hg).mean(axis=0)-value(obs, hg).mean(axis=0), cfg["high_alpha"]))
    else:
        ag = batch["actor_goals"]
        actor_dist = get("actor")(obs, ag)
        out.update(actor_values("actor_", actor_dist, actions))
        if cfg["agent_name"] == "gcivl":
            out.update(awr("", value(nxt, ag).mean(axis=0)-value(obs, ag).mean(axis=0), cfg["alpha"]))
        elif cfg["actor_loss"] == "awr":
            advantage = jnp.minimum(*get("critic")(obs, ag, actions))-value(obs, ag)
            out.update(awr("", advantage, cfg["alpha"]))
        else:
            q_actions = actor_dist.mode() if cfg["const_std"] else actor_dist.sample(seed=actor_rng)
            if not cfg["const_std"]:
                out["sample_noise"] = (q_actions-actor_dist.mode())/actor_dist.scale_diag
            out.update(q_actions=jnp.clip(q_actions,-1.,1.), q=jnp.minimum(*get("critic")(obs,ag,jnp.clip(q_actions,-1.,1.))))
    return out
