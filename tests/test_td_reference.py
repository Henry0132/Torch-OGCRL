"""Optional state and image fixed-batch JAX/PyTorch comparisons."""
from pathlib import Path
from unittest import mock
import json
import os
import unittest

import numpy as np
import torch

from offline_gcrl.networks import DiagGaussian
from reference_alignment import (actor_mapping, array_for, gc_encoder_mapping, impala_mapping,
                                 load_parameters, mlp_mapping, reference_available, run_reference)
from test_td_agents import construct, fixture

ATOL, RTOL = 1e-5, 1e-4


def td_mapping(agent, name):
    modules = agent.networks
    mapping = {}
    for key in ("actor", "low_actor", "high_actor"):
        if key in modules:
            mapping.update(actor_mapping(key, f"modules_{key}", modules[key]))
    for key in ("value","target_value","critic","target_critic"):
        if key not in modules:
            continue
        value = modules[key]
        prefix = f"modules_{key}"
        if hasattr(value,"q1"):
            for head, sub in enumerate(("q1","q2")):
                mapping.update(mlp_mapping(f"{key}.{sub}.value",prefix+"/value_net",
                                           getattr(value,sub).value,head=head))
        else:
            mapping.update(mlp_mapping(key+".value",prefix+"/value_net",value.value))
        mapping.update(gc_encoder_mapping(key+".gc_encoder",prefix+"/gc_encoder",value.gc_encoder))
    if name == "hiql":
        for index, layer in enumerate(modules["goal_rep"]):
            if hasattr(layer,"stacks"):
                mapping.update(impala_mapping(f"goal_rep.{index}",f"modules_goal_rep/layers_{index}",layer))
            elif hasattr(layer,"net"):
                mapping.update(mlp_mapping(f"goal_rep.{index}",f"modules_goal_rep/layers_{index}",layer))
        for key in ("value","target_value","low_actor"):
            encoder = modules[key+"_state_encoder"]
            if hasattr(encoder,"stacks"):
                mapping.update(impala_mapping(key+"_state_encoder",f"modules_{key}/gc_encoder/state_encoder",encoder))
    return mapping


def td_forward(agent,name,b,n):
    cfg=agent.config["agent"]
    modules=agent.networks
    obs,nxt=b["observations"],b["next_observations"]
    r,d=b["rewards"],cfg["discount"]*b["masks"]
    vg,ac=b["value_goals"],b["actions"]
    if name=="hiql":
        def value(s,g):
            return torch.stack(agent.value_outputs(s,g))
        def target(s,g):
            return torch.stack(agent.value_outputs(s,g,use_target=True))
    elif name=="gcivl":
        def value(s,g):
            return torch.stack(modules["value"](s,g))
        def target(s,g):
            return torch.stack(modules["target_value"](s,g))
    else:
        value=modules["value"]
    curr,following=value(obs,vg),value(nxt,vg)
    out=dict(value=curr,next_value=following)
    if name=="gciql":
        critic=torch.stack(modules["critic"](obs,vg,ac))
        target_critic=torch.stack(modules["target_critic"](obs,vg,ac))
        out.update(critic=critic,target_critic=target_critic,
                   value_advantage=target_critic.amin(0)-curr,target_q=r+d*following)
    else:
        t,tn=target(obs,vg),target(nxt,vg)
        out.update(target_value=t,target_next_value=tn,
                   value_advantage=r+d*tn.amin(0)-t.mean(0),target_q1=r+d*tn[0],target_q2=r+d*tn[1])

    def actor_values(prefix,dist,labels):
        return {prefix+"mean":dist.mode(),prefix+"std":dist.scale_diag,prefix+"log_prob":dist.log_prob(labels)}

    def awr(prefix,adv,alpha):
        return {prefix+"advantage":adv,prefix+"weights":(adv*alpha).exp().clamp(max=100.)}

    if name=="hiql":
        lg,hg,ht=(b[k] for k in ("low_actor_goals","high_actor_goals","high_actor_targets"))
        rep=agent.goal_rep(obs,lg)
        high_target=agent.goal_rep(obs,ht)
        out.update(goal_rep=rep,high_target=high_target)
        out.update(actor_values("low_actor_",modules["low_actor"](modules["low_actor_state_encoder"](obs),rep),ac))
        out.update(actor_values("high_actor_",modules["high_actor"](obs,hg),high_target))
        out.update(awr("low_",value(nxt,lg).mean(0)-value(obs,lg).mean(0),cfg["low_alpha"]))
        out.update(awr("high_",value(ht,hg).mean(0)-value(obs,hg).mean(0),cfg["high_alpha"]))
    else:
        ag=b["actor_goals"]
        dist=modules["actor"](obs,ag)
        out.update(actor_values("actor_",dist,ac))
        if name=="gcivl":
            out.update(awr("",value(nxt,ag).mean(0)-value(obs,ag).mean(0),cfg["alpha"]))
        elif cfg["actor_loss"]=="awr":
            out.update(awr("",torch.minimum(*modules["critic"](obs,ag,ac))-value(obs,ag),cfg["alpha"]))
        else:
            q_actions=dist.mode() if cfg["const_std"] else dist.mode()+dist.scale_diag*n
            q_actions=q_actions.clamp(-1.,1.)
            out.update(q_actions=q_actions,q=torch.minimum(*modules["critic"](obs,ag,q_actions)))
    return out


@unittest.skipUnless(reference_available(), "set OGBENCH_REFERENCE and OGBENCH_JAX_PYTHON for optional JAX parity")
class TDReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def compare_case(self,name,batch,overrides,device="cpu",steps=3,source="synthetic",realign=False):
        agent=construct(name,batch,device=device,overrides=overrides)
        archive=run_reference(name,batch,agent.config,steps=steps)
        mapping=td_mapping(agent,name)
        load_parameters(agent,archive,mapping)
        params=dict(agent.networks.named_parameters())
        optim=agent.optimizers["agent"]
        b=agent.to_batch(batch)
        errors={key:0. for key in ("forward","loss","gradient","online_update","target_update","adam_mu","adam_nu")}
        failures=[]
        details=[]
        per_step={}
        relative_errors={key:0. for key in errors}
        def check(category,actual,expected,label):
            actual=actual.detach().cpu().numpy() if torch.is_tensor(actual) else np.asarray(actual)
            expected=np.asarray(expected)
            # Constant std may be represented once by Distrax, and expanded by Torch.
            if label.endswith("_std"):
                expected = np.broadcast_to(expected, actual.shape)
            self.assertEqual(actual.shape, expected.shape, label)
            maximum=float(np.max(np.abs(actual-expected)))
            errors[category]=max(errors[category],maximum)
            now=per_step.setdefault(step,{key:0. for key in errors})
            now[category]=max(now[category],maximum)
            denominator=np.linalg.norm(expected.ravel().astype(np.float64))
            if denominator > 1e-8:
                relative_errors[category]=max(relative_errors[category],
                    float(np.linalg.norm((actual-expected).ravel().astype(np.float64))/denominator))
            differences=~np.isclose(actual,expected,atol=ATOL,rtol=RTOL)
            if differences.any():
                failures.append(f"{category} {label}: max abs={maximum:.6g}")
                index=np.unravel_index(np.argmax(np.where(differences,np.abs(actual-expected),-1)),actual.shape)
                detail=dict(category=category,label=label,index=[int(i) for i in index],torch=float(actual[index]),
                            jax=float(expected[index]),absolute=maximum)
                if category=="online_update":
                    key=label.split("/",1)[1]
                    detail.update(torch_gradient=float(params[key].grad[index]),
                                  jax_gradient=float(array_for(archive,f"{prefix}/grad",key,mapping)[index]),
                                  torch_adam_mu=float(optim.state[params[key]]["exp_avg"][index]),
                                  jax_adam_mu=float(array_for(archive,f"{prefix}/adam_mu",key,mapping)[index]))
                details.append(detail)
        for step in range(1,steps+1):
            prefix=f"step{step}"
            if realign and step > 1:
                # Disentangle accumulated roundoff from a single update at the
                # exact same reference parameters and Adam state.
                previous=f"step{step-1}"
                with torch.no_grad():
                    for key,param in params.items():
                        param.copy_(torch.as_tensor(array_for(archive,previous+"/params",key,mapping).copy(),device=device))
                        if not key.startswith("target_"):
                            for kind,slot in (("adam_mu","exp_avg"),("adam_nu","exp_avg_sq")):
                                optim.state[param][slot].copy_(torch.as_tensor(array_for(archive,previous+"/"+kind,key,mapping).copy(),device=device))
            noise=archive.get(prefix+"/sample_noise")
            n=None if noise is None else torch.as_tensor(noise,device=device)
            original_rsample=DiagGaussian.rsample
            def fixed_rsample(dist):
                return original_rsample(dist) if n is None else dist.mode()+dist.scale_diag*n
            with mock.patch.object(DiagGaussian,"rsample",fixed_rsample):
                with torch.no_grad():
                    for key,result in td_forward(agent,name,b,n).items():
                        check("forward",result,archive[f"{prefix}/{key}"],f"{step}/{key}")
                metrics=agent.update_tensors(batch)
            check("loss",metrics["loss"],archive[f"{prefix}/loss"],f"{step}/loss")
            for key,result in metrics.items():
                if key!="loss":
                    check("loss",result,archive[f"{prefix}/metrics/{key}"],f"{step}/{key}")
            for key,param in params.items():
                target=key.startswith("target_")
                grad=param.grad if param.grad is not None else torch.zeros_like(param)
                check("gradient",grad,array_for(archive,f"{prefix}/grad",key,mapping),f"{step}/{key}")
                check("target_update" if target else "online_update",param,
                      array_for(archive,f"{prefix}/params",key,mapping),f"{step}/{key}")
                if not target:
                    for kind,slot in (("adam_mu","exp_avg"),("adam_nu","exp_avg_sq")):
                        check(kind,optim.state[param][slot],array_for(archive,f"{prefix}/{kind}",key,mapping),f"{step}/{key}")
        record=dict(agent=name,device=device,source=source,overrides=overrides,steps=steps,errors=errors,
                    realigned_each_step=realign,per_step_errors=per_step,relative_l2_errors=relative_errors,
                    passed=not failures,failures=failures,failed_elements=details)
        print(json.dumps(record),flush=True)
        if os.environ.get("TD_REFERENCE_REPORT"):
            with Path(os.environ["TD_REFERENCE_REPORT"]).open("a") as f:
                f.write(json.dumps(record)+"\n")
        self.assertFalse(failures,"; ".join(failures[:15]))

    def test_state_agents(self):
        batch=fixture()
        for name,overrides in (
            ("gcivl",()),("gcivl",("agent.const_std=false",)),
            ("gciql",("agent.actor_loss=awr",)),("gciql",("agent.actor_loss=ddpgbc",)),
            ("gciql",("agent.actor_loss=ddpgbc","agent.const_std=false")),
            ("hiql",("agent.low_actor_rep_grad=false","model.rep_dim=3")),
            ("hiql",("agent.low_actor_rep_grad=true","model.rep_dim=3","agent.const_std=false")),
        ):
            with self.subTest(name=name,overrides=overrides):
                self.compare_case(name,batch,overrides)

    def test_visual_agents(self):
        batch=fixture(True)
        for name,overrides in (
            ("gcivl",("model.encoder=impala_debug",)),
            ("gciql",("model.encoder=impala_debug","agent.actor_loss=awr")),
            ("gciql",("model.encoder=impala_debug","agent.actor_loss=ddpgbc")),
            ("hiql",("model.encoder=impala_debug","agent.low_actor_rep_grad=false","model.rep_dim=3")),
            ("hiql",("model.encoder=impala_debug","agent.low_actor_rep_grad=true","model.rep_dim=3")),
        ):
            with self.subTest(name=name,overrides=overrides):
                self.compare_case(name,batch,overrides)

    @unittest.skipUnless(os.environ.get("TD_REALIGN_REFERENCE"),"set TD_REALIGN_REFERENCE for same-parameter diagnostic")
    def test_visual_same_parameter(self):
        batch=fixture(True)
        for name,overrides in (
            ("gcivl",("model.encoder=impala_debug",)),
            ("gciql",("model.encoder=impala_debug","agent.actor_loss=ddpgbc")),
            ("hiql",("model.encoder=impala_debug","agent.low_actor_rep_grad=true","model.rep_dim=3")),
        ):
            with self.subTest(name=name,overrides=overrides):
                self.compare_case(name,batch,overrides,realign=True)

    def real_cases(self, env_name, visual):
        from ogbench.utils import load_dataset
        from offline_gcrl.config import load_config
        from offline_gcrl.dataset import build_dataset

        # Use only the real cached validation file. No download or rollout.
        path = Path(os.environ.get("OGBENCH_DATASET_DIR", "~/.ogbench/data")).expanduser() / f"{env_name}-val.npz"
        raw = load_dataset(str(path), ob_dtype=np.uint8 if visual else np.float32, compact_dataset=True)
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        for name in ("gcivl","gciql","hiql"):
            overrides = []
            if visual:
                overrides += ["model.encoder=impala_debug","dataset.p_aug=0.5"]
            if name == "gciql":
                overrides += ["agent.alpha=0.3" if visual else "agent.alpha=0.003"]
            if name == "hiql":
                overrides += ["model.rep_dim=3",f"agent.low_actor_rep_grad={str(visual).lower()}"]
            config = load_config(f"configs/{name}.yaml",overrides)
            np.random.seed(0)
            batch = build_dataset(raw,config).sample(8)
            for device in devices:
                with self.subTest(name=name,env_name=env_name,device=device):
                    self.compare_case(name,batch,tuple(overrides),device=device,source=env_name+"-val",
                                      realign=bool(os.environ.get("TD_REALIGN_REFERENCE")))

    @unittest.skipUnless(os.environ.get("OGBENCH_REAL_DATASET"),"set OGBENCH_REAL_DATASET for real state parity")
    def test_real_state_agents(self):
        self.real_cases(os.environ["OGBENCH_REAL_DATASET"],visual=False)

    @unittest.skipUnless(os.environ.get("OGBENCH_REAL_DATASET") == "pointmaze-medium-navigate-v0",
                         "set OGBENCH_REAL_DATASET=pointmaze-medium-navigate-v0 for GCIQL Adam isolation")
    def test_gciql_identical_reference_gradient_adam(self):
        from ogbench.utils import load_dataset
        from offline_gcrl.config import load_config
        from offline_gcrl.dataset import build_dataset

        # Reproduce the failing real-state fixture, not an unrelated synthetic gradient.
        name = "gciql"
        env_name = os.environ["OGBENCH_REAL_DATASET"]
        path = Path(os.environ.get("OGBENCH_DATASET_DIR", "~/.ogbench/data")).expanduser() / f"{env_name}-val.npz"
        raw = load_dataset(str(path), ob_dtype=np.float32, compact_dataset=True)
        overrides = ("agent.alpha=0.003",)
        config = load_config(f"configs/{name}.yaml", overrides)
        np.random.seed(0)
        batch = build_dataset(raw, config).sample(8)
        agent = construct(name, batch, overrides=overrides)
        archive = run_reference(name, batch, agent.config, steps=3, isolate_adam=True)

        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            with self.subTest(device=device):
                agent = construct(name, batch, device=device, overrides=overrides)
                mapping = td_mapping(agent, name)
                load_parameters(agent, archive, mapping)
                optimizer = agent.optimizers["agent"]
                params = {key: p for key, p in agent.networks.named_parameters() if not key.startswith("target_")}
                self.assertEqual(set(params.values()), {p for group in optimizer.param_groups for p in group["params"]})
                errors = {}
                failures = []
                for step in range(1, 4):
                    prefix = f"step{step}/"
                    previous = "" if step == 1 else f"step{step-1}/"
                    count = int(archive[previous + "adam_count"])
                    self.assertEqual(count, step - 1)
                    # Restore identical pre-step state, including the official moments and count.
                    # Both optimizer calls consume the same archived reference gradient.
                    with torch.no_grad():
                        for key, param in params.items():
                            values = {
                                field: torch.from_numpy(array_for(archive, section, key, mapping).copy()).to(device)
                                for field, section in (("param", previous + "params"), ("grad", prefix + "grad"),
                                                       ("exp_avg", previous + "adam_mu"), ("exp_avg_sq", previous + "adam_nu"))
                            }
                            param.copy_(values["param"])
                            torch.testing.assert_close(param, values["param"], atol=0, rtol=0)
                            for value in values.values():
                                self.assertEqual(value.dtype, param.dtype)
                                self.assertEqual(value.shape, param.shape)
                            param.grad = values["grad"]
                            optimizer.state[param] = {"step": torch.tensor(float(count)),
                                                      "exp_avg": values["exp_avg"], "exp_avg_sq": values["exp_avg_sq"]}
                    optimizer.step()
                    step_errors = errors.setdefault(step, dict(online_update=0., adam_mu=0., adam_nu=0.,
                                                                reference_isolated_vs_native_params=0.))
                    for key, param in params.items():
                        state = optimizer.state[param]
                        self.assertEqual(int(state["step"]), int(archive[prefix + "isolated_adam_count"]))
                        for category, field, actual in (("online_update", "params", param),
                                                        ("adam_mu", "adam_mu", state["exp_avg"]),
                                                        ("adam_nu", "adam_nu", state["exp_avg_sq"])):
                            actual = actual.detach().cpu().numpy()
                            reference = array_for(archive, prefix + "isolated_" + field, key, mapping)
                            maximum = float(np.max(np.abs(actual - reference)))
                            step_errors[category] = max(step_errors[category], maximum)
                            if not np.allclose(actual, reference, atol=ATOL, rtol=RTOL):
                                failures.append(f"{step}/{key}/{category}: max abs={maximum:.6g}")
                        native = array_for(archive, prefix + "params", key, mapping)
                        isolated = array_for(archive, prefix + "isolated_params", key, mapping)
                        label = "reference_isolated_vs_native_params"
                        step_errors[label] = max(step_errors[label], float(np.max(np.abs(native - isolated))))
                record = dict(agent=name, device=device, source=env_name+"-val", overrides=overrides,
                              diagnostic="identical_reference_gradient_adam", steps=3, per_step_errors=errors,
                              passed=not failures, failures=failures)
                print(json.dumps(record), flush=True)
                if os.environ.get("TD_REFERENCE_REPORT"):
                    with Path(os.environ["TD_REFERENCE_REPORT"]).open("a") as f:
                        f.write(json.dumps(record)+"\n")
                self.assertFalse(failures, "; ".join(failures[:15]))

    @unittest.skipUnless(os.environ.get("OGBENCH_REAL_VISUAL_DATASET"),"set OGBENCH_REAL_VISUAL_DATASET for real visual parity")
    def test_real_visual_agents(self):
        self.real_cases(os.environ["OGBENCH_REAL_VISUAL_DATASET"],visual=True)


if __name__=="__main__":
    unittest.main()
