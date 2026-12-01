import unittest
from importlib.resources import files

from offline_gcrl.config import load_config


class BenchmarkConfigTest(unittest.TestCase):
    def test_official_table_is_package_resource(self):
        self.assertTrue(files("offline_gcrl").joinpath("ogbench_v1.2.1.yaml").is_file())

    def test_medium_and_cube_overrides(self):
        options = {
            "pointmaze-medium-navigate-v0": (0.003, 0.0003, 0.03, 25),
            "antmaze-medium-navigate-v0": (0.3, 0.003, 0.1, 25),
            "cube-single-play-v0": (1.0, 0.3, 3.0, 10),
        }
        for env, (iql, qrl, crl, subgoals) in options.items():
            for algo, alpha in (("gciql",iql),("qrl",qrl),("crl",crl)):
                with self.subTest(env=env, algo=algo):
                    c=load_config(f"configs/{algo}.yaml",[f"env_name={env}"],official=True)
                    self.assertEqual(c["agent"]["alpha"],alpha)
                    self.assertEqual(c["eval"]["num_episodes"],50)
            h=load_config("configs/hiql.yaml",[f"env_name={env}"],official=True)
            self.assertEqual(h["dataset"]["subgoal_steps"],subgoals)

    def test_visual_and_explicit_override(self):
        c=load_config("configs/hiql.yaml",["env_name=visual-antmaze-medium-navigate-v0",
            "agent.batch_size=12","eval.num_episodes=7","train.train_steps=33"],official=True)
        self.assertEqual(c["model"]["encoder"],"impala_small")
        self.assertEqual(c["agent"]["batch_size"],12)
        self.assertEqual(c["eval"]["num_episodes"],7)
        self.assertEqual(c["train"]["train_steps"],33)
        self.assertTrue(c["train"]["save_checkpoints"])

    def test_all_release_profiles_match_reference_commands(self):
        import os
        import shlex
        from pathlib import Path
        import yaml
        reference=os.environ.get("OGBENCH_REFERENCE")
        if reference is None:
            self.skipTest("Set OGBENCH_REFERENCE for table comparison")
        cases=0
        for line in (Path(reference)/"impls/hyperparameters.sh").read_text().splitlines():
            if not line.startswith("python main.py "):
                continue
            args=dict(x[2:].split("=",1) for x in shlex.split(line)[2:])
            if args.get("agent.discrete")=="True":
                continue
            env=args.pop("env_name")
            algo=Path(args.pop("agent")).stem
            c=load_config(f"configs/{algo}.yaml",[f"env_name={env}"],official=True)
            self.assertEqual(c["env_name"],env)
            for k,v in args.items():
                if k=="eval_on_cpu":
                    self.assertEqual(c["eval"]["device"], "cpu" if v=="1" else None)
                elif k=="eval_episodes":
                    self.assertEqual(c["eval"]["num_episodes"],int(v))
                elif k=="eval_temperature":
                    self.assertEqual(c["eval"]["temperature"],float(v))
                elif k=="train_steps":
                    self.assertEqual(c["train"]["train_steps"],int(v))
                else:
                    field=k.split(".",1)[1]
                    section=("model" if field=="encoder" else "dataset"
                             if field.startswith("actor_p_") or field in ("p_aug","subgoal_steps") else "agent")
                    self.assertEqual(c[section][field],yaml.safe_load(v),f"{env}:{algo}:{field}")
            cases+=1
        self.assertEqual(cases,492)
