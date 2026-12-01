import os
from pathlib import Path
import pickle
import subprocess
import tempfile
import unittest

import numpy as np

from offline_gcrl.config import load_config
from offline_gcrl.dataset import build_dataset


class DatasetTest(unittest.TestCase):
    def fixture(self, visual=False):
        shape = (12, 5, 7, 3) if visual else (12, 2)
        obs = np.arange(np.prod(shape)).reshape(shape).astype(np.uint8 if visual else np.float32)
        return dict(observations=obs, actions=np.zeros((12, 2), dtype=np.float32),
                    terminals=np.isin(np.arange(12), [4, 5, 10, 11]),
                    valids=~np.isin(np.arange(12), [5, 11]))

    def test_disabled_augmentation_consumes_one_draw(self):
        cfg = load_config("configs/gcivl.yaml")
        a, b = build_dataset(self.fixture(), cfg), build_dataset(self.fixture(), cfg)
        idx = np.array([0, 4, 6, 10])
        np.random.seed(19)
        ba = a.sample(len(idx), indices=idx, evaluation=True)
        np.random.rand()
        after = np.random.rand()
        np.random.seed(19)
        bb = b.sample(len(idx), indices=idx, evaluation=False)
        self.assertEqual(after, np.random.rand())
        for k in ba:
            np.testing.assert_array_equal(ba[k], bb[k])

    def test_trajectory_and_stacking(self):
        cfg = load_config("configs/hiql.yaml", ["dataset.frame_stack=3", "dataset.subgoal_steps=2"])
        raw = self.fixture(visual=True)
        ds = build_dataset(raw, cfg)
        idx = np.array([0, 4, 6, 10])
        batch = ds.sample(len(idx), indices=idx, evaluation=True)
        np.testing.assert_array_equal(batch["observations"][0], np.concatenate([raw["observations"][0]]*3, axis=-1))
        np.testing.assert_array_equal(batch["observations"][2], np.concatenate([raw["observations"][6]]*3, axis=-1))
        np.testing.assert_array_equal(batch["next_observations"][:, :, :, -3:], raw["observations"][idx+1])
        for _ in range(10):
            self.assertTrue(raw["valids"][ds.dataset.get_random_indices(64)].all())

    @unittest.skipUnless(os.environ.get("OGBENCH_REFERENCE") and os.environ.get("OGBENCH_JAX_PYTHON"),
                         "Set OGBENCH_REFERENCE and OGBENCH_JAX_PYTHON for official dataset parity")
    def test_reference_batches(self):
        cases = []
        for algo in ("gcbc", "gcivl", "gciql", "hiql", "qrl", "crl"):
            for visual, aug, stack in ((False, 0., None), (True, 1., 2), (True, 0.5, None)):
                cfg = load_config(f"configs/{algo}.yaml")
                cfg["dataset"].update(frame_stack=stack, p_aug=aug)
                cases.append((self.fixture(visual), cfg))
        dataset_name = os.environ.get("OGBENCH_REAL_DATASET")
        if dataset_name:
            from offline_gcrl.envs import make_ogbench_env_and_datasets
            env, raw, _ = make_ogbench_env_and_datasets(dataset_name)
            env.close()
            for algo in ("gcbc", "gcivl", "gciql", "hiql", "qrl", "crl"):
                cases.append((raw, load_config(f"configs/{algo}.yaml", [f"env_name={dataset_name}"])))
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory)/"input.pkl", Path(directory)/"output.pkl"
            with source.open("wb") as f:
                pickle.dump(cases,f)
            reference=os.environ["OGBENCH_REFERENCE"]
            env=dict(os.environ, PYTHONPATH=f"{reference}/impls:{reference}",JAX_PLATFORMS="cpu")
            subprocess.run([os.environ["OGBENCH_JAX_PYTHON"],"tests/reference_dataset_case.py",str(source),str(output)],
                           env=env,check=True)
            with output.open("rb") as f:
                expected=pickle.load(f)
        for (raw,cfg), (batches, tail) in zip(cases,expected):
            dataset=build_dataset(raw,cfg)
            np.random.seed(11)
            for i, ref in enumerate(batches):
                batch=dataset.sample(8,evaluation=bool(i%2))
                self.assertEqual(set(batch),set(ref))
                for k in ref:
                    np.testing.assert_array_equal(batch[k],ref[k],err_msg=f"{cfg['agent']['name']}:{i}:{k}")
            np.testing.assert_array_equal(np.random.rand(5),tail)
