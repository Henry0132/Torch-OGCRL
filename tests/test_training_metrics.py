import copy
import unittest

import numpy as np
import torch

from offline_gcrl.agents import AGENTS
from offline_gcrl.config import load_config
from offline_gcrl.dataset import build_dataset
from offline_gcrl.utils import MetricAccumulator, set_seed


class TrainingMetricsTest(unittest.TestCase):
    def test_constant_size_window_and_partial_intervals(self):
        window = MetricAccumulator()
        for value in (1e9, 1.0, -1e9):
            window.add({"loss": torch.tensor(value), "actor/mse": torch.tensor(3.0)})
        self.assertEqual(window.mean(), {"loss": 1 / 3, "actor/mse": 3.0})
        window.clear()
        self.assertFalse(window)
        window.add({"loss": torch.tensor(10.0), "actor/mse": torch.tensor(7.0)})
        self.assertEqual(window.mean(), {"loss": 10.0, "actor/mse": 7.0})

    def assert_tree_equal(self, left, right):
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0, equal_nan=True)
        elif isinstance(left, dict):
            self.assertEqual(left.keys(),right.keys())
            for key in left:
                self.assert_tree_equal(left[key],right[key])
        elif isinstance(left, (list,tuple)):
            self.assertEqual(len(left),len(right))
            for a,b in zip(left,right):
                self.assert_tree_equal(a,b)
        else:
            self.assertEqual(left,right)

    def test_scalar_and_device_metrics_match_all_baselines(self):
        torch.set_num_threads(1)
        rng=np.random.default_rng(8)
        ids=np.arange(64)
        raw=dict(observations=rng.normal(size=(64,2)).astype(np.float32),
                 actions=rng.uniform(-1,1,size=(64,2)).astype(np.float32),
                 terminals=ids%16>=14,valids=ids%16!=15)
        for device in (["cpu","cuda"] if torch.cuda.is_available() else ["cpu"]):
            for name in AGENTS:
                with self.subTest(name=name,device=device):
                    config=load_config(f"configs/{name}.yaml",[
                        "model.actor_hidden_dims=[16]","model.value_hidden_dims=[16]"])
                    if name in {"qrl","crl"}:
                        config["agent"]["latent_dim"]=16
                    set_seed(0)
                    ds=build_dataset(raw,config)
                    batches=[ds.sample(12) for _ in range(3)]
                    old=AGENTS[name](batches[0],config,device)
                    new=AGENTS[name](batches[0],config,device)
                    new.load_state_dict(copy.deepcopy(old.state_dict()))
                    window=MetricAccumulator()
                    expected=[]
                    for step,batch in enumerate(batches):
                        set_seed(step+17)
                        scalars=old.update(batch)
                        set_seed(step+17)
                        tensors=new.update_tensors(batch)
                        self.assertEqual(scalars,{k:v.item() for k,v in tensors.items()})
                        self.assertTrue(all(not v.requires_grad and v.ndim==0 for v in tensors.values()))
                        expected.append(scalars)
                        window.add(tensors)
                        self.assert_tree_equal(old.state_dict(),new.state_dict())
                        for (_,p),(_,q) in zip(old.networks.named_parameters(),new.networks.named_parameters()):
                            self.assertEqual(p.grad is None,q.grad is None)
                            if p.grad is not None:
                                torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)
                    for k,v in window.mean().items():
                        self.assertAlmostEqual(v,np.mean([r[k] for r in expected]),places=7)
