from pathlib import Path
import unittest

import numpy as np
import torch

from offline_gcrl.agents import AGENTS
from offline_gcrl.config import load_config
from offline_gcrl.utils import batch_to_device, to_device


ROOT = Path(__file__).resolve().parents[1]


class BatchTransferTests(unittest.TestCase):
    def test_cpu_and_mixed_dtype_fallback(self):
        batch = {"observations": np.ones((3, 7), np.float64),
                 "indices": np.arange(3, dtype=np.int64), "mask": np.array([True, False])}
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            expected = to_device(batch, torch.device(device))
            actual = batch_to_device(batch, torch.device(device))
            for key in batch:
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        self.assertEqual(batch_to_device({}, torch.device("cpu")), {})

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA transfer test")
    def test_cuda_fields_shapes_values_and_host_buffer_lifetime(self):
        queued = []
        for index in range(40):
            source = {"vectors": np.full((7, 10), index, np.float32)[:, ::2],
                      "scalar": np.array(index, np.float32),
                      "empty": np.empty((0, 4), np.float32)}
            queued.append(batch_to_device(source, torch.device("cuda")))
        torch.cuda.synchronize()
        for index, batch in enumerate(queued):
            self.assertEqual(batch["vectors"].shape, (7, 5))
            self.assertEqual(batch["scalar"].shape, ())
            self.assertEqual(batch["empty"].shape, (0, 4))
            torch.testing.assert_close(batch["vectors"], torch.full((7, 5), float(index), device="cuda"), rtol=0, atol=0)
            self.assertEqual(batch["scalar"].item(), index)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA baseline equivalence test")
    def test_six_baseline_updates_match_original_transfer(self):
        rng = np.random.default_rng(37)
        batch = {key: rng.normal(size=(7, 6)).astype(np.float32) for key in (
            "observations", "next_observations", "actor_goals", "value_goals",
            "low_actor_goals", "high_actor_goals", "high_actor_targets")}
        batch.update(actions=rng.uniform(-1, 1, (7, 3)).astype(np.float32),
                     masks=np.ones(7, np.float32), rewards=-np.ones(7, np.float32))
        for name in ("gcbc", "gcivl", "gciql", "hiql", "qrl", "crl"):
            with self.subTest(agent=name):
                cfg = load_config(ROOT / ("configs/" + name + ".yaml"))
                for key in list(cfg["model"]):
                    if key.endswith("hidden_dims"):
                        cfg["model"][key] = [16, 16]
                reference = AGENTS[name](batch, cfg, "cuda")
                packed = AGENTS[name](batch, cfg, "cuda")
                reference.to_batch = lambda value: to_device(value, torch.device("cuda"))
                packed.networks.load_state_dict(reference.networks.state_dict(), strict=True)
                for _ in range(3):
                    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
                    a = reference.update(batch)
                    torch.set_rng_state(cpu_rng)
                    torch.cuda.set_rng_state(cuda_rng)
                    b = packed.update(batch_to_device(batch, torch.device("cuda")))
                    for key in a:
                        self.assertAlmostEqual(a[key], b[key], places=5)
                state = reference.networks.state_dict()
                error = max((state[key] - value).abs().max().item() for key, value in packed.networks.state_dict().items())
                self.assertLess(error, 2e-6)
                print(f"EVIDENCE packed batch {name}: 3 updates parameter max_abs={error:.9g}")


if __name__ == "__main__":
    unittest.main()
