import hashlib
import json
import unittest

import numpy as np
import torch

from helpers import ROOT, batch, cases
from offline_gcrl.agents import AGENTS


class TrainingNumericsTests(unittest.TestCase):
    def test_three_updates_match_pristine_upstream(self):
        path = ROOT / "tests/fixtures/training_reference.npz"
        meta = json.loads(path.with_suffix(".json").read_text())
        self.assertEqual(meta["commit"], "68c81a4a971d8be1a136c276324e06942936ba4a")
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), meta["sha256"])
        with np.load(path) as reference:
            for label, cfg in meta["cases"].items():
                with self.subTest(case=label):
                    torch.manual_seed(123)
                    agent = AGENTS[cfg["agent"]["name"]](batch(), cfg, "cpu")
                    for key, value in agent.networks.state_dict().items():
                        torch.testing.assert_close(value, torch.from_numpy(reference[f"{label}/initial/{key}"]),
                                                   rtol=0, atol=0)
                    maximum = 0.0
                    for step in range(1, 4):
                        torch.manual_seed(1000 + step)
                        metrics = agent.update(batch())
                        expected_keys = {key.split(f"{label}/step{step}/metrics/", 1)[1]
                                         for key in reference.files if key.startswith(f"{label}/step{step}/metrics/")}
                        self.assertEqual(set(metrics), expected_keys)
                        for key, value in metrics.items():
                            self.assertIsInstance(value, float)
                            np.testing.assert_allclose(value, reference[f"{label}/step{step}/metrics/{key}"], atol=2e-6, rtol=2e-6)
                        for key, value in agent.networks.state_dict().items():
                            expected = torch.from_numpy(reference[f"{label}/step{step}/params/{key}"])
                            maximum = max(maximum, (value - expected).abs().max().item())
                            torch.testing.assert_close(value, expected, rtol=2e-6, atol=2e-6)
                    print(f"EVIDENCE upstream {label}: three updates max_abs={maximum:.9g}")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA synchronization test")
class TrainingTransferTests(unittest.TestCase):
    def test_six_agents_use_one_input_and_one_logging_transfer(self):
        for label, cfg in cases():
            with self.subTest(agent=label):
                agent = AGENTS[cfg["agent"]["name"]](batch(), cfg, "cuda")
                agent.update(batch())
                torch.cuda.synchronize()
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                        torch.profiler.ProfilerActivity.CUDA]) as prof:
                    agent.update(batch())
                    torch.cuda.synchronize()
                h2d = sum(e.count for e in prof.key_averages() if e.key.startswith("Memcpy HtoD"))
                d2h = sum(e.count for e in prof.key_averages() if e.key.startswith("Memcpy DtoH"))
                self.assertEqual(h2d, 1, (label, "input transfers", h2d))
                self.assertEqual(d2h, 1, (label, "logging transfers", d2h))
                print(f"EVIDENCE {label}: HtoD={h2d}, DtoH={d2h}")
