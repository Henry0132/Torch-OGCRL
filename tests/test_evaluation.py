import unittest

import numpy as np
import ogbench

from offline_gcrl.envs import EpisodeMonitor, reset_task


class EvaluationTest(unittest.TestCase):
    def test_paired_resets_preserve_relabel_rng(self):
        for name in ("pointmaze-medium-navigate-v0", "antmaze-medium-navigate-v0"):
            with self.subTest(env=name):
                env = EpisodeMonitor(ogbench.make_env_and_datasets(name, env_only=True))
                try:
                    np.random.seed(73)
                    expected = np.random.rand(4)
                    np.random.seed(73)
                    first, info_a = reset_task(env, 1, False, seed=1234)
                    second, info_b = reset_task(env, 1, False, seed=1234)
                    np.testing.assert_array_equal(first, second)
                    np.testing.assert_array_equal(info_a["goal"], info_b["goal"])
                    np.testing.assert_array_equal(np.random.rand(4), expected)
                finally:
                    env.close()
