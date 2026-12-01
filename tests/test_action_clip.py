import unittest
import torch

from offline_gcrl.utils import clip_action


class ActionClipTest(unittest.TestCase):
    def test_jax_clip_boundary_gradient(self):
        x = torch.tensor([-2., -1., -.5, 1., 2.], requires_grad=True)
        y = clip_action(x)
        torch.testing.assert_close(y, torch.tensor([-1., -1., -.5, 1., 1.]))
        y.sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([0., .5, 1., .5, 0.]))
