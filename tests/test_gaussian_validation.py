import unittest
import torch
from offline_gcrl.networks import GCActor


class GaussianValidationTests(unittest.TestCase):
    def test_validation_opt_out_preserves_values_gradients_and_default_checks(self):
        actor = GCActor([16, 16], 3)
        observations, goals, actions = torch.randn(7, 6), torch.randn(7, 4), torch.randn(7, 3)
        checked = actor(observations, goals, temperature=0.7)
        unchecked = actor(observations, goals, temperature=0.7, validate_args=False)
        torch.testing.assert_close(checked.mode(), unchecked.mode(), rtol=0, atol=0)
        torch.testing.assert_close(checked.scale_diag, unchecked.scale_diag, rtol=0, atol=0)
        a, b = checked.log_prob(actions), unchecked.log_prob(actions)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        ga = torch.autograd.grad(a.mean(), tuple(actor.parameters()))
        gb = torch.autograd.grad(b.mean(), tuple(actor.parameters()))
        for left, right in zip(ga, gb):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        invalid = observations.clone()
        invalid[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            actor(invalid, goals)
        # The opt-out is scoped to the call; the following default call still checks.
        result = actor(invalid, goals, validate_args=False).log_prob(actions)
        self.assertTrue(torch.isnan(result).any())
        with self.assertRaises(ValueError):
            actor(invalid, goals)
