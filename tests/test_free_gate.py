"""The free gate and the relaxed Bernoulli sample."""
from __future__ import annotations

import unittest

import torch.nn.functional as F

from _helpers import TestCase, torch, tr


class TestRelaxedBernoulli(TestCase):
    def test_relaxed_bernoulli(self):
        from torchregularizer.adaptive import relaxed_bernoulli

        keep = torch.full((200, 200), 0.3)
        sample = relaxed_bernoulli(keep, temperature=0.05)
        self.assertTrue(bool(((sample >= 0) & (sample <= 1)).all()))
        self.assertAlmostEqual(float((sample > 0.5).float().mean()), 0.3, delta=0.02)


class TestFreeGate(TestCase):
    def test_initial_keep(self):
        layer = tr.MaskedLinear(6, 5, mask=tr.FreeGate(0.8))
        self.assertClose(layer.keep_probability(), torch.full((5, 6), 0.8), atol=1e-6)
        self.assertEqual(tuple(layer.mask.logit.shape), (5, 6))
        self.assertEqual(len(list(layer.mask.parameters())), 1)

    def test_trains_through_the_mask(self):
        layer = tr.MaskedLinear(6, 5, mask=tr.FreeGate()).train()
        layer(torch.randn(4, 6)).sum().backward()
        self.assertGreater(float(layer.mask.logit.grad.abs().sum()), 0.0)
        layer.eval()
        x = torch.randn(4, 6)
        self.assertClose(layer(x), F.linear(x, 0.5 * layer.weight, layer.bias), atol=1e-6)

    def test_the_mask_is_binary_in_training(self):
        layer = tr.MaskedLinear(30, 20, mask=tr.FreeGate(0.3)).train()
        mask = layer.mask.sample(layer.weight).detach()
        self.assertLess(float((mask - mask.round()).abs().max()), 1e-6)
        self.assertAlmostEqual(float(mask.mean()), 0.3, delta=0.08)

    def test_validation(self):
        with self.assertRaises(ValueError):
            tr.FreeGate(1.0)
        with self.assertRaises(RuntimeError):
            tr.FreeGate().keep_probability(torch.ones(2, 2))


if __name__ == "__main__":
    unittest.main()
