"""Mixout, fast dropout, and the controllers of rates added in 0.2.0."""
from __future__ import annotations

import math
import unittest

import torch.nn.functional as F
from _helpers import TestCase, mean_output, mlp, nn, torch, tr
from torchregularizer import schedulers as SC
from torchregularizer import stochastic as ST


def gaussian_expectation(function, mean: float, variance: float) -> torch.Tensor:
    """E[function(X)] for X ~ N(mean, variance), by the trapezoid rule in double precision."""
    std = math.sqrt(variance)
    grid = torch.linspace(mean - 12 * std, mean + 12 * std, 400001, dtype=torch.float64)
    density = torch.exp(-0.5 * ((grid - mean) / std) ** 2) / (std * math.sqrt(2 * math.pi))
    return torch.trapezoid(function(grid) * density, grid)


class TestMixout(TestCase):
    def test_function(self):
        weight, anchor = torch.randn(4, 6), torch.randn(4, 6)
        other = anchor + (weight - anchor) / 0.5
        for _ in range(10):
            mixed = ST.mixout(weight, anchor, 0.5)
            is_anchor = torch.isclose(mixed, anchor)
            is_other = torch.isclose(mixed, other)
            self.assertTrue(bool((is_anchor | is_other).all()))
            self.assertTrue(bool((is_anchor.all(dim=0) | is_other.all(dim=0)).all()))     # whole input units
        single = torch.stack([torch.isclose(ST.mixout(weight, anchor, 0.5, granularity="connection"), anchor)
                              for _ in range(10)])
        self.assertFalse(bool((single.all(dim=1) | (~single).all(dim=1)).all()))          # single weights
        dropped = ST.mixout(weight, torch.zeros(4, 6), 0.25, granularity="connection")
        self.assertTrue(bool((torch.isclose(dropped, torch.zeros(())) | torch.isclose(dropped, weight / 0.75)).all()))
        self.assertIs(ST.mixout(weight, anchor, 0.5, training=False), weight)
        self.assertIs(ST.mixout(weight, anchor, 0.0), weight)
        self.assertClose(ST.mixout(weight, weight, 0.7), weight)                          # at the anchor: no noise
        mean = torch.zeros(4, 6)
        for _ in range(6000):
            mean += ST.mixout(weight, anchor, 0.5) / 6000
        self.assertClose(mean, weight, atol=0.15)
        with self.assertRaises(ValueError):
            ST.mixout(weight, anchor, 1.0)
        with self.assertRaises(ValueError):
            ST.mixout(weight, anchor, 0.5, granularity="row")

    def test_gate_anchors_the_weight_it_is_attached_to(self):
        model = nn.Sequential(nn.Linear(6, 4))
        start = model[0].weight.detach().clone()
        tr.convert(model, tr.Mixout(0.7))
        layer = model[0]
        self.assertClose(layer.mask.anchor, start)
        self.assertFalse(layer.mask.anchor.requires_grad)
        self.assertTrue(any(name.endswith("anchor") for name in model.state_dict()))       # saved with the model
        self.assertEqual(len(tr.gate_parameters(model)), 0)
        x = torch.randn(8, 6)
        with torch.no_grad():
            self.assertClose(layer(x), F.linear(x, start, layer.bias))                    # nothing to mix yet
            layer.weight.add_(0.5)
            moved = F.linear(x, layer.weight, layer.bias)
            self.assertClose(mean_output(layer, x, 4000), moved, atol=0.12)               # unbiased in training
            self.assertFalse(torch.allclose(layer(x), moved))
            self.assertClose(layer.eval()(x), moved)                                      # the weight itself
            folded = tr.fold(model)
            self.assertIs(type(folded[0]), nn.Linear)
            self.assertClose(folded(x), moved)
            layer.mask.set_anchor(layer.weight)
            self.assertClose(layer.train()(x), moved, atol=1e-6)
        self.assertClose(layer.keep_probability(), 0.3)

    def test_arguments(self):
        self.assertEqual(tr.Mixout().p, 0.7)
        self.assertAlmostEqual(tr.Mixout(keep=0.2).p, 0.8)
        self.assertIn("granularity='unit'", repr(tr.Mixout()))
        with self.assertRaises(ValueError):
            tr.Mixout(1.0)
        with self.assertRaises(ValueError):
            tr.Mixout(granularity="row")
        with self.assertRaises(RuntimeError):
            tr.Mixout().set_anchor(torch.zeros(2, 2))
        self.assertIs(tr.get("mixout"), tr.Mixout)


class TestFastDropout(TestCase):
    def test_moments_by_hand(self):
        layer = tr.FastDropoutLinear(6, 4, p=0.2)
        x = torch.randn(5, 6)
        with torch.no_grad():
            mean, variance = layer(x)
            self.assertClose(mean, F.linear(0.8 * x, layer.weight, layer.bias), atol=1e-6)
            self.assertClose(variance, F.linear(0.8 * 0.2 * x * x, layer.weight ** 2), atol=1e-6)
            spread = torch.rand(5, 6)
            _, with_input = layer((x, spread))
            self.assertClose(with_input, F.linear(0.16 * x * x + 0.8 * spread, layer.weight ** 2), atol=1e-6)
            _, same = layer(x, spread)
            self.assertClose(same, with_input)
            ignoring = tr.FastDropoutLinear(6, 4, p=0.2, propagate_variance=False)
            ignoring.load_state_dict(layer.state_dict())
            self.assertClose(ignoring((x, spread))[1], variance, atol=1e-6)
            layer.eval()
            self.assertClose(layer(x)[0], mean)                                           # the same pass at test time
            self.assertClose(layer(x)[1], variance)

    def test_moments_against_sampled_masks(self):
        layer = tr.FastDropoutLinear(64, 3, p=0.3).double()
        x = torch.randn(64, dtype=torch.float64)
        with torch.no_grad():
            masks = torch.empty(60000, 64, dtype=torch.float64).bernoulli_(0.7)
            samples = F.linear(masks * x, layer.weight, layer.bias)
            mean, variance = layer(x[None])
            self.assertClose(mean[0], samples.mean(dim=0), atol=0.02)
            self.assertClose(variance[0], samples.var(dim=0), rtol=0.03, atol=0.0)

    def test_rectified_units(self):
        for mean, variance in ((0.4, 1.69), (-1.0, 0.25), (2.0, 0.01)):
            first = gaussian_expectation(F.relu, mean, variance)
            second = gaussian_expectation(lambda z: F.relu(z) ** 2, mean, variance)
            got_mean, got_variance = ST.fast_relu(torch.tensor(mean, dtype=torch.float64),
                                                  torch.tensor(variance, dtype=torch.float64))
            self.assertClose(got_mean, first, atol=1e-8)
            self.assertClose(got_variance, second - first ** 2, atol=1e-8)
        got_mean, got_variance = ST.fast_relu(torch.tensor([-1.0, 2.0]), torch.zeros(2))  # no variance: plain ReLU
        self.assertClose(got_mean, torch.tensor([0.0, 2.0]), atol=1e-6)
        self.assertClose(got_variance, torch.zeros(2), atol=1e-6)

    def test_sigmoid_approximations(self):
        mean, variance = torch.tensor(0.4, dtype=torch.float64), torch.tensor(1.69, dtype=torch.float64)
        first = gaussian_expectation(torch.sigmoid, 0.4, 1.69)
        second = gaussian_expectation(lambda z: torch.sigmoid(z) ** 2, 0.4, 1.69)
        got_mean, got_variance = ST.fast_sigmoid(mean, variance)
        self.assertClose(got_mean, first, atol=0.005)                                     # the paper's Eq. 7
        self.assertClose(got_variance, second - first ** 2, atol=0.015)                   # a rougher approximation
        self.assertClose(got_mean, torch.sigmoid(mean / torch.sqrt(1 + math.pi / 8 * variance)), atol=1e-12)
        sharp_mean, sharp_variance = ST.fast_sigmoid(mean, torch.zeros((), dtype=torch.float64))
        self.assertClose(sharp_mean, torch.sigmoid(mean), atol=1e-12)
        self.assertLess(sharp_variance.item(), 0.02)
        self.assertClose(ST.expected_log_sigmoid(mean, variance), gaussian_expectation(F.logsigmoid, 0.4, 1.69),
                         atol=0.03)
        self.assertClose(ST.expected_log_sigmoid(mean, torch.zeros((), dtype=torch.float64)), F.logsigmoid(mean),
                         atol=1e-12)

    def test_network_and_sampling(self):
        first, second = tr.FastDropoutLinear(20, 16, p=0.2), tr.FastDropoutLinear(16, 5, bias=False)
        self.assertEqual(second.p, 0.5)
        self.assertIsNone(second.bias)
        x = torch.randn(8, 20)
        mean, variance = second(ST.fast_relu(*first(x)))
        self.assertEqual(mean.shape, (8, 5))
        self.assertTrue(bool((variance >= 0).all()))
        logits = ST.sample_gaussian(mean, variance, samples=10)
        self.assertEqual(logits.shape, (10, 8, 5))
        F.cross_entropy(logits.flatten(0, 1), torch.randint(0, 5, (80,))).backward()
        self.assertIsNotNone(first.weight.grad)
        many = ST.sample_gaussian(torch.tensor([1.0, -2.0]), torch.tensor([4.0, 0.25]), samples=40000)
        self.assertClose(many.mean(dim=0), torch.tensor([1.0, -2.0]), atol=0.05)
        self.assertClose(many.std(dim=0), torch.tensor([2.0, 0.5]), atol=0.05)
        self.assertNotIsInstance(first, nn.Linear)
        model = tr.convert(nn.Sequential(first), tr.DropConnect(0.5))
        self.assertIs(model[0], first)                                                    # left alone by convert
        self.assertIn("p=0.2", repr(first))


class TestLossDrivenRate(TestCase):
    def sigmoid(self, value):
        return 1.0 / (1.0 + math.exp(-value))

    def test_rates_by_hand(self):
        layers = [tr.Dropout(0.5), tr.Dropout(0.5)]
        controller = SC.LossDrivenRate(layers)
        self.assertEqual([layer.p for layer in layers], [0.0, 0.0])                       # the warm-up starts at once
        rates = [controller.step(loss) for loss in (2.0, 1.5, 1.2, 1.1, 1.05, 1.2, 0.5)]
        expected = [0.0, 0.0, 0.0, self.sigmoid(0.7 * 0.1 - 0.5), self.sigmoid(0.7 * 0.05 - 0.5),
                    self.sigmoid(0.7 * -0.15 - 0.5), self.sigmoid(0.7 * 0.2 - 0.5)]       # the last change is clipped
        for got, want in zip(rates, expected):
            self.assertAlmostEqual(got, want, places=10)
        self.assertEqual(layers[0].p, rates[-1])
        self.assertEqual(layers[1].p, rates[-1])
        self.assertEqual(controller.epoch, 7)
        self.assertAlmostEqual(controller.delta, 0.2)
        self.assertIn("warmup=4", repr(controller))

    def test_the_rate_stays_in_a_narrow_band(self):
        controller = SC.LossDrivenRate(tr.Dropout(0.1), warmup=0)
        self.assertAlmostEqual(controller.rate, self.sigmoid(-0.5))
        low, high = self.sigmoid(-0.64), self.sigmoid(-0.36)
        for loss in torch.rand(200).mul(10).tolist():
            rate = controller.step(loss)
            self.assertTrue(low - 1e-12 <= rate <= high + 1e-12)
        free = SC.LossDrivenRate(tr.Dropout(0.1), warmup=0, clip=None)
        free.step(5.0)
        self.assertAlmostEqual(free.step(1.0), self.sigmoid(0.7 * 4.0 - 0.5))

    def test_weight_decay_rule(self):
        model = mlp()
        optimizer = torch.optim.SGD([{"params": model[0].parameters(), "weight_decay": 0.01},
                                     {"params": model[2].parameters()}], lr=0.1, weight_decay=0.1)
        controller = SC.LossDrivenRate(tr.Dropout(0.1), optimizer=optimizer, gamma=2.0)
        controller.step(1.0)
        controller.step(0.9)
        decays = [group["weight_decay"] for group in optimizer.param_groups]
        self.assertAlmostEqual(decays[0], 0.01 * (1 + 2.0 * 0.1))
        self.assertAlmostEqual(decays[1], 0.1 * (1 + 2.0 * 0.1))
        negative = SC.LossDrivenRate(tr.Dropout(0.1), optimizer=optimizer, gamma=-10.0)
        negative.step(1.0)
        negative.step(0.5)
        self.assertEqual([group["weight_decay"] for group in optimizer.param_groups], [0.0, 0.0])
        for options in ({"optimizer": optimizer}, {"gamma": 1.0}):
            with self.assertRaises(ValueError):
                SC.LossDrivenRate(tr.Dropout(0.1), **options)

    def test_state_and_arguments(self):
        layer = tr.Dropout(0.1)
        controller = SC.LossDrivenRate(layer, warmup=1)
        for loss in (1.0, 0.8, 0.75):
            controller.step(loss)
        copy_layer = tr.Dropout(0.1)
        restored = SC.LossDrivenRate(copy_layer, warmup=1)
        restored.load_state_dict(controller.state_dict())
        self.assertEqual(copy_layer.p, layer.p)
        self.assertEqual(restored.step(0.7), controller.step(0.7))
        with self.assertRaises(ValueError):
            SC.LossDrivenRate([])
        with self.assertRaises(AttributeError):
            SC.LossDrivenRate(nn.Linear(2, 2))
        with self.assertRaises(ValueError):
            SC.LossDrivenRate(layer, warmup=-1)
        with self.assertRaises(ValueError):
            SC.LossDrivenRate(layer, clip=0.0)
        other = nn.Dropout(0.3)
        SC.LossDrivenRate(other, warmup=0)
        self.assertAlmostEqual(other.p, self.sigmoid(-0.5))                               # any module with p
        self.assertIs(tr.get("cddr"), SC.LossDrivenRate)
        self.assertEqual(tr.available("schedule"), ["cddr"])


class TestComputeBudget(TestCase):
    def test_mean_rate_over_layers_and_steps(self):
        profile = SC.depth_profile(12, 0.6, "increasing")
        self.assertAlmostEqual(SC.compute_budget(profile), 0.3)
        self.assertAlmostEqual(SC.compute_budget([0.1, 0.2, 0.6]), 0.3)
        decreasing = SC.compute_budget(profile, SC.LinearSchedule(1.0, 0.0), 1000)
        self.assertAlmostEqual(decreasing, 0.25 * 0.6, delta=1e-3)                        # a quarter of the maximum
        self.assertAlmostEqual(SC.compute_budget(profile, SC.ConstantSchedule(0.5), 10), 0.15)
        with self.assertRaises(ValueError):
            SC.compute_budget([])
        with self.assertRaises(ValueError):
            SC.compute_budget(profile, SC.ConstantSchedule(1.0), 0)

    def test_cards(self):
        names = tr.available("stochastic")
        for name in ("mixout", "fast_dropout"):
            self.assertIn(name, names)
        self.assertEqual(len(names), 12)


if __name__ == "__main__":
    unittest.main()
