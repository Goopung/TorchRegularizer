"""Classical stochastic regularization: dropout family, DropConnect, noise, Monte Carlo dropout."""
from __future__ import annotations

import math
import unittest

import torch.nn.functional as F

from _helpers import TestCase, mean_output, mlp, nn, torch, tr


class TestDropout(TestCase):
    def test_inverted_equals_torch(self):
        x = torch.randn(64, 32)
        layer = tr.Dropout(0.3).train()
        torch.manual_seed(7)
        got = layer(x)
        torch.manual_seed(7)
        self.assertClose(got, F.dropout(x, 0.3, True))
        self.assertIs(layer.eval()(x), x)

    def test_expectation_scaling(self):
        x = torch.ones(200, 200)
        layer = tr.Dropout(0.3, scaling="expectation").train()
        out = layer(x)
        self.assertTrue(bool(((out == 0) | (out == 1)).all()))
        self.assertAlmostEqual(float(out.mean()), 0.7, delta=0.02)
        self.assertClose(layer.eval()(x), 0.7 * x)
        self.assertClose(layer.inference_scale(), 0.7)
        self.assertIsNone(tr.Dropout(0.3).inference_scale())

    def test_rates(self):
        self.assertAlmostEqual(tr.Dropout(keep=0.9).p, 0.1)
        self.assertClose(tr.Dropout(0.2).keep_probability(), 0.8)
        x = torch.randn(4, 4)
        self.assertClose(tr.Dropout(0.0, scaling="expectation").train()(x), x)
        self.assertClose(tr.Dropout(1.0).train()(x), torch.zeros(4, 4))
        with self.assertRaises(ValueError):
            tr.Dropout(0.1, keep=0.9)
        with self.assertRaises(ValueError):
            tr.Dropout(0.1, scaling="none")

    def test_gaussian(self):
        layer = tr.GaussianDropout(0.2).train()
        self.assertAlmostEqual(layer.alpha, 0.25)
        out = layer(torch.ones(400, 400))
        self.assertAlmostEqual(float(out.mean()), 1.0, delta=0.01)
        self.assertAlmostEqual(float(out.var()), 0.25, delta=0.01)
        x = torch.randn(3, 3)
        self.assertIs(layer.eval()(x), x)
        self.assertClose(layer.keep_probability(), 0.8)
        with self.assertRaises(ValueError):
            tr.GaussianDropout(1.0)

    def test_spatial_equals_torch(self):
        x = torch.randn(8, 6, 5, 5)
        layer = tr.SpatialDropout(0.4).train()
        torch.manual_seed(3)
        got = layer(x)
        torch.manual_seed(3)
        self.assertClose(got, F.dropout2d(x, 0.4, True))
        # whole channels are dropped
        dropped = (got == 0).flatten(2).all(dim=2)
        kept = (got != 0).flatten(2).all(dim=2)
        self.assertTrue(bool((dropped | kept).all()))
        x1 = torch.randn(8, 6, 10)
        torch.manual_seed(3)
        got = tr.SpatialDropout(0.4, dims=1).train()(x1)
        torch.manual_seed(3)
        self.assertClose(got, F.dropout1d(x1, 0.4, True))
        with self.assertRaises(ValueError):
            tr.SpatialDropout(0.4, dims=4)

    def test_alpha_equals_torch(self):
        x = torch.randn(64, 32)
        torch.manual_seed(3)
        got = tr.AlphaDropout(0.2).train()(x)
        torch.manual_seed(3)
        self.assertClose(got, F.alpha_dropout(x, 0.2, True))
        x4 = torch.randn(4, 6, 5, 5)
        torch.manual_seed(3)
        got = tr.FeatureAlphaDropout(0.2).train()(x4)
        torch.manual_seed(3)
        self.assertClose(got, F.feature_alpha_dropout(x4, 0.2, True))
        self.assertIs(tr.AlphaDropout(0.2).eval()(x), x)


class TestDropConnect(TestCase):
    def test_modern_shares_the_mask_over_the_batch(self):
        layer = tr.MaskedLinear(10, 6, mask=tr.DropConnect(0.5)).train()
        x = torch.randn(1, 10).expand(4, 10)
        out = layer(x)
        self.assertClose(out, out[:1].expand(4, 6))

    def test_modern_conventions(self):
        weight = torch.ones(300, 300)
        plain = tr.DropConnect(0.2)
        mask = plain.sample(weight)
        self.assertTrue(bool(((mask == 0) | (mask == 1)).all()))
        self.assertAlmostEqual(float(mask.mean()), 0.8, delta=0.01)
        self.assertClose(plain.expected(weight), 0.8)
        inverted = tr.DropConnect(0.2, scaling="inverted")
        mask = inverted.sample(weight)
        self.assertTrue(bool(((mask == 0) | (mask == 1.25)).all()))
        self.assertAlmostEqual(float(mask.mean()), 1.0, delta=0.02)
        self.assertClose(inverted.expected(weight), 1.0)
        self.assertClose(inverted.keep_probability(weight), 0.8)

    def test_modern_inference(self):
        layer = tr.MaskedLinear(10, 6, mask=tr.DropConnect(keep=0.6)).eval()
        x = torch.randn(4, 10)
        self.assertClose(layer(x), F.linear(x, 0.6 * layer.weight, layer.bias))
        layer = tr.MaskedLinear(10, 6, mask=tr.DropConnect(0.4, scaling="inverted")).eval()
        self.assertClose(layer(x), F.linear(x, layer.weight, layer.bias))

    def test_original_has_a_mask_per_example(self):
        layer = tr.MaskedLinear(40, 6, mask=tr.DropConnect(0.5, mode="original")).train()
        x = torch.randn(1, 40).expand(4, 40)
        out = layer(x)
        self.assertFalse(torch.allclose(out[0], out[1]))

    def test_original_masks_the_bias(self):
        layer = tr.MaskedLinear(4, 3, mask=tr.DropConnect(0.5, mode="original")).train()
        with torch.no_grad():
            layer.bias.fill_(2.0)
        out = layer(torch.zeros(4000, 4))
        self.assertTrue(bool(((out == 0) | (out == 2.0)).all()))
        self.assertAlmostEqual(out.mean().item(), 1.0, delta=0.05)

    def test_original_training_mean(self):
        layer = tr.MaskedLinear(6, 4, mask=tr.DropConnect(0.3, mode="original")).train()
        x = torch.randn(3, 6)
        average = mean_output(layer, x, 4000)
        self.assertClose(average, 0.7 * F.linear(x, layer.weight, layer.bias), atol=0.12)

    def test_original_inference_without_activation_is_the_mean(self):
        layer = tr.MaskedLinear(6, 4, mask=tr.DropConnect(0.3, mode="original")).eval()
        x = torch.randn(3, 6)
        self.assertClose(layer(x), 0.7 * F.linear(x, layer.weight, layer.bias))

    def test_original_inference_matches_the_gaussian_moments(self):
        keep = 0.6
        layer = tr.MaskedLinear(6, 4, mask=tr.DropConnect(keep=keep, mode="original", samples=40000, chunk=4000),
                                activation=nn.ReLU()).eval()
        x = torch.randn(3, 6)
        got = layer(x)
        mean = keep * F.linear(x, layer.weight, layer.bias)
        var = keep * (1 - keep) * F.linear(x * x, layer.weight ** 2, layer.bias ** 2)
        std = var.sqrt()
        # E[relu(N(mean, std^2))] in closed form
        ratio = mean / std
        normal = torch.distributions.Normal(0.0, 1.0)
        want = mean * normal.cdf(ratio) + std * torch.exp(normal.log_prob(ratio))
        self.assertClose(got, want, atol=0.02)
        # samples=0 falls back to the mean
        layer.mask.samples = 0
        self.assertClose(layer(x), F.relu(mean))

    def test_original_on_token_inputs(self):
        layer = tr.MaskedLinear(6, 4, mask=tr.DropConnect(0.3, mode="original")).train()
        self.assertEqual(tuple(layer(torch.randn(2, 5, 6)).shape), (2, 5, 4))

    def test_original_is_for_linear_layers(self):
        with self.assertRaises(NotImplementedError):
            tr.MaskedConv2d(3, 4, 3, mask=tr.DropConnect(0.5, mode="original"))
        with self.assertRaises(ValueError):
            tr.DropConnect(0.5, mode="classic")
        with self.assertRaises(ValueError):
            tr.DropConnect(0.5, mode="original", samples=-1)

    def test_keep_property(self):
        gate = tr.DropConnect(keep=0.9)
        self.assertAlmostEqual(gate.p, 0.1)
        self.assertAlmostEqual(gate.keep, 0.9)
        gate.p = 0.5                              # schedulers set p
        self.assertAlmostEqual(gate.keep, 0.5)


class TestNoise(TestCase):
    def test_activation_noise(self):
        layer = tr.GaussianActivationNoise(0.5).train()
        x = torch.zeros(300, 300)
        out = layer(x)
        self.assertAlmostEqual(float(out.mean()), 0.0, delta=0.01)
        self.assertAlmostEqual(float(out.std()), 0.5, delta=0.01)
        self.assertIs(layer.eval()(x), x)
        relative = tr.GaussianActivationNoise(0.5, relative=True).train()
        self.assertClose(relative(x), x)
        out = relative(torch.full((300, 300), 2.0))
        self.assertAlmostEqual(float(out.std()), 1.0, delta=0.02)
        self.assertIsNone(layer.keep_probability())
        with self.assertRaises(ValueError):
            tr.GaussianActivationNoise(-1.0)

    def test_weight_noise(self):
        layer = tr.MaskedLinear(6, 4, mask=tr.GaussianWeightNoise(0.3)).train()
        x = torch.randn(3, 6)
        self.assertFalse(torch.allclose(layer(x), layer(x)))
        average = mean_output(layer, x, 4000)
        layer.eval()
        self.assertClose(average, layer(x), atol=0.1)
        self.assertClose(layer(x), F.linear(x, layer.weight, layer.bias))
        w2 = layer.weight.detach() ** 2
        self.assertClose(layer.keep_probability(), w2 / (w2 + 0.09), atol=1e-6)

    def test_relative_weight_noise(self):
        gate = tr.GaussianWeightNoise(0.5, relative=True)
        weight = torch.ones(300, 300)
        mask = gate.sample(weight)
        self.assertAlmostEqual(float(mask.mean()), 1.0, delta=0.01)
        self.assertAlmostEqual(float(mask.std()), 0.5, delta=0.01)
        self.assertClose(gate.keep_probability(weight), 1.0 / 1.25)
        with self.assertRaises(RuntimeError):
            tr.GaussianWeightNoise(0.5).sample(weight)


class TestMonteCarlo(TestCase):
    def model(self):
        return nn.Sequential(nn.Linear(6, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Dropout(0.5), nn.Linear(16, 3))

    def test_modes(self):
        model = self.model().eval()
        with tr.mc_dropout(model):
            self.assertFalse(model[1].training)       # batch norm stays in evaluation mode
            self.assertTrue(model[3].training)        # dropout samples
            self.assertFalse(model.training)
        self.assertFalse(model[3].training)
        model.train()
        with tr.mc_dropout(model):
            self.assertFalse(model[1].training)
        self.assertTrue(model[1].training)
        self.assertTrue(model.training)

    def test_gated_layers_sample(self):
        model = tr.convert(mlp(), tr.DropConnect(0.5)).eval()
        x = torch.randn(4, 6)
        self.assertClose(model(x), model(x))
        draws = tr.mc_samples(model, x, samples=6)
        self.assertEqual(tuple(draws.shape), (6, 4, 3))
        self.assertFalse(torch.allclose(draws[0], draws[1]))
        self.assertFalse(model[0].mask.training)

    def test_predict(self):
        model = self.model().eval()
        x = torch.randn(5, 6)
        mean, std = tr.mc_predict(model, x, samples=30, transform=lambda z: z.softmax(-1))
        self.assertEqual(tuple(mean.shape), (5, 3))
        self.assertClose(mean.sum(-1), torch.ones(5), atol=1e-5)
        self.assertTrue(bool((std > 0).any()))
        mean, std = tr.mc_predict(model, x, samples=1)
        self.assertClose(std, torch.zeros(5, 3))
        with self.assertRaises(ValueError):
            tr.mc_samples(model, x, samples=0)

    def test_uncertainty_measures(self):
        # two passes that agree on a uniform prediction: entropy log 2, no epistemic part
        same = torch.full((2, 1, 2), 0.5)
        self.assertClose(tr.predictive_entropy(same), math.log(2.0), atol=1e-6)
        self.assertClose(tr.mutual_information(same), 0.0, atol=1e-6)
        # two confident passes that disagree: all of the uncertainty is epistemic
        apart = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]])
        self.assertClose(tr.predictive_entropy(apart), math.log(2.0), atol=1e-6)
        self.assertClose(tr.mutual_information(apart), math.log(2.0), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
