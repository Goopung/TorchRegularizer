"""Adaptive stochastic regularization: every method against the equations it implements."""
from __future__ import annotations

import math
import unittest

import torch.nn.functional as F

from _helpers import TestCase, mean_output, nn, torch, tr
from torchregularizer.adaptive.variational import kl_kingma, kl_molchanov


# ------------------------------------------------------------------------------- Standout
class TestStandout(TestCase):
    def test_inference_rule(self):
        layer = tr.Standout(nn.ReLU(), alpha=1.5, beta=-0.5).eval()
        z = torch.randn(7, 5)
        self.assertClose(layer(z), torch.relu(z) * torch.sigmoid(1.5 * z - 0.5))

    def test_training_masks_follow_the_probability(self):
        layer = tr.Standout(torch.ones_like, alpha=1.0, beta=0.0).train()
        z = torch.tensor([[-2.0, 0.0, 2.0]]).expand(20000, 3)
        out = layer(z)
        self.assertTrue(bool(((out == 0) | (out == 1)).all()))
        self.assertClose(out.mean(0), torch.sigmoid(z[0]), atol=0.02)

    def test_no_gradient_through_the_probability(self):
        layer = tr.Standout(nn.Identity()).eval()
        z = torch.randn(4, 3, requires_grad=True)
        layer(z).sum().backward()
        self.assertClose(z.grad, torch.sigmoid(z.detach()))

    def test_last_keep(self):
        layer = tr.Standout()
        self.assertIsNone(layer.keep_probability())
        z = torch.randn(6, 4)
        layer(z)
        self.assertClose(layer.keep_probability(), torch.sigmoid(z).mean(0))
        tokens = torch.randn(2, 5, 4)
        layer(tokens)
        self.assertClose(layer.keep_probability(), torch.sigmoid(tokens).mean(dim=(0, 1)))

    def test_as_the_gate_of_a_layer(self):
        model = nn.Sequential(nn.Linear(6, 8), tr.MaskedLinear(8, 3, mask=tr.Standout(nn.ReLU()))).eval()
        x = torch.randn(5, 6)
        z = model[0](x).detach()
        want = F.linear(torch.relu(z) * torch.sigmoid(z), model[1].weight, model[1].bias)
        self.assertClose(model(x), want)
        self.assertTrue(model[1].mask.input_dependent)
        self.assertEqual(model[1].mask.scaling, "expectation")
        self.assertClose(model[1].keep_probability(), torch.sigmoid(z).mean(0).expand(3, 8))
        # with the gate replaced by a constant, the activation of the layer remains
        with tr.fixed_gate(model, 0.5):
            fixed = model(x)
        self.assertClose(fixed, F.linear(torch.relu(z), 0.5 * model[1].weight, model[1].bias))

    def test_keep_probabilities_are_averaged_over_data(self):
        model = nn.Sequential(nn.Linear(6, 8), tr.MaskedLinear(8, 3, mask=tr.Standout(nn.ReLU())))
        with self.assertRaises(TypeError):
            tr.analysis.keep_probabilities(model)             # no forward pass yet and no data
        x = torch.randn(10, 6)
        z = model[0](x).detach()
        keeps = tr.analysis.keep_probabilities(model, data=[(x[:3],), (x[3:],)])
        self.assertClose(keeps["1"], torch.sigmoid(z).mean(0).expand(3, 8), atol=1e-6)
        self.assertTrue(model.training)

    def test_dense_layers_only(self):
        with self.assertRaises(NotImplementedError):
            tr.MaskedConv2d(3, 4, 3, mask=tr.Standout())


# ------------------------------------------------------------------------ Concrete Dropout
class TestConcreteDropout(TestCase):
    def test_initial_state(self):
        layer = tr.ConcreteDropout()
        self.assertClose(layer.p.detach(), 0.1, atol=1e-6)
        self.assertClose(layer.keep_probability(), 0.9, atol=1e-6)
        self.assertEqual(layer.temperature, 0.1)
        self.assertEqual(len(list(layer.parameters())), 1)
        x = torch.randn(4, 5)
        self.assertIs(layer.eval()(x), x)

    def test_relaxed_mask(self):
        p, t = 0.3, 0.1
        layer = tr.ConcreteDropout(init_p=p).train()
        with torch.no_grad():
            out = layer(torch.ones(500, 500))
        self.assertTrue(bool((out >= 0).all()))
        self.assertTrue(bool((out <= 1 / (1 - p) + 1e-5).all()))
        # mean of the relaxed keep indicator by quadrature
        u = (torch.arange(200000, dtype=torch.float64) + 0.5) / 200000
        drop = torch.sigmoid((math.log(p) - math.log1p(-p) + torch.log(u) - torch.log1p(-u)) / t)
        want = float((1 - drop).mean()) / (1 - p)
        self.assertAlmostEqual(float(out.mean()), want, delta=0.01)
        self.assertAlmostEqual(want, 1.0, delta=0.05)          # the relaxation is nearly unbiased

    def test_rate_is_trained(self):
        layer = tr.ConcreteDropout().train()
        layer(torch.randn(8, 5)).sum().backward()
        self.assertIsNotNone(layer.p_logit.grad)
        self.assertNotEqual(float(layer.p_logit.grad), 0.0)

    def test_penalty_formula(self):
        layer = tr.ConcreteDropout(weight_regularizer=1e-3, dropout_regularizer=1e-2, init_p=0.2)
        weight = torch.randn(7, 5)
        p = 0.2
        entropy = p * math.log(p) + (1 - p) * math.log(1 - p)
        want = 1e-2 * 5 * entropy + 1e-3 * float(weight.pow(2).sum()) / (1 - p)
        self.assertClose(layer.penalty(weight).detach(), want, atol=1e-6)

    def test_penalty_needs_the_input_size(self):
        layer = tr.ConcreteDropout(init_p=0.2, dropout_regularizer=1e-2)
        with self.assertRaises(RuntimeError):
            layer.penalty()
        layer(torch.randn(3, 5))
        p = 0.2
        entropy = p * math.log(p) + (1 - p) * math.log(1 - p)
        self.assertClose(layer.penalty().detach(), 1e-2 * 5 * entropy, atol=1e-7)

    def test_as_the_gate_of_a_layer(self):
        layer = tr.MaskedLinear(5, 7, mask=tr.ConcreteDropout(1e-3, 1e-2, init_p=0.2))
        self.assertEqual(layer.mask.module.input_dim, 5)
        want = layer.mask.module.penalty(layer.weight)
        self.assertClose(tr.penalty(layer).detach(), want.detach(), atol=1e-9)
        self.assertClose(layer.keep_probability(), torch.full((7, 5), 0.8), atol=1e-6)
        loss = layer(torch.randn(4, 5)).sum() + tr.penalty(layer)
        loss.backward()
        self.assertIsNotNone(layer.mask.module.p_logit.grad)
        self.assertEqual(layer.mask.distribution, "relaxed-bernoulli")

    def test_channel_wise(self):
        layer = tr.ConcreteDropout(channel_wise=True).train()
        self.assertAlmostEqual(layer.temperature, 2.0 / 3.0)
        x = torch.rand(4, 6, 5, 5) + 0.5
        with torch.no_grad():
            ratio = layer(x) / x
        self.assertClose(ratio, ratio[:, :, :1, :1].expand_as(ratio), atol=1e-5)
        self.assertGreater(float(ratio.flatten(2)[:, :, 0].std()), 0.0)

    def test_bound_to_a_convolution(self):
        layer = tr.MaskedConv2d(3, 4, 3, mask=tr.ConcreteDropout())
        self.assertTrue(layer.mask.module.channel_wise)
        self.assertAlmostEqual(layer.mask.module.temperature, 2.0 / 3.0)
        self.assertEqual(layer.mask.module.input_dim, 3)
        layer = tr.MaskedConv2d(3, 4, 3, mask=tr.ConcreteDropout(temperature=0.1))
        self.assertEqual(layer.mask.module.temperature, 0.1)

    def test_coefficients_from_the_prior(self):
        weight, dropout = tr.concrete_regularizers(1000, length_scale=1e-2, precision=2.0)
        self.assertAlmostEqual(weight, 1e-4 / 2000)
        self.assertAlmostEqual(dropout, 2 / 2000)
        self.assertAlmostEqual(tr.concrete_regularizers(1000, 1e-2, 2.0, classification=True)[1], 1 / 2000)
        with self.assertRaises(ValueError):
            tr.concrete_regularizers(0)

    def test_validation_and_repr(self):
        for value in (0.0, 1.0):
            with self.assertRaises(ValueError):
                tr.ConcreteDropout(init_p=value)
        self.assertIn("p=0.1", repr(tr.ConcreteDropout()))


# -------------------------------------------------------------------------- Guided Dropout
class TestGuidedDropout(TestCase):
    def strength(self, layer, values):
        with torch.no_grad():
            layer.strength.copy_(torch.as_tensor(values, dtype=layer.strength.dtype))

    def test_strength_multiplies_the_activation(self):
        layer = tr.GuidedDropout(5, p=0.4)
        self.assertEqual(tuple(layer.strength.shape), (5,))
        self.assertTrue(bool(((layer.strength >= 0) & (layer.strength <= 1)).all()))
        x = torch.randn(3, 5)
        self.assertClose(layer.eval()(x), x * layer.strength.detach())
        layer.train()
        layer.p = 0.0
        self.assertClose(layer(x), x * layer.strength.detach())

    def test_top_k(self):
        layer = tr.GuidedDropout(6, p=0.5, variant="top-k").train()
        self.strength(layer, [0.1, 0.9, 0.3, 0.8, 0.2, 0.7])
        keep = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
        self.assertClose(layer.keep_probability(), keep)
        x = torch.randn(4, 6)
        out = layer(x)
        self.assertClose(out, x * layer.strength.detach() * keep / 0.5)
        self.assertClose(layer(x), out)                              # deterministic
        self.assertTrue(bool(layer.active().all()))
        layer.rescale = False
        self.assertClose(layer(x), x * layer.strength.detach() * keep)

    def test_top_k_rounds_down(self):
        layer = tr.GuidedDropout(5, p=0.5, variant="top-k")
        self.strength(layer, [0.1, 0.9, 0.3, 0.8, 0.2])
        self.assertClose(layer.keep_probability(), torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0]))
        layer.p = 0.1                                                 # floor(5 * 0.1) = 0 nodes
        self.assertClose(layer.keep_probability(), torch.ones(5))

    def test_absolute_ranking(self):
        layer = tr.GuidedDropout(4, p=0.5, variant="top-k", absolute=True)
        self.strength(layer, [-0.9, 0.1, 0.8, -0.2])
        self.assertClose(layer.keep_probability(), torch.tensor([0.0, 1.0, 0.0, 1.0]))
        layer.absolute = False
        self.assertClose(layer.keep_probability(), torch.tensor([1.0, 0.0, 0.0, 1.0]))

    def test_dr_drops_among_the_active_nodes(self):
        n_inactive, n_active, p = 30, 20, 0.4
        layer = tr.GuidedDropout(n_inactive + n_active, p=p).train()
        values = torch.cat([torch.full((n_inactive,), 0.505), torch.linspace(0, 1, n_active)])
        self.strength(layer, values)
        active = layer.active()
        self.assertEqual(int(active.sum()), n_active)
        self.assertFalse(bool(active[:n_inactive].any()))
        keep = layer.keep_probability()
        self.assertClose(keep[:n_inactive], torch.ones(n_inactive))
        self.assertClose(keep[n_inactive:], torch.full((n_active,), 1 - p))
        layer.rescale = False
        with torch.no_grad():
            out = layer(torch.ones(4000, 50))
        kept = (out != 0).float()
        kept[:, n_inactive] = 1.0                                    # this node has strength 0
        self.assertTrue(bool((kept[:, :n_inactive] == 1).all()))
        self.assertClose(kept[:, n_inactive + 1:].mean(0), torch.full((n_active - 1,), 1 - p), atol=0.05)
        # a mask per example
        self.assertFalse(torch.equal(out[0], out[1]))

    def test_dr_rescaling(self):
        layer = tr.GuidedDropout(50, p=0.4).train()
        self.strength(layer, torch.cat([torch.full((30,), 0.505), torch.linspace(0, 1, 20)]))
        fraction = 1 - (20 / 50) * 0.4
        with torch.no_grad():
            out = layer(torch.ones(1, 50))
        self.assertClose(out[0, :30], layer.strength.detach()[:30] / fraction, atol=1e-6)

    def test_equal_strengths_are_all_active(self):
        layer = tr.GuidedDropout(8, p=0.3)
        self.strength(layer, torch.full((8,), 0.4))
        self.assertTrue(bool(layer.active().all()))

    def test_feature_maps(self):
        layer = tr.GuidedDropout(4, p=0.5, variant="top-k", feature_dim=1).train()
        self.strength(layer, [0.9, 0.1, 0.8, 0.2])
        out = layer(torch.ones(2, 4, 3, 3))
        self.assertTrue(bool((out[:, 0] == 0).all()))
        self.assertTrue(bool((out[:, 2] == 0).all()))
        self.assertClose(out[:, 1].detach(), torch.full((2, 3, 3), 0.1 / 0.5), atol=1e-6)

    def test_as_the_gate_of_a_layer(self):
        layer = tr.MaskedLinear(6, 3, mask=tr.GuidedDropout(p=0.5, variant="top-k"))
        guided = layer.mask.module
        self.assertEqual(tuple(guided.strength.shape), (6,))
        self.assertClose(layer.expected_mask(), guided.strength.detach().expand(3, 6))
        x = torch.randn(4, 6)
        layer.eval()
        self.assertClose(layer(x), F.linear(x * guided.strength, layer.weight, layer.bias).detach())
        layer.train()
        layer(x).sum().backward()
        self.assertIsNotNone(guided.strength.grad)
        self.assertEqual(len(tr.gate_parameters(layer)), 1)
        # the uniform control keeps the deterministic strength in place
        self.assertClose(layer.reference_scale(0.5), guided.strength.detach().expand(3, 6))
        conv = tr.MaskedConv2d(4, 2, 3, mask=tr.GuidedDropout(p=0.5))
        self.assertEqual(conv.mask.module.feature_dim, 1)
        self.assertEqual(tuple(conv(torch.randn(2, 4, 5, 5)).shape), (2, 2, 3, 3))

    def test_the_number_of_nodes_must_be_known(self):
        with self.assertRaises(RuntimeError):
            tr.GuidedDropout(p=0.5)(torch.randn(2, 3))
        with self.assertRaises(RuntimeError):
            tr.GuidedDropout(p=0.5).keep_probability()
        with self.assertRaises(ValueError):
            tr.MaskedLinear(6, 3, mask=tr.GuidedDropout(5, p=0.5))

    def test_validation(self):
        with self.assertRaises(ValueError):
            tr.GuidedDropout(4, variant="random")
        with self.assertRaises(ValueError):
            tr.GuidedDropout(4, bins=1)
        self.assertEqual(tr.GuidedDropout(4).p, 0.0)
        self.assertAlmostEqual(tr.GuidedDropout(4, keep=0.8).p, 0.2)


# --------------------------------------------------------------------- Variational Dropout
class TestVariationalDropout(TestCase):
    def test_kl_of_molchanov(self):
        log_alpha = torch.linspace(-8, 8, 33, dtype=torch.float64)
        kl = kl_molchanov(log_alpha)
        self.assertTrue(bool((kl > 0).all()))
        self.assertTrue(bool((kl[1:] < kl[:-1]).all()))               # decreasing in alpha
        self.assertLess(float(kl[-1]), 1e-3)                          # vanishes for large alpha
        k1, k2, k3 = 0.63576, 1.87320, 1.48695
        value = -(k1 / (1 + math.exp(-(k2 + k3 * 0.5))) - 0.5 * math.log1p(math.exp(-0.5)) - k1)
        self.assertClose(kl_molchanov(torch.tensor(0.5, dtype=torch.float64)), value, atol=1e-12)

    def test_kl_of_kingma(self):
        alpha = 0.5
        want = -(0.5 * math.log(alpha) + 1.16145124 * alpha - 1.50204118 * alpha ** 2 + 0.58629921 * alpha ** 3)
        self.assertClose(kl_kingma(torch.tensor(math.log(alpha), dtype=torch.float64)), want, atol=1e-12)

    def test_state(self):
        layer = tr.MaskedLinear(6, 4, mask=tr.VariationalDropout())
        gate = layer.mask
        self.assertEqual(tuple(gate.log_sigma2.shape), (4, 6))
        self.assertClose(gate.log_sigma2.detach(), torch.full((4, 6), -10.0))
        self.assertEqual([n for n, _ in gate.named_parameters()], ["log_sigma2"])
        self.assertEqual(gate.distribution, "gaussian")
        with self.assertRaises(RuntimeError):
            tr.VariationalDropout().log_alpha(torch.ones(2, 2))

    def test_log_alpha_and_keep(self):
        layer = tr.MaskedLinear(6, 4, mask=tr.VariationalDropout()).double()
        gate, w = layer.mask, layer.weight.detach()
        with torch.no_grad():
            gate.log_sigma2.copy_(torch.log(w.pow(2)) + 1.0)          # alpha = e everywhere
        self.assertClose(gate.log_alpha(layer.weight).detach(), torch.ones(4, 6), atol=1e-9)
        self.assertEqual(tuple(layer.keep_probability().shape), (4, 6))
        self.assertClose(layer.keep_probability(), 1 / (1 + math.e), atol=1e-9)
        with torch.no_grad():
            gate.log_sigma2.fill_(50.0)
        self.assertClose(gate.log_alpha(layer.weight).detach(), torch.full((4, 6), 8.0))
        with torch.no_grad():
            gate.log_sigma2.fill_(-50.0)
        self.assertClose(gate.log_alpha(layer.weight).detach(), torch.full((4, 6), -8.0))

    def test_local_reparameterisation_moments(self):
        layer = tr.MaskedLinear(6, 4, mask=tr.VariationalDropout()).train()
        with torch.no_grad():
            layer.mask.log_sigma2.fill_(math.log(0.04))
        x = torch.randn(3, 6)
        mean = F.linear(x, layer.weight, layer.bias).detach()
        variance = F.linear(x * x, torch.full((4, 6), 0.04))
        with torch.no_grad():
            draws = torch.stack([layer(x) for _ in range(4000)])
        self.assertClose(draws.mean(0), mean, atol=0.06)
        self.assertClose(draws.var(0), variance, rtol=0.2, atol=0.01)
        # the noise is drawn per example
        same = torch.randn(1, 6).expand(5, 6)
        out = layer(same)
        self.assertFalse(torch.allclose(out[0], out[1]))

    def test_weight_noise_is_shared_by_the_batch(self):
        layer = tr.MaskedLinear(6, 4, mask=tr.VariationalDropout(local_reparameterization=False)).train()
        with torch.no_grad():
            layer.mask.log_sigma2.fill_(math.log(0.04))
        same = torch.randn(1, 6).expand(5, 6)
        out = layer(same)
        self.assertClose(out, out[:1].expand(5, 4))
        self.assertFalse(torch.allclose(layer(same), out))
        average = mean_output(layer, same, 3000)
        self.assertClose(average, F.linear(same, layer.weight, layer.bias), atol=0.08)

    def test_pruning_at_inference(self):
        layer = tr.MaskedLinear(6, 4, mask=tr.VariationalDropout()).eval()
        gate, w = layer.mask, layer.weight.detach()
        prune = torch.zeros(4, 6, dtype=torch.bool)
        prune[0, :3] = True
        prune[2, 4] = True
        with torch.no_grad():
            gate.log_sigma2.copy_(torch.where(prune, torch.log(w.pow(2)) + 5.0, torch.full((4, 6), -10.0)))
        x = torch.randn(5, 6)
        self.assertClose(layer(x), F.linear(x, w * (~prune).float(), layer.bias))
        self.assertAlmostEqual(gate.sparsity(layer.weight), 4 / 24, places=6)
        self.assertClose(layer.expected_mask(), (~prune).float())
        gate.threshold = None
        self.assertClose(layer(x), F.linear(x, w, layer.bias))
        self.assertEqual(gate.sparsity(layer.weight), 0.0)

    def test_penalty(self):
        layer = tr.MaskedLinear(6, 4, mask=tr.VariationalDropout())
        want = kl_molchanov(layer.mask.log_alpha(layer.weight)).sum()
        self.assertClose(tr.penalty(layer).detach(), want.detach(), atol=1e-6)
        tr.penalty(layer).backward()
        self.assertGreater(float(layer.mask.log_sigma2.grad.abs().sum()), 0.0)
        self.assertGreater(float(layer.weight.grad.abs().sum()), 0.0)

    def test_kingma_variant(self):
        layer = tr.MaskedLinear(6, 4, mask=tr.VariationalDropout(kl="kingma", clip=(-8.0, 0.0)))
        want = kl_kingma(layer.mask.log_alpha(layer.weight)).sum()
        self.assertClose(tr.penalty(layer).detach(), want.detach(), atol=1e-6)

    def test_convolution(self):
        layer = tr.MaskedConv2d(3, 4, 3, mask=tr.VariationalDropout()).train()
        self.assertEqual(tuple(layer.mask.log_sigma2.shape), (4, 3, 3, 3))
        out = layer(torch.randn(2, 3, 6, 6))
        self.assertEqual(tuple(out.shape), (2, 4, 4, 4))
        (out.sum() + tr.penalty(layer)).backward()

    def test_validation(self):
        with self.assertRaises(ValueError):
            tr.VariationalDropout(kl="other")
        with self.assertRaises(ValueError):
            tr.VariationalDropout(clip=(1.0, 1.0))


# ------------------------------------------------------------------------------------- L0
class TestL0Gate(TestCase):
    def test_shapes_and_initialisation(self):
        unit = tr.MaskedLinear(6, 4, mask=tr.L0Gate()).mask
        self.assertEqual(tuple(unit.log_alpha.shape), (6,))
        self.assertClose(torch.sigmoid(unit.log_alpha.detach()), torch.full((6,), 0.5), atol=0.02)
        connection = tr.MaskedLinear(6, 4, mask=tr.L0Gate(granularity="connection", droprate_init=0.2)).mask
        self.assertEqual(tuple(connection.log_alpha.shape), (4, 6))
        self.assertClose(torch.sigmoid(connection.log_alpha.detach()), torch.full((4, 6), 0.8), atol=0.02)
        conv = tr.MaskedConv2d(3, 4, 3, mask=tr.L0Gate()).mask
        self.assertEqual(tuple(conv.log_alpha.shape), (3, 1, 1))

    def gate(self, log_alpha=0.0, **options):
        layer = tr.MaskedLinear(200, 150, mask=tr.L0Gate(granularity="connection", **options))
        with torch.no_grad():
            layer.mask.log_alpha.fill_(log_alpha)
        return layer

    def test_samples_are_hard_concrete(self):
        layer = self.gate()
        with torch.no_grad():
            z = layer.mask.sample(layer.weight)
        self.assertTrue(bool(((z >= 0) & (z <= 1)).all()))
        self.assertGreater(float((z == 0).float().mean()), 0.1)
        self.assertGreater(float((z == 1).float().mean()), 0.1)
        self.assertGreater(float(((z > 0) & (z < 1)).float().mean()), 0.3)

    def test_open_probability(self):
        for log_alpha in (-1.0, 0.0, 1.5):
            layer = self.gate(log_alpha)
            with torch.no_grad():
                z = layer.mask.sample(layer.weight)
                want = layer.mask.open_probability()
            self.assertClose(want, torch.sigmoid(torch.tensor(log_alpha - (2 / 3) * math.log(0.1 / 1.1))).item(),
                             atol=1e-6)
            self.assertAlmostEqual(float((z > 0).float().mean()), float(want[0, 0]), delta=0.015)

    def test_inference_gate(self):
        layer = self.gate(0.4).eval()
        want = min(1.0, max(0.0, 1 / (1 + math.exp(-0.4)) * 1.2 - 0.1))
        self.assertClose(layer.expected_mask(), torch.full((150, 200), want), atol=1e-6)
        x = torch.randn(3, 200)
        self.assertClose(layer(x), F.linear(x, want * layer.weight, layer.bias), atol=1e-5)
        # a closed and a fully open gate
        self.assertClose(self.gate(-6.0).expected_mask(), torch.zeros(150, 200))
        self.assertClose(self.gate(6.0).expected_mask(), torch.ones(150, 200))

    def test_equivalent_keep_probability(self):
        layer = self.gate(0.3)
        with torch.no_grad():
            z = torch.stack([layer.mask.sample(layer.weight) for _ in range(8)]).double()
        want = float(z.mean() ** 2 / z.pow(2).mean())
        self.assertClose(layer.keep_probability(), torch.full((150, 200), want), atol=0.01)

    def test_penalty_per_connection(self):
        layer = tr.MaskedLinear(6, 4, mask=tr.L0Gate(granularity="connection", penalty_weight=2.0,
                                                    weight_decay=0.1))
        gate = layer.mask
        open_prob = gate.open_probability().detach()
        want = (open_prob * (2.0 + 0.05 * layer.weight.detach().pow(2))).sum()
        self.assertClose(tr.penalty(layer).detach(), want, atol=1e-5)

    def test_penalty_per_unit(self):
        layer = tr.MaskedLinear(6, 4, mask=tr.L0Gate(penalty_weight=2.0, weight_decay=0.1))
        open_prob = layer.mask.open_probability().detach()
        want = (open_prob * (2.0 * 4 + 0.05 * layer.weight.detach().pow(2).sum(0))).sum()
        self.assertClose(tr.penalty(layer).detach(), want, atol=1e-5)
        conv = tr.MaskedConv2d(3, 4, 3, mask=tr.L0Gate())
        open_prob = conv.mask.open_probability().detach()
        self.assertClose(tr.penalty(conv).detach(), (open_prob * 4 * 9).sum(), atol=1e-5)

    def test_unit_gate_is_shared_by_the_weights_of_a_unit(self):
        layer = tr.MaskedLinear(6, 4, mask=tr.L0Gate()).train()
        mask = layer.mask.sample(layer.weight)
        self.assertEqual(tuple(mask.shape), (6,))
        keep = layer.keep_probability()
        self.assertClose(keep, keep[:1].expand(4, 6))
        self.assertEqual(layer.mask.granularity, "unit")

    def test_gradient_reaches_the_gate(self):
        layer = tr.MaskedLinear(6, 4, mask=tr.L0Gate()).train()
        (layer(torch.randn(8, 6)).pow(2).sum() + tr.penalty(layer)).backward()
        self.assertGreater(float(layer.mask.log_alpha.grad.abs().sum()), 0.0)

    def test_validation(self):
        for options in ({"granularity": "layer"}, {"droprate_init": 0.0}, {"gamma": 0.1}, {"zeta": 0.9}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                tr.L0Gate(**options)


# ----------------------------------------------------------------------- Targeted Dropout
class TestTargetedDropout(TestCase):
    def test_weight_level_targets(self):
        layer = tr.MaskedLinear(10, 6, mask=tr.TargetedDropout(gamma=0.35, alpha=0.5))
        target = layer.mask.targeted(layer.weight)
        self.assertEqual(tuple(target.shape), (6, 10))
        self.assertTrue(bool((target.sum(1) == 3).all()))                  # int(0.35 * 10)
        magnitude = layer.weight.detach().abs()
        for row in range(6):
            largest_targeted = magnitude[row][target[row]].max()
            smallest_other = magnitude[row][~target[row]].min()
            self.assertLessEqual(float(largest_targeted), float(smallest_other))

    def test_weight_level_masks(self):
        layer = tr.MaskedLinear(40, 30, mask=tr.TargetedDropout(gamma=0.5, alpha=0.3))
        gate = layer.mask
        target = gate.targeted(layer.weight)
        total = torch.zeros(30, 40)
        for _ in range(300):
            mask = gate.sample(layer.weight)
            self.assertTrue(bool(((mask == 0) | (mask == 1)).all()))       # no rescaling
            total += mask
        rate = total / 300
        self.assertTrue(bool((rate[~target] == 1).all()))
        self.assertAlmostEqual(float(rate[target].mean()), 0.7, delta=0.01)
        keep = layer.keep_probability()
        self.assertTrue(bool((keep[~target] == 1).all()))
        self.assertClose(keep[target], torch.full((int(target.sum()),), 0.7))

    def test_unit_level(self):
        layer = tr.MaskedLinear(10, 8, mask=tr.TargetedDropout(gamma=0.5, alpha=0.5, level="unit"))
        gate = layer.mask
        self.assertEqual(gate.granularity, "unit")
        target = gate.targeted(layer.weight)
        rows = target[:, 0]
        self.assertEqual(int(rows.sum()), 4)
        self.assertClose(target.float(), rows[:, None].expand(8, 10).float())
        norms = layer.weight.detach().norm(dim=1)
        self.assertLessEqual(float(norms[rows].max()), float(norms[~rows].min()))
        seen_dropped = False
        for _ in range(50):
            mask = gate.sample(layer.weight)
            self.assertClose(mask, mask[:, :1].expand(8, 10))              # whole units
            self.assertTrue(bool((mask[~rows] == 1).all()))
            seen_dropped = seen_dropped or bool((mask[rows] == 0).any())
        self.assertTrue(seen_dropped)

    def test_inference(self):
        layer = tr.MaskedLinear(10, 6, mask=tr.TargetedDropout(gamma=0.5, alpha=0.5)).eval()
        x = torch.randn(4, 10)
        self.assertClose(layer(x), F.linear(x, layer.weight, layer.bias))
        layer.mask.inference = "prune"
        kept = (~layer.mask.targeted(layer.weight)).float()
        self.assertClose(layer(x), F.linear(x, layer.weight * kept, layer.bias))
        self.assertClose(layer.expected_mask(), kept)

    def test_convolution(self):
        layer = tr.MaskedConv2d(4, 6, 3, mask=tr.TargetedDropout(gamma=0.5, alpha=1.0)).train()
        target = layer.mask.targeted(layer.weight)
        self.assertEqual(tuple(target.shape), (6, 4, 3, 3))
        self.assertTrue(bool((target.flatten(1).sum(1) == 18).all()))
        self.assertClose(layer.mask.sample(layer.weight), (~target).float())      # alpha = 1: all targets dropped
        unit = tr.MaskedConv2d(4, 6, 3, mask=tr.TargetedDropout(gamma=0.5, alpha=1.0, level="unit"))
        mask = unit.mask.sample(unit.weight)
        self.assertEqual(int((mask.flatten(1).sum(1) == 0).sum()), 3)

    def test_rates_can_be_scheduled(self):
        layer = tr.MaskedLinear(10, 6, mask=tr.TargetedDropout(gamma=0.0, alpha=0.5))
        self.assertFalse(bool(layer.mask.targeted(layer.weight).any()))
        scheduler = tr.RegularizationScheduler(layer.mask, tr.schedulers.LinearSchedule(0.0, 0.5), 11,
                                               attribute="gamma")
        for _ in range(10):
            scheduler.step()
        self.assertAlmostEqual(layer.mask.gamma, 0.5)
        self.assertTrue(bool((layer.mask.targeted(layer.weight).sum(1) == 5).all()))

    def test_validation(self):
        for options in ({"level": "layer"}, {"inference": "sample"}, {"gamma": 1.5}, {"alpha": -0.1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                tr.TargetedDropout(**options)


# -------------------------------------------------------------------- Dynamic DropConnect
class TestDynamicDropConnect(TestCase):
    def layer(self, **options):
        return tr.MaskedLinear(6, 4, mask=tr.DynamicDropConnect(**options))

    def test_first_step_is_unmasked(self):
        layer = self.layer().train()
        x = torch.randn(5, 6)
        self.assertFalse(bool(layer.mask.has_grad))
        self.assertClose(layer.mask.drop_probability(layer.weight), torch.zeros(4, 6))
        self.assertClose(layer(x), F.linear(x, layer.weight, layer.bias), atol=1e-6)

    def test_the_gradient_of_the_step_is_recorded(self):
        layer = self.layer().train()
        x = torch.randn(5, 6)
        layer(x).pow(2).sum().backward()
        self.assertTrue(bool(layer.mask.has_grad))
        self.assertClose(layer.mask.last_grad, layer.weight.grad)
        # zero_grad of the training loop does not erase the record
        recorded = layer.mask.last_grad.clone()
        layer.zero_grad()
        self.assertClose(layer.mask.last_grad, recorded)
        # evaluation does not touch it
        layer.eval()
        layer(x)
        self.assertClose(layer.mask.last_grad, recorded)

    def test_drop_probability_of_algorithm_1(self):
        layer = self.layer(p=0.2, p_grad=0.4, tau=0.5)
        grad = torch.randn(4, 6)
        layer.mask.observe(grad)
        v = grad.abs()
        z = (v - v.mean()) / (v.std() + 1e-9)
        s = 1 - torch.sigmoid(z)
        want = 0.2 + 0.4 * torch.where(s >= 0.5, s, torch.zeros_like(s))
        got = layer.mask.drop_probability(layer.weight)
        self.assertClose(got, want, atol=1e-6)
        # edges with a gradient above the layer mean keep the base rate; the others are dropped more often
        self.assertClose(got[v > v.mean()], torch.full((int((v > v.mean()).sum()),), 0.2), atol=1e-6)
        self.assertTrue(bool((got[v < v.mean()] >= 0.4 - 1e-6).all()))
        self.assertClose(layer.keep_probability(), 1 - want, atol=1e-6)

    def test_variants(self):
        grad = torch.randn(4, 6)
        v = grad.abs()
        layer = self.layer(p=0.2, p_grad=0.4, spread="variance")
        layer.mask.observe(grad)
        s = 1 - torch.sigmoid((v - v.mean()) / (v.var(unbiased=False) + 1e-9))
        want = 0.2 + 0.4 * torch.where(s >= 0.5, s, torch.zeros_like(s))
        self.assertClose(layer.mask.drop_probability(layer.weight), want, atol=1e-6)
        layer = self.layer(p=0.2, p_grad=0.4, drop="large")
        layer.mask.observe(grad)
        s = torch.sigmoid((v - v.mean()) / (v.std() + 1e-9))
        want = 0.2 + 0.4 * torch.where(s >= 0.5, s, torch.zeros_like(s))
        self.assertClose(layer.mask.drop_probability(layer.weight), want, atol=1e-6)
        layer = self.layer(p=0.9, p_grad=0.5)
        layer.mask.observe(grad)
        self.assertLessEqual(float(layer.mask.drop_probability(layer.weight).max()), 1.0)

    def test_mask_is_rescaled_by_the_realised_keep_fraction(self):
        layer = tr.MaskedLinear(60, 50, mask=tr.DynamicDropConnect(p=0.3, p_grad=0.5))
        layer.mask.observe(torch.randn(50, 60))
        mask = layer.mask.sample(layer.weight)
        kept = mask > 0
        fraction = float(kept.float().mean())
        self.assertClose(mask[kept], torch.full((int(kept.sum()),), 1 / fraction), atol=1e-4)
        self.assertAlmostEqual(float(mask.mean()), 1.0, delta=1e-5)
        self.assertLess(fraction, 0.7)                                  # more than the base rate is dropped

    def test_inference_uses_the_weights_as_they_are(self):
        layer = self.layer().eval()
        layer.mask.observe(torch.randn(4, 6))
        x = torch.randn(5, 6)
        self.assertClose(layer(x), F.linear(x, layer.weight, layer.bias))
        self.assertClose(layer.expected_mask(), torch.ones(4, 6))

    def test_dense_and_sparse_gradients(self):
        x = torch.randn(5, 6)
        column_sums = x.sum(0).expand(4, 6)
        dense = self.layer(p=0.5).train()
        dense.mask.observe(torch.randn(4, 6))
        dense(x).sum().backward()
        self.assertClose(dense.weight.grad, column_sums, atol=1e-5)      # every weight gets its gradient
        sparse = self.layer(p=0.5, dense_gradients=False).train()
        sparse.mask.observe(torch.randn(4, 6))
        torch.manual_seed(3)
        mask = sparse.mask.sample(sparse.weight)
        torch.manual_seed(3)
        sparse(x).sum().backward()
        self.assertClose(sparse.weight.grad, column_sums * mask, atol=1e-5)
        self.assertTrue(bool((sparse.weight.grad == 0).any()))

    def test_state_follows_the_checkpoint(self):
        layer = self.layer()
        layer.mask.observe(torch.randn(4, 6))
        other = self.layer()
        other.load_state_dict(layer.state_dict())
        self.assertTrue(bool(other.mask.has_grad))
        self.assertClose(other.mask.last_grad, layer.mask.last_grad)
        self.assertEqual(len(tr.gate_parameters(layer)), 0)

    def test_validation(self):
        for options in ({"spread": "range"}, {"drop": "random"}, {"p_grad": -0.1}, {"p": 1.5}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                tr.DynamicDropConnect(**options)


# ------------------------------------------------------------------------ SoftDropConnect
class TestSoftDropConnect(TestCase):
    def test_mask_of_the_code_definition(self):
        gate = tr.SoftDropConnect(p=0.4, low=0.2, high=0.6)
        c = 1 - 0.4 + 0.4 * 0.4
        self.assertAlmostEqual(gate.mean_factor, c)
        mask = gate.sample(torch.ones(400, 400))
        untouched = (mask - 1 / c).abs() < 1e-6
        self.assertAlmostEqual(float(untouched.float().mean()), 0.6, delta=0.01)
        modulated = mask[~untouched] * c
        self.assertGreaterEqual(float(modulated.min()), 0.2 - 1e-6)
        self.assertLess(float(modulated.max()), 0.6 + 1e-6)
        self.assertAlmostEqual(float(modulated.mean()), 0.4, delta=0.005)
        self.assertAlmostEqual(float(mask.mean()), 1.0, delta=0.005)

    def test_moments_match_the_samples(self):
        for options in ({"p": 0.5}, {"p": 0.3, "variant": "strong"}, {"p": 0.7, "variant": "weak"},
                        {"p": 0.4, "definition": "paper"}, {"p": 0.2, "low": 0.1, "high": 0.9, "definition": "paper"}):
            with self.subTest(options=options):
                gate = tr.SoftDropConnect(**options)
                mask = gate.sample(torch.ones(500, 500)).double()
                mean, variance = gate.moments()
                self.assertAlmostEqual(float(mask.mean()), mean, delta=0.005)
                self.assertAlmostEqual(float(mask.var()), variance, delta=0.01)
                keep = gate.keep_probability(torch.ones(2, 2))
                self.assertEqual(keep.ndim, 0)
                self.assertAlmostEqual(float(keep), mean ** 2 / (mean ** 2 + variance), places=6)
                self.assertAlmostEqual(float(keep), float(mask.mean() ** 2 / mask.pow(2).mean()), delta=0.01)

    def test_named_variants(self):
        self.assertEqual((tr.SoftDropConnect(variant="sdc").low, tr.SoftDropConnect(variant="sdc").high), (0.0, 1.0))
        self.assertEqual((tr.SoftDropConnect(variant="strong").low, tr.SoftDropConnect(variant="strong").high),
                         (0.0, 0.5))
        self.assertEqual((tr.SoftDropConnect(variant="weak").low, tr.SoftDropConnect(variant="weak").high),
                         (0.5, 1.0))

    def test_paper_definition(self):
        gate = tr.SoftDropConnect(p=0.4, definition="paper")
        mask = gate.sample(torch.ones(300, 300))
        self.assertGreaterEqual(float(mask.min()), 0.0)
        self.assertLessEqual(float(mask.max()), 1 / 0.6 + 1e-6)
        self.assertGreater(float(((mask > 0.01) & (mask < 1.6)).float().mean()), 0.95)    # every weight is modulated
        layer = tr.MaskedLinear(6, 4, mask=tr.SoftDropConnect(p=0.4, definition="paper")).eval()
        x = torch.randn(3, 6)
        self.assertClose(layer(x), F.linear(x, layer.weight * (0.5 / 0.6), layer.bias), atol=1e-6)

    def test_training_mean_matches_inference(self):
        for definition in ("code", "paper"):
            layer = tr.MaskedLinear(6, 4, mask=tr.SoftDropConnect(p=0.5, definition=definition))
            x = torch.randn(3, 6)
            layer.train()
            average = mean_output(layer, x, 4000)
            layer.eval()
            self.assertClose(average, layer(x), atol=0.08, msg=definition)

    def test_code_definition_keeps_the_weights_at_inference(self):
        layer = tr.MaskedLinear(6, 4, mask=tr.SoftDropConnect(p=0.5)).eval()
        x = torch.randn(3, 6)
        self.assertClose(layer(x), F.linear(x, layer.weight, layer.bias), atol=1e-6)
        self.assertClose(layer(x), layer(x))

    def test_mask_is_shared_by_the_batch_and_the_bias_is_untouched(self):
        layer = tr.MaskedLinear(6, 4, mask=tr.SoftDropConnect(p=0.5)).train()
        same = torch.randn(1, 6).expand(5, 6)
        out = layer(same)
        self.assertClose(out, out[:1].expand(5, 4))
        self.assertClose(layer(torch.zeros(2, 6)), layer.bias.detach().expand(2, 4))

    def test_sampling_at_inference(self):
        layer = tr.MaskedLinear(6, 4, mask=tr.SoftDropConnect(p=0.5, sample_at_inference=True)).eval()
        x = torch.randn(3, 6)
        self.assertFalse(torch.allclose(layer(x), layer(x)))
        self.assertFalse(layer.mask.foldable)
        self.assertTrue(tr.SoftDropConnect().foldable)

    def test_validation(self):
        for options in ({"variant": "medium"}, {"definition": "blog"}, {"low": 0.5, "high": 0.5},
                        {"low": -0.1}, {"high": 1.2}, {"p": 1.0, "definition": "paper"}, {"p": 1.2}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                tr.SoftDropConnect(**options)
        tr.SoftDropConnect(p=1.0)                                       # every weight modulated


if __name__ == "__main__":
    unittest.main()
