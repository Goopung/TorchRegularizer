"""Adaptive regularizers added in 0.2.0: learned noise laws and data-dependent masks."""
from __future__ import annotations

import math
import unittest

import torch.nn.functional as F
from _helpers import TestCase, mean_output, mlp, nn, torch, tr
from torchregularizer import adaptive as A


def integrate(values: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    return torch.trapezoid(values, grid)


class TestAdvancedDropout(TestCase):
    def test_mask_parameters_by_hand(self):
        module = tr.AdvancedDropout(32)
        x = torch.randn(16, 32)
        with torch.no_grad():
            h = x @ module.weight_h.t() + module.bias_h
            mu = (h @ module.weight_mu.t() + module.bias_mu).mean()
            sigma = F.softplus(h @ module.weight_sigma.t() + module.bias_sigma).mean()
            got_mu, got_sigma = module.parameters_of_mask(x)
            self.assertClose(got_mu, mu)
            self.assertClose(got_sigma, sigma)
            self.assertEqual(module.weight_h.shape, (2, 32))          # 32 // 16 hidden units
            self.assertIsNone(module.keep_probability())
            self.assertIsNone(module.rate())
            torch.manual_seed(1)
            out = module(x)
            torch.manual_seed(1)
            mask = torch.sigmoid(mu + sigma * torch.randn_like(x))
            expected_mean = torch.sigmoid(mu / torch.sqrt(1 + math.pi / 8 * sigma ** 2))
            self.assertClose(out, x * mask / expected_mean, atol=1e-5)
            self.assertClose(module.keep_probability(), expected_mean)
            self.assertClose(module.rate(), 1 - expected_mean)
            plain = tr.AdvancedDropout(32, rescale=False)
            plain.load_state_dict(module.state_dict())
            torch.manual_seed(1)
            self.assertClose(plain(x), x * mask, atol=1e-6)
            self.assertIs(module.eval()(x), x)

    def test_mean_of_the_mask(self):
        mu, sigma = torch.tensor(0.3, dtype=torch.float64), torch.tensor(1.2, dtype=torch.float64)
        grid = torch.linspace(-12, 12, 200001, dtype=torch.float64)
        density = torch.exp(-0.5 * grid ** 2) / math.sqrt(2 * math.pi)
        exact = integrate(torch.sigmoid(mu + sigma * grid) * density, grid)
        self.assertClose(tr.AdvancedDropout.expected_mask(mu, sigma), exact, atol=0.01)   # the paper's Eq. 7
        module = tr.AdvancedDropout(32)
        self.assertClose(mean_output(module, torch.ones(64, 32), 2000), torch.ones(64, 32), atol=0.05)

    def test_all_parameters_are_trained(self):
        module = tr.AdvancedDropout(32, reduction=4, init_mu=0.5, init_sigma=0.8)
        self.assertEqual(module.weight_h.shape, (8, 32))
        self.assertClose(module.bias_mu.detach(), 0.5)
        self.assertClose(module.bias_sigma.detach(), 0.8)
        module(torch.randn(16, 32)).pow(2).sum().backward()
        parameters = list(module.parameters())
        self.assertEqual(len(parameters), 6)
        self.assertTrue(all(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in parameters))
        self.assertIn("reduction=4", repr(module))

    def test_binding(self):
        module = tr.AdvancedDropout()
        with self.assertRaises(RuntimeError):
            module(torch.randn(4, 8))
        x = torch.randn(4, 8)
        self.assertIs(tr.AdvancedDropout().eval()(x), x)              # the identity needs no parameters
        module.bind_features(8)
        module.bind_features(8)                                       # binding again is harmless
        with self.assertRaises(ValueError):
            module.bind_features(9)
        with self.assertRaises(NotImplementedError):
            tr.AdvancedDropout().bind_features(8, feature_dim=1)
        with self.assertRaises(ValueError):
            tr.AdvancedDropout(8, reduction=0)
        layer = tr.MaskedLinear(32, 8, mask=tr.AdvancedDropout())
        x = torch.randn(4, 32)
        self.assertEqual(len(tr.gate_parameters(layer)), 6)
        with torch.no_grad():
            self.assertFalse(torch.allclose(layer(x), F.linear(x, layer.weight, layer.bias)))
            self.assertClose(layer.eval()(x), F.linear(x, layer.weight, layer.bias))
        with self.assertRaises(ValueError):
            tr.fold(layer)                                            # the mask depends on the input


class TestBetaBernoulli(TestCase):
    def test_kumaraswamy_mean(self):
        one = torch.tensor(1.0, dtype=torch.float64)
        self.assertClose(A.kumaraswamy_mean(one, one), 0.5, atol=1e-12)
        a = torch.tensor(3.0, dtype=torch.float64)
        self.assertClose(A.kumaraswamy_mean(a, one), 0.75, atol=1e-12)        # a / (a + 1) when b = 1
        a, b = torch.tensor(2.3, dtype=torch.float64), torch.tensor(1.7, dtype=torch.float64)
        grid = torch.linspace(0, 1, 400001, dtype=torch.float64)
        density = a * b * grid ** (a - 1) * (1 - grid ** a) ** (b - 1)
        self.assertClose(integrate(density, grid), 1.0, atol=1e-8)
        self.assertClose(A.kumaraswamy_mean(a, b), integrate(grid * density, grid), atol=1e-8)

    def test_kl_to_the_beta_prior(self):
        a, b, alpha = torch.tensor(2.3, dtype=torch.float64), torch.tensor(1.7, dtype=torch.float64), 0.5
        grid = torch.linspace(1e-9, 1 - 1e-9, 800001, dtype=torch.float64)
        log_q = torch.log(a * b) + (a - 1) * torch.log(grid) + (b - 1) * torch.log1p(-grid ** a)
        log_prior = math.log(alpha) + (alpha - 1) * torch.log(grid)
        exact = integrate(torch.exp(log_q) * (log_q - log_prior), grid)
        self.assertClose(A.kumaraswamy_beta_kl(a, b, alpha), exact, atol=1e-5)
        one = torch.tensor(1.0, dtype=torch.float64)
        self.assertClose(A.kumaraswamy_beta_kl(a, one, 2.3), 0.0, atol=1e-12)     # the same law
        uniform = A.kumaraswamy_beta_kl(one, one, 1e-4)
        self.assertClose(uniform, 1e-4 - 1 - math.log(1e-4), atol=1e-10)
        self.assertGreater(A.kumaraswamy_beta_kl(a, b, 1e-4).item(), 0.0)

    def test_inference_and_pruning(self):
        module = tr.BetaBernoulliDropout(6)
        self.assertClose(module.expected_keep().detach(), torch.full((6,), 0.5))
        self.assertClose(module.keep_probability(), torch.full((6,), 0.5))
        with torch.no_grad():
            module.log_a[0] = math.log(1e-4)                          # mean 1e-4 / (1 + 1e-4): below the threshold
            module.log_a[1] = math.log(3.0)
        x = torch.randn(5, 6)
        scale = torch.tensor([0.0, 0.75, 0.5, 0.5, 0.5, 0.5])
        self.assertClose(module.inference_scale(), scale, atol=1e-6)
        self.assertClose(module.eval()(x), x * scale, atol=1e-6)
        self.assertAlmostEqual(module.sparsity(), 1 / 6, places=6)
        unpruned = tr.BetaBernoulliDropout(6, prune_threshold=None)
        unpruned.load_state_dict(module.state_dict())
        self.assertGreater(unpruned.inference_scale()[0].item(), 0.0)
        self.assertEqual(unpruned.sparsity(), 0.0)

    def test_training_mask_and_penalty(self):
        module = tr.BetaBernoulliDropout(64)
        x = torch.ones(512, 64)
        z = module(x).detach()
        self.assertTrue(bool(((z >= 0) & (z <= 1)).all()))
        self.assertTrue(0.35 < (z > 0.5).float().mean().item() < 0.65)
        self.assertGreater(((z < 0.05) | (z > 0.95)).float().mean().item(), 0.8)   # nearly binary at this temperature
        open_rate = (z > 0.5).float().mean(dim=0)
        self.assertGreater(open_rate.std().item(), 0.15)              # one keep probability per unit, drawn per pass
        self.assertClose(module.penalty().detach(), 64 * (1e-4 - 1 - math.log(1e-4)), atol=1e-2)
        (module(x).sum() + module.penalty()).backward()
        self.assertTrue(bool(torch.isfinite(module.log_a.grad).all()) and bool(torch.isfinite(module.log_b.grad).all()))
        self.assertGreater(module.log_a.grad.abs().sum().item(), 0.0)
        self.assertIn("units=64", repr(module))
        self.assertIn("unbound", repr(tr.BetaBernoulliDropout()))

    def test_channels_binding_and_conversion(self):
        module = tr.BetaBernoulliDropout(4, feature_dim=1)
        maps = torch.ones(8, 4, 5, 5)
        z = module(maps).detach().flatten(2)
        self.assertClose(z, z[:, :, :1].expand_as(z))                 # one mask entry per example and channel
        self.assertEqual(module.eval()(maps).shape, maps.shape)
        with self.assertRaises(RuntimeError):
            tr.BetaBernoulliDropout()(torch.randn(2, 3))
        with self.assertRaises(ValueError):
            module.bind_features(5)
        for options in ({"alpha": 0.0}, {"temperature": 0.0}, {"init_a": -1.0}):
            with self.assertRaises(ValueError):
                tr.BetaBernoulliDropout(4, **options)
        model = tr.convert(mlp(), tr.BetaBernoulliDropout())
        self.assertClose(tr.penalty(model).detach(), (6 + 8) * (1e-4 - 1 - math.log(1e-4)), atol=1e-2)
        self.assertEqual(len(tr.gate_parameters(model)), 4)
        self.assertEqual(model(torch.randn(3, 6)).shape, (3, 3))


class Constant(nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, x):
        return torch.full_like(x, self.value)


class TestInformationDropout(TestCase):
    def test_noise_scale_and_penalty(self):
        net = nn.Linear(8, 8)
        module = tr.InformationDropout(net)
        activations = F.relu(torch.randn(16, 8))
        alpha = module.alpha(activations).detach()
        self.assertTrue(bool(((alpha > 1e-3) & (alpha < 0.7)).all()))
        self.assertClose(alpha, 1e-3 + (0.7 - 1e-3) * torch.sigmoid(net(activations)).detach())
        torch.manual_seed(2)
        out = module(activations)
        torch.manual_seed(2)
        expected = activations * torch.exp(alpha * torch.randn_like(activations))
        self.assertClose(out.detach(), expected, atol=1e-6)
        self.assertTrue(bool((out[activations == 0] == 0).all()))
        kl = (-torch.log(alpha / 0.7) * (activations != 0)).sum(dim=1).mean()
        self.assertClose(module.penalty().detach(), kl, atol=1e-5)
        every = tr.InformationDropout(net, active_only=False)
        every(activations)
        self.assertClose(every.penalty().detach(), (-torch.log(alpha / 0.7)).sum(dim=1).mean(), atol=1e-5)
        (out.sum() + module.penalty()).backward()
        self.assertIsNotNone(net.weight.grad)

    def test_inference_and_arguments(self):
        module = tr.InformationDropout(nn.Linear(8, 8))
        activations = F.relu(torch.randn(4, 8))
        self.assertIsNone(module.penalty())
        self.assertIs(module.eval()(activations), activations)
        self.assertIsNotNone(module.penalty())                        # the KL term is still recorded
        sampled = tr.InformationDropout(nn.Linear(8, 8), inference="sample").eval()
        self.assertFalse(torch.allclose(sampled(activations), sampled(activations)))
        loud = tr.InformationDropout(Constant(50.0))
        loud(activations)
        self.assertClose(loud.penalty(), 0.0, atol=1e-5)              # zero at the largest noise
        quiet = tr.InformationDropout(Constant(-50.0))
        quiet(activations)
        self.assertGreater(quiet.penalty().item(), 1.0)
        other = tr.InformationDropout(nn.Linear(5, 8))
        self.assertEqual(other(activations, alpha_input=torch.randn(4, 5)).shape, (4, 8))
        with self.assertRaises(ValueError):
            tr.InformationDropout(nn.Linear(8, 3))(activations)
        for options in ({"min_alpha": 0.0}, {"max_alpha": 1e-4}, {"inference": "mode"}):
            with self.assertRaises(ValueError):
                tr.InformationDropout(nn.Linear(8, 8), **options)
        self.assertIn("max_alpha=0.7", repr(module))

    def test_a_copy_does_not_carry_the_graph_of_the_last_batch(self):
        """The KL term kept for penalty() belongs to a graph; the module must still copy and pickle."""
        import copy
        import pickle

        module = tr.InformationDropout(nn.Linear(8, 8))
        out = module(F.relu(torch.randn(4, 8)))
        self.assertTrue(module.penalty().requires_grad)
        clone = copy.deepcopy(module)
        self.assertIsNone(clone.penalty())                            # as on a new module
        self.assertIsNone(pickle.loads(pickle.dumps(module)).penalty())
        self.assertClose(clone.alpha_net.weight, module.alpha_net.weight)
        (out.sum() + module.penalty()).backward()                     # the original keeps its term and its graph
        self.assertIsNotNone(module.alpha_net.weight.grad)
        clone(F.relu(torch.randn(4, 8)))
        self.assertIsNotNone(clone.penalty())
        student = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), module)
        student(torch.randn(4, 8))
        tr.losses.MeanTeacher(student)                                # copies the student, here after a step


class TestGaussianVariationalDropout(TestCase):
    def test_noise(self):
        module = tr.GaussianVariationalDropout(init_alpha=0.25)
        x = torch.randn(4, 6)
        torch.manual_seed(4)
        out = module(x)
        torch.manual_seed(4)
        self.assertClose(out.detach(), x * (1 + 0.5 * torch.randn_like(x)), atol=1e-6)
        self.assertClose(module.alpha(), 0.25)
        self.assertClose(module.keep_probability(), 0.8)
        self.assertIs(module.eval()(x), x)
        ones = torch.ones(4000, 6)
        noisy = module.train()(ones).detach()
        self.assertAlmostEqual(noisy.mean().item(), 1.0, delta=0.02)
        self.assertAlmostEqual(noisy.std().item(), 0.5, delta=0.02)

    def test_penalty(self):
        module = tr.GaussianVariationalDropout(kl_scale=1 / 3)
        with self.assertRaises(RuntimeError):
            module.penalty()                                          # the number of units is not known yet
        module(torch.randn(2, 6))
        log_alpha = torch.tensor(math.log(0.1))
        self.assertClose(module.penalty().detach(), 6 * A.kl_kingma(log_alpha) / 3, atol=1e-6)
        module.penalty().backward()
        self.assertLess(module.log_alpha.grad.item(), 0.0)            # the prior asks for more noise
        known = tr.GaussianVariationalDropout(10)
        self.assertClose(known.penalty().detach(), 10 * A.kl_kingma(log_alpha), atol=1e-5)
        with torch.no_grad():
            known.log_alpha.fill_(math.log(5.0))
        self.assertClose(known.alpha(), 1.0)                          # clamped at max_alpha

    def test_one_noise_level_per_unit(self):
        with self.assertRaises(RuntimeError):
            tr.GaussianVariationalDropout(sharing="unit")(torch.randn(2, 6))
        module = tr.GaussianVariationalDropout(6, sharing="unit")
        self.assertEqual(module.log_alpha.shape, (6,))
        with torch.no_grad():
            module.log_alpha.copy_(torch.log(torch.tensor([0.01, 0.01, 0.01, 1.0, 1.0, 1.0])))
        noisy = module(torch.ones(4000, 6)).detach()
        self.assertClose(noisy.std(dim=0), torch.tensor([0.1, 0.1, 0.1, 1.0, 1.0, 1.0]), atol=0.05)
        self.assertClose(module.penalty().detach(), A.kl_kingma(module.log_alpha.detach()).sum(), atol=1e-5)
        maps = tr.GaussianVariationalDropout(3, sharing="unit", feature_dim=1)
        self.assertEqual(maps(torch.randn(2, 3, 4, 4)).shape, (2, 3, 4, 4))
        for options in ({"sharing": "weight"}, {"init_alpha": 0.0}, {"init_alpha": 2.0}):
            with self.assertRaises(ValueError):
                tr.GaussianVariationalDropout(**options)
        model = tr.convert(mlp(), tr.GaussianVariationalDropout())
        self.assertEqual(len(tr.gate_parameters(model)), 2)
        self.assertTrue(bool(torch.isfinite(tr.penalty(model))))
        self.assertIn("sharing='unit'", repr(module))


class TestEvolutionalDropout(TestCase):
    def probabilities(self, x):
        root = x.pow(2).mean(dim=0).sqrt()
        return root / root.sum()

    def test_counts_and_scaling(self):
        x = torch.randn(64, 8, dtype=torch.float64) * torch.tensor([10.0, 1, 1, 1, 1, 1, 1, 0.1], dtype=torch.float64)
        q = self.probabilities(x)
        scale = A.evolutional_dropout(x, 0.5) / x                    # m_i / (k q_i)
        counts = scale * 4 * q
        self.assertClose(counts, counts.round(), atol=1e-9)          # whole numbers of draws
        self.assertClose(counts.sum(dim=1), torch.full((64,), 4.0, dtype=torch.float64), atol=1e-9)
        kept = torch.zeros(8, dtype=torch.float64)
        for _ in range(200):
            kept += (A.evolutional_dropout(x, 0.5) != 0).double().mean(dim=0) / 200
        self.assertGreater(kept[0].item(), kept[1].item())           # a large second moment is kept more often
        self.assertGreater(kept[1].item(), kept[7].item())
        mean = torch.zeros_like(x)
        for _ in range(8000):
            mean += A.evolutional_dropout(x, 0.5) / 8000
        self.assertClose(mean, x, atol=0.05, rtol=0.15)              # unbiased; rarely drawn features are noisy

    def test_uniform_probabilities(self):
        x = torch.ones(200, 8)
        scale = A.evolutional_dropout(x, 0.5, data_dependent=False)
        self.assertTrue(set(scale.unique().tolist()) <= {0.0, 2.0, 4.0, 6.0, 8.0})
        self.assertClose(scale.sum(dim=1), torch.full((200,), 8.0))
        self.assertAlmostEqual(scale.mean().item(), 1.0, places=5)

    def test_edge_cases_and_feature_maps(self):
        x = torch.randn(16, 8)
        self.assertIs(A.evolutional_dropout(x, 0.5, training=False), x)
        self.assertIs(A.evolutional_dropout(x, 0.0), x)
        zeros = torch.zeros(4, 8)
        self.assertIs(A.evolutional_dropout(zeros, 0.5), zeros)
        dead = x.clone()
        dead[:, 3] = 0.0
        out = A.evolutional_dropout(dead, 0.5)
        self.assertTrue(bool((out[:, 3] == 0).all()) and bool(torch.isfinite(out).all()))
        maps = torch.rand(6, 5, 4, 4) + 0.5
        scale = (A.evolutional_dropout(maps, 0.4, feature_dim=1) / maps).flatten(2)
        self.assertClose(scale, scale[:, :, :1].expand_as(scale), atol=1e-5)          # shared by all positions
        sequence = torch.rand(3, 7, 8) + 0.5
        self.assertEqual(A.evolutional_dropout(sequence, 0.5).shape, (3, 7, 8))
        leaf = torch.randn(16, 8, requires_grad=True)
        out = A.evolutional_dropout(leaf, 0.5)
        out.sum().backward()
        self.assertClose(leaf.grad, (out / leaf).detach(), atol=1e-5)                 # the scale is a constant

    def test_module(self):
        module = tr.EvolutionalDropout()
        self.assertEqual(module.p, 0.5)
        x = torch.randn(16, 8)
        self.assertIs(module.eval()(x), x)
        self.assertIn("data_dependent=True", repr(module))
        model = tr.convert(mlp(), tr.EvolutionalDropout(0.25))
        self.assertEqual(model(torch.randn(5, 6)).shape, (5, 3))
        with self.assertRaises(ValueError):
            tr.fold(model)


class TestNestedDropout(TestCase):
    def test_prefixes_with_a_geometric_length(self):
        x = torch.ones(20000, 12)
        kept = A.nested_dropout(x, 0.5)
        self.assertTrue(bool((kept[:, :-1] >= kept[:, 1:]).all()))   # a prefix in every row
        self.assertTrue(bool((kept[:, 0] == 1).all()))               # the first unit always stays
        length = kept.sum(dim=1)
        for b, expected in ((1, 0.5), (2, 0.25), (3, 0.125)):
            self.assertAlmostEqual((length == b).float().mean().item(), expected, delta=0.015)
        self.assertAlmostEqual(length.mean().item(), 2.0, delta=0.05)
        self.assertGreater((A.nested_dropout(torch.ones(2000, 4), 0.999).sum(dim=1) == 4).float().mean().item(), 0.98)

    def test_options(self):
        x = torch.randn(64, 10)
        self.assertIs(A.nested_dropout(x, 0.5, training=False), x)
        out = A.nested_dropout(x, 0.5)
        self.assertTrue(bool(((out == 0) | (out == x)).all()))       # nothing is rescaled
        fixed = A.nested_dropout(torch.ones(2000, 10), 0.3, fixed=4)
        self.assertTrue(bool((fixed[:, :5] == 1).all()))             # four fixed units and at least one more
        self.assertLess(fixed[:, 5].mean().item(), 0.5)
        maps = A.nested_dropout(torch.ones(50, 6, 3, 3), 0.6, feature_dim=1)
        flat = maps.flatten(2)
        self.assertClose(flat, flat[:, :, :1].expand_as(flat))
        self.assertTrue(bool((flat[:, :-1, 0] >= flat[:, 1:, 0]).all()))
        for rho in (0.0, 1.0, 1.5):
            with self.assertRaises(ValueError):
                A.nested_dropout(x, rho)
            with self.assertRaises(ValueError):
                tr.NestedDropout(rho)
        with self.assertRaises(ValueError):
            A.nested_dropout(x, 0.5, fixed=11)
        module = tr.NestedDropout(0.8, fixed=2)
        self.assertIn("rho=0.8, fixed=2", repr(module))
        self.assertIs(module.eval()(x), x)


class TestLayerAdaptiveDropout(TestCase):
    def test_fixed_blend(self):
        module = tr.LayerAdaptiveDropout(0.5, 0.7)
        maps = torch.ones(64, 8, 4, 4)
        out = module(maps).flatten(2)
        self.assertClose(out.unique(), torch.tensor([0.7, 1.3]), atol=1e-6)      # w and w + (1 - w) / (1 - p)
        self.assertClose(out, out[:, :, :1].expand_as(out))                      # whole channels
        self.assertClose(mean_output(module, maps, 2000), maps, atol=0.05)
        self.assertIs(module.eval()(maps), maps)
        self.assertClose(tr.LayerAdaptiveDropout(0.5, 1.0)(maps), maps)          # w = 1 switches it off
        elementwise = tr.LayerAdaptiveDropout(0.5, 0.7, channel_wise=False)(maps).flatten(2)
        self.assertFalse(torch.allclose(elementwise, elementwise[:, :, :1].expand_as(elementwise)))
        dense = tr.LayerAdaptiveDropout(0.5, 0.0)(torch.ones(100, 20))
        self.assertClose(dense.unique(), torch.tensor([0.0, 2.0]))               # w = 0 is plain dropout
        self.assertEqual(tr.LayerAdaptiveDropout().p, 0.5)
        self.assertIn("w=0.7", repr(module))

    def test_learned_blend(self):
        maps = torch.randn(8, 16, 4, 4)
        for mode, shape in (("value", (8, 1, 1, 1)), ("vector", (8, 16, 1, 1))):
            module = tr.LayerAdaptiveDropout(0.5, mode=mode, channels=16)
            out = module(maps)
            self.assertEqual(module.last_w.shape, shape)
            self.assertTrue(bool(((module.last_w > 0) & (module.last_w < 1)).all()))
            pooled = maps.flatten(2).mean(dim=2)
            self.assertClose(module.weight(maps).detach().flatten(1), torch.sigmoid(module.gate(pooled)).detach())
            out.sum().backward()
            self.assertTrue(all(p.grad is not None for p in module.parameters()))
            self.assertEqual(module.gate[0].out_features, 4)                     # a quarter of the channels
            self.assertIs(module.eval()(maps), maps)
        dense = tr.LayerAdaptiveDropout(0.5, mode="value", channels=16, hidden=3)
        self.assertEqual(dense(torch.randn(8, 16)).shape, (8, 16))
        self.assertEqual(dense.last_w.shape, (8, 1))
        with self.assertRaises(ValueError):
            tr.LayerAdaptiveDropout(mode="value")
        with self.assertRaises(ValueError):
            tr.LayerAdaptiveDropout(mode="learned")
        with self.assertRaises(ValueError):
            tr.LayerAdaptiveDropout(0.5, 1.5)

    def test_cards(self):
        names = tr.available("adaptive")
        for name in ("advanced_dropout", "beta_bernoulli_dropout", "information_dropout",
                     "gaussian_variational_dropout", "evolutional_dropout", "nested_dropout", "adaptive_dropout_sr"):
            self.assertIn(name, names)
        self.assertEqual(len(names), 16)


if __name__ == "__main__":
    unittest.main()
