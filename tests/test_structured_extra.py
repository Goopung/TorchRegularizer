"""Structured and transformer regularizers added in 0.2.0."""
from __future__ import annotations

import math
import unittest

import torch.nn.functional as F
from _helpers import TestCase, mean_output, nn, torch, tr
from torchregularizer import structured as S
from torchregularizer import transformer as T


class TestShake(TestCase):
    def test_value_and_gradient_are_scaled_separately(self):
        x = torch.randn(4, 3, requires_grad=True)
        forward, backward = torch.rand(4, 1), torch.rand(4, 1)
        out = S.shake(x, forward, backward)
        self.assertClose(out.detach(), (x * forward).detach())
        out.sum().backward()
        self.assertClose(x.grad, backward.expand(4, 3))

    def gradients(self, **options):
        b1 = torch.ones(64, 3, 2, requires_grad=True)
        b2 = torch.zeros(64, 3, 2, requires_grad=True)
        out = S.shake_shake(b1, b2, **options)
        out.sum().backward()
        return out.detach(), b1.grad, b2.grad                        # out is alpha, the gradients beta and 1 - beta

    def per_image(self, value):
        self.assertClose(value, value[:, :1, :1].expand_as(value))
        return value[:, 0, 0]

    def test_shake_shake_image(self):
        alpha, g1, g2 = self.gradients()
        alpha, beta = self.per_image(alpha), self.per_image(g1)
        self.assertTrue(bool(((alpha >= 0) & (alpha <= 1)).all()) and bool(((beta >= 0) & (beta <= 1)).all()))
        self.assertClose(g1 + g2, torch.ones(64, 3, 2))
        self.assertGreater(alpha.unique().numel(), 32)                # one coefficient per image
        self.assertFalse(torch.allclose(alpha, beta))                 # the backward coefficient is drawn anew
        self.assertAlmostEqual(alpha.mean().item(), 0.5, delta=0.15)

    def test_variants(self):
        alpha, g1, _ = self.gradients(backward="even")
        self.assertClose(g1, torch.full((64, 3, 2), 0.5))
        self.assertGreater(alpha.unique().numel(), 32)
        alpha, g1, _ = self.gradients(backward="keep")
        self.assertClose(g1, alpha)
        alpha, g1, _ = self.gradients(forward="even")
        self.assertClose(alpha, torch.full((64, 3, 2), 0.5))
        self.assertGreater(g1.unique().numel(), 32)
        alpha, g1, _ = self.gradients(level="batch")
        self.assertEqual(alpha.unique().numel(), 1)
        self.assertEqual(g1.unique().numel(), 1)

    def test_inference_and_module(self):
        b1, b2 = torch.randn(4, 3), torch.randn(4, 3)
        self.assertClose(S.shake_shake(b1, b2, False), 0.5 * (b1 + b2))
        module = tr.ShakeShake("shake", "even", "batch")
        self.assertClose(module.eval()(b1, b2), 0.5 * (b1 + b2))
        self.assertIn("backward='even'", repr(module))
        self.assertIs(tr.shake_shake, S.shake_shake)
        for options in ({"forward": "keep"}, {"backward": "odd"}, {"level": "pixel"}):
            with self.assertRaises(ValueError):
                tr.ShakeShake(**options)
        with self.assertRaises(ValueError):
            S.shake_shake(b1, torch.randn(4, 2))


class TestShakeDrop(TestCase):
    def test_gate_scale_and_gradient(self):
        x = torch.ones(400, 4, 3, 3, requires_grad=True)
        out = S.shake_drop(x, 0.5)
        out.sum().backward()
        flat, grad = out.detach().flatten(1), x.grad.flatten(1)
        open_gate = (flat == 1).all(dim=1)
        self.assertAlmostEqual(open_gate.float().mean().item(), 0.5, delta=0.1)
        self.assertTrue(bool((grad[open_gate] == 1).all()))                           # the original block
        shaken, shaken_grad = flat[~open_gate], grad[~open_gate]
        self.assertTrue(bool(((shaken >= -1) & (shaken <= 1)).all()))                 # alpha in [-1, 1]
        self.assertTrue(bool(((shaken_grad >= 0) & (shaken_grad <= 1)).all()))        # beta in [0, 1]
        self.assertLess(shaken.min().item(), -0.9)
        self.assertGreater(shaken[0].unique().numel(), 30)                            # per element by default
        self.assertFalse(torch.allclose(shaken, shaken_grad))

    def test_levels_and_constant_coefficients(self):
        x = torch.ones(200, 4, 3, 3)
        out = S.shake_drop(x, 0.5, alpha=0.0).flatten(1)                              # the form for the original ResNet
        self.assertClose(out.unique(), torch.tensor([0.0, 1.0]))
        self.assertClose(out, out[:, :1].expand_as(out))
        image = S.shake_drop(x, 1.0, level="image").flatten(1)
        self.assertClose(image, image[:, :1].expand_as(image))
        self.assertGreater(image[:, 0].unique().numel(), 100)
        channel = S.shake_drop(x, 1.0, level="channel").flatten(2)
        self.assertClose(channel, channel[:, :, :1].expand_as(channel))
        self.assertGreater(channel[0].unique().numel(), 1)
        batch = [S.shake_drop(x, 0.5, alpha=0.0, gate_level="batch").unique().numel() for _ in range(20)]
        self.assertEqual(set(batch), {1})                                             # all images or none
        self.assertIs(S.shake_drop(x, 0.0), x)

    def test_inference_is_the_expectation(self):
        x = torch.randn(8, 5)
        self.assertClose(S.shake_drop(x, 0.4, training=False), 0.6 * x)
        self.assertClose(S.shake_drop(x, 0.4, training=False, alpha=(0.0, 1.0)), (0.6 + 0.4 * 0.5) * x)
        module = tr.ShakeDrop(0.4, alpha=(0.0, 1.0))
        self.assertClose(mean_output(module, x, 6000), module.eval()(x), atol=0.03)
        self.assertClose(module.inference_scale(), 0.8)
        self.assertClose(module.keep_probability(), 0.6)
        self.assertEqual(tr.ShakeDrop().p, 0.5)
        self.assertIn("p=0.4", repr(module))
        for options in ({"gate_level": "pixel"}, {"level": "layer"}, {"alpha": (1.0, -1.0)}):
            with self.assertRaises(ValueError):
                tr.ShakeDrop(0.5, **options)


class TestSwapout(TestCase):
    def test_every_unit_is_one_of_four_values(self):
        x, fx = torch.ones(200, 500), torch.full((200, 500), 2.0)
        out = S.swapout(x, fx, 0.7, 0.4)
        self.assertEqual(out.unique().tolist(), [0.0, 1.0, 2.0, 3.0])
        for value, expected in ((0.0, 0.3 * 0.6), (1.0, 0.7 * 0.6), (2.0, 0.3 * 0.4), (3.0, 0.7 * 0.4)):
            self.assertAlmostEqual((out == value).float().mean().item(), expected, delta=0.01)
        skip = S.swapout(x, fx, 0.7, training=True, skip_forward=True)
        self.assertEqual(skip.unique().tolist(), [1.0, 2.0])
        self.assertAlmostEqual((skip == 1).float().mean().item(), 0.7, delta=0.01)

    def test_inference_and_module(self):
        x, fx = torch.randn(4, 6), torch.randn(4, 6)
        self.assertClose(S.swapout(x, fx, 0.7, 0.4, training=False), 0.7 * x + 0.4 * fx)
        self.assertClose(S.swapout(x, fx, 0.7, training=False, skip_forward=True), 0.7 * x + 0.3 * fx)
        module = tr.Swapout(0.8, 0.6)
        total = torch.zeros(4, 6)
        for _ in range(6000):
            total += module(x, fx) / 6000
        self.assertClose(total, module.eval()(x, fx), atol=0.08)
        self.assertClose(tr.Swapout(1.0, 1.0)(x, fx), x + fx)                         # the residual block itself
        self.assertIn("theta1=0.8, theta2=0.6", repr(module))
        with self.assertRaises(ValueError):
            S.swapout(x, torch.randn(4, 5))
        with self.assertRaises(ValueError):
            tr.Swapout(1.2)

    def test_scheduled_drop_path_rate(self):
        self.assertEqual(S.scheduled_drop_path_rate(0, 100, 5, 6), 0.0)
        self.assertAlmostEqual(S.scheduled_drop_path_rate(100, 100, 5, 6), 0.4)
        self.assertAlmostEqual(S.scheduled_drop_path_rate(50, 100, 2, 6, 0.3), 0.5 * 3 / 6 * 0.3)
        self.assertAlmostEqual(S.scheduled_drop_path_rate(500, 100, 0, 6), 0.4 / 6)   # clipped at the end
        self.assertEqual(S.scheduled_drop_path_rate(-5, 100, 0, 6), 0.0)
        for arguments in ((1, 0, 0, 6), (1, 100, 6, 6), (1, 100, -1, 6), (1, 100, 0, 0)):
            with self.assertRaises(ValueError):
                S.scheduled_drop_path_rate(*arguments)
        with self.assertRaises(ValueError):
            S.scheduled_drop_path_rate(1, 100, 0, 6, 1.5)


class TestMaxDropout(TestCase):
    def test_the_largest_activations_are_removed(self):
        x = torch.arange(10.0)
        self.assertClose(S.max_dropout(x, 0.3), torch.tensor([0, 1, 2, 3, 4, 5, 6, 0, 0, 0.0]))
        shifted = torch.arange(10.0) - 20.0                          # the normalisation uses minimum and maximum
        self.assertClose(S.max_dropout(shifted, 0.3), torch.where(torch.arange(10) > 6, torch.zeros(10), shifted))
        self.assertIs(S.max_dropout(x, 0.3, training=False), x)
        self.assertIs(S.max_dropout(x, 0.0), x)
        constant = torch.full((3, 3), 2.0)
        self.assertIs(S.max_dropout(constant, 0.3), constant)

    def test_gradient_and_paper_mode(self):
        x = torch.arange(10.0, requires_grad=True)
        S.max_dropout(x, 0.3).sum().backward()
        self.assertClose(x.grad, torch.tensor([1, 1, 1, 1, 1, 1, 1, 0, 0, 0.0]))
        values = torch.arange(10.0)
        dropped = set()
        for _ in range(50):
            out = S.max_dropout(values, 0.3, mode="paper")
            self.assertClose(out[:7], values[:7])                    # never below (1 - p) of the maximum
            self.assertEqual(out[9].item(), 0.0)                     # the maximum always goes
            dropped.add(int((out[1:] == 0).sum()))
        self.assertGreater(len(dropped), 1)                          # the rate is random

    def test_module(self):
        module = tr.MaxDropout()
        self.assertEqual(module.p, 0.3)
        x = torch.randn(4, 8, 5, 5)
        out = module(x)
        self.assertTrue(bool(((out == 0) | (out == x)).all()))
        self.assertLess(out.max().item(), x.max().item())
        self.assertIs(module.eval()(x), x)
        self.assertIn("mode='code'", repr(module))
        with self.assertRaises(ValueError):
            tr.MaxDropout(mode="both")


class TestSpectralDropout(TestCase):
    def test_dct_is_orthonormal_and_invertible(self):
        matrix = S.dct_matrix(8, torch.float64)
        self.assertClose(matrix @ matrix.t(), torch.eye(8, dtype=torch.float64), atol=1e-12)
        self.assertClose(S.dct(torch.ones(8, dtype=torch.float64)),
                         torch.tensor([math.sqrt(8.0)] + [0.0] * 7, dtype=torch.float64), atol=1e-12)
        x = torch.randn(3, 6, 5, 4, dtype=torch.float64)
        for dim in (1, 2, -1):
            self.assertClose(S.idct(S.dct(x, dim), dim), x, atol=1e-12)
        matrix.zero_()                                               # the cache is not handed out
        self.assertClose(S.dct_matrix(8, torch.float64).pow(2).sum(), 8.0, atol=1e-12)
        with self.assertRaises(ValueError):
            S.dct_matrix(0)

    def test_dct_agrees_with_scipy(self):
        try:
            from scipy import fft
        except ImportError:
            self.skipTest("SciPy is not installed")
        x = torch.randn(4, 9, dtype=torch.float64)
        self.assertClose(S.dct(x), torch.from_numpy(fft.dct(x.numpy(), type=2, norm="ortho", axis=-1)), atol=1e-12)
        self.assertClose(S.idct(x), torch.from_numpy(fft.idct(x.numpy(), type=2, norm="ortho", axis=-1)), atol=1e-12)

    def test_thresholds(self):
        x = torch.randn(5, 16, dtype=torch.float64)
        self.assertClose(S.spectral_dropout(x, training=False, threshold=0.0), x, atol=1e-12)
        self.assertClose(S.spectral_dropout(x, training=False, threshold=1e6), torch.zeros_like(x), atol=1e-12)
        self.assertClose(S.spectral_dropout(x, training=False, retain=1.0), x, atol=1e-12)
        coefficients = S.dct(x, 1)
        kept = S.dct(S.spectral_dropout(x, training=False, retain=0.25), 1)
        nonzero = kept.abs() > 1e-9
        self.assertEqual(nonzero.sum(dim=1).tolist(), [4] * 5)                        # a quarter of 16 per example
        top = coefficients.abs().topk(4, dim=1).indices
        self.assertTrue(bool(nonzero.gather(1, top).all()))                           # and they are the largest
        self.assertClose(kept[nonzero], coefficients[nonzero], atol=1e-12)
        fixed = S.dct(S.spectral_dropout(x, training=False, threshold=0.8), 1)
        self.assertClose(fixed, torch.where(coefficients.abs() > 0.8, coefficients, torch.zeros_like(coefficients)),
                         atol=1e-12)
        signed = S.dct(S.spectral_dropout(x, training=False, threshold=0.0, magnitude=False), 1)
        self.assertClose(signed, coefficients.clamp(min=0.0), atol=1e-12)

    def test_random_part(self):
        x = torch.randn(4, 16)
        module = tr.SpectralDropout(0.3, threshold=0.5)
        self.assertClose(mean_output(module, x, 6000), module.eval()(x), atol=0.06)   # inverted scaling is unbiased
        coefficients = S.dct(x, 1)
        plain = S.dct(S.spectral_dropout(x, 0.3, threshold=0.5, scaling="none"), 1)
        survived = plain.abs() > 1e-5
        self.assertClose(plain[survived], coefficients[survived], atol=1e-5)          # kept as they are
        self.assertTrue(bool((coefficients[survived].abs() > 0.5).all()))
        self.assertLess(survived.sum().item(), (coefficients.abs() > 0.5).sum().item())
        y = torch.randn(4, 16, requires_grad=True)
        module(y).sum().backward()
        self.assertTrue(bool(torch.isfinite(y.grad).all()))

    def test_other_transforms(self):
        maps = torch.randn(2, 9, 6, 5, dtype=torch.float64)
        for transform in ("channel", "channel2d", "spatial"):
            out = S.spectral_dropout(maps, training=False, threshold=0.0, transform=transform)
            self.assertClose(out, maps, atol=1e-12, msg=transform)
            pruned = S.spectral_dropout(maps, training=False, retain=0.5, transform=transform)
            self.assertEqual(pruned.shape, maps.shape)
            self.assertLess(pruned.norm().item(), maps.norm().item())
        with self.assertRaises(ValueError):
            S.spectral_dropout(torch.randn(2, 8, 4, 4), threshold=0.0, transform="channel2d")   # 8 is not a square
        with self.assertRaises(ValueError):
            S.spectral_dropout(torch.randn(2, 9), threshold=0.0, transform="spatial")

    def test_arguments_and_module(self):
        x = torch.randn(2, 16)
        for options in ({}, {"threshold": 0.1, "retain": 0.5}, {"retain": 0.0}, {"threshold": 0.1, "scaling": "std"},
                        {"threshold": 0.1, "transform": "fft"}):
            with self.assertRaises(ValueError):
                S.spectral_dropout(x, **options)
        for options in ({}, {"threshold": 0.1, "transform": "fft"}, {"retain": 0.5, "scaling": "std"}):
            with self.assertRaises(ValueError):
                tr.SpectralDropout(**options)
        module = tr.SpectralDropout(retain=0.5)
        self.assertEqual(module.p, 0.2)
        self.assertIn("retain=0.5", repr(module))
        self.assertIn("threshold=0.1", repr(tr.SpectralDropout(threshold=0.1)))


class TestAdversarialDropout(TestCase):
    def linear_case(self):
        hidden = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
        weight = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
        mask = torch.tensor([[0.0, 1.0, 0.0, 1.0, 1.0, 0.0]])
        return (lambda h: h @ weight), hidden, mask                   # the divergence is the output itself

    def test_mask_by_hand(self):
        upper, hidden, mask = self.linear_case()                      # J = (1, -2, 3, -4, 5, -6)
        two = S.adversarial_dropout_mask(upper, hidden, mask, lambda out: out, 0.34)
        self.assertEqual(two.tolist(), [[0.0, 1.0, 1.0, 0.0, 1.0, 0.0]])              # the two most harmful flips
        every = S.adversarial_dropout_mask(upper, hidden, mask, lambda out: out, 1.0)
        self.assertEqual(every.tolist(), [[1.0, 0.0, 1.0, 0.0, 1.0, 0.0]])            # only flips that hurt
        self.assertEqual(S.adversarial_dropout_mask(upper, hidden, mask, lambda out: out, 0.0).tolist(), mask.tolist())
        l2 = S.adversarial_dropout_mask(upper, hidden, mask, lambda out: out, 0.34, bound="l2")
        self.assertEqual(l2.tolist(), every.tolist())                                 # (0.34 * 6)^2 allows four flips
        scaled = S.adversarial_dropout_mask(upper, hidden, mask, lambda out: out, 0.34, scale=2.0)
        self.assertEqual(scaled.tolist(), two.tolist())
        self.assertFalse(two.requires_grad)
        values = [upper(hidden * m).item() for m in (mask, two, every)]
        self.assertEqual(values, [-1.0, 6.0, 9.0])
        with self.assertRaises(ValueError):
            S.adversarial_dropout_mask(upper, hidden, mask, lambda out: out, 0.1, bound="linf")
        with self.assertRaises(ValueError):
            S.adversarial_dropout_mask(upper, hidden, mask, lambda out: out, -0.1)

    def test_budget_on_a_network(self):
        upper = nn.Sequential(nn.Linear(200, 16), nn.Tanh(), nn.Linear(16, 4))
        hidden = torch.randn(8, 200)
        adversarial = tr.AdversarialDropout(0.5, delta=0.05)
        mask = adversarial.sample(hidden)
        self.assertAlmostEqual(mask.mean().item(), 0.5, delta=0.05)
        loss, found = adversarial(upper, hidden, mask, return_mask=True)
        flips = (found != mask).sum(dim=1)
        self.assertTrue(bool((flips <= 10).all()) and bool((flips > 0).any()))        # 0.05 * 200 units
        self.assertTrue(bool(((found == 0) | (found == 1)).all()))
        reference = upper(hidden * mask).detach()
        output = upper(hidden * found)
        expected = (reference.softmax(-1) * (reference.log_softmax(-1) - output.log_softmax(-1))).sum(-1).mean()
        self.assertClose(loss.detach(), expected.detach(), atol=1e-6)
        self.assertGreater(loss.item(), 0.0)
        loss.backward()
        self.assertIsNotNone(upper[0].weight.grad)
        random = mask.clone()
        index = torch.randint(0, 200, (8, 10))
        random.scatter_(1, index, 1.0 - random.gather(1, index))                      # ten random flips instead
        other = upper(hidden * random).detach()
        baseline = (reference.softmax(-1) * (reference.log_softmax(-1) - other.log_softmax(-1))).sum(-1).mean()
        self.assertGreater(loss.item(), baseline.item())

    def test_supervised_and_quadratic_forms(self):
        upper = nn.Sequential(nn.Linear(100, 16), nn.Tanh(), nn.Linear(16, 4))
        hidden, targets = torch.randn(6, 100), torch.randint(0, 4, (6,))
        supervised = tr.AdversarialDropout(0.5, delta=0.1)
        mask = supervised.sample(hidden)
        loss, found = supervised(upper, hidden, mask, targets=targets, return_mask=True)
        self.assertClose(loss.detach(), F.cross_entropy(upper(hidden * found), targets).detach(), atol=1e-6)
        quadratic = tr.AdversarialDropout(0.5, delta=0.1, divergence="qe", scaling="inverted")
        logits = upper(quadratic.apply(hidden, mask))
        loss, found = quadratic(upper, hidden, mask, logits=logits, return_mask=True)
        output = upper(hidden * found * 2.0)
        self.assertClose(loss.detach(), (logits.softmax(-1) - output.softmax(-1)).pow(2).sum(-1).mean().detach(),
                         atol=1e-6)

    def test_apply_statistics_and_arguments(self):
        module = tr.AdversarialDropout(0.2)
        hidden = torch.randn(4, 10)
        mask = module.sample(hidden)
        self.assertClose(module.apply(hidden, mask), hidden * mask)
        self.assertClose(module.eval().apply(hidden), 0.8 * hidden)
        inverted = tr.AdversarialDropout(0.2, scaling="inverted")
        self.assertClose(inverted.apply(hidden, mask), hidden * mask / 0.8)
        self.assertClose(inverted.eval().apply(hidden), hidden)
        upper = nn.Sequential(nn.BatchNorm1d(10), nn.Linear(10, 3))
        tr.AdversarialDropout(0.2, delta=0.2)(upper, hidden, mask)
        self.assertEqual(int(upper[0].num_batches_tracked), 0)
        tr.AdversarialDropout(0.2, delta=0.2, freeze_stats=False)(upper, hidden, mask)
        self.assertEqual(int(upper[0].num_batches_tracked), 3)       # reference, linearisation, adversarial pass
        self.assertIn("delta=0.005", repr(module))
        for options in ({"divergence": "js"}, {"scaling": "none"}, {"bound": "linf"}, {"p": 1.0}):
            with self.assertRaises(ValueError):
                tr.AdversarialDropout(**options)


class TestResidualDropPath(TestCase):
    def test_mask(self):
        x = torch.randn(64, 5, 6)
        mask = S.drop_path_mask(x, 0.25)
        self.assertEqual(mask.shape, (64, 1, 1))
        self.assertClose(mask.unique(), torch.tensor([0.0, 1 / 0.75]))
        self.assertClose(S.drop_path_mask(x, 0.25, training=False), torch.ones(64, 1, 1))
        self.assertClose(S.drop_path_mask(x, 0.25, scaling="expectation").unique(), torch.tensor([0.0, 1.0]))
        self.assertClose(S.drop_path_mask(x, 0.25, False, scaling="expectation"), torch.full((64, 1, 1), 0.75))
        self.assertEqual(S.drop_path_mask(x, 0.25, mode="batch").shape, (1, 1, 1))
        torch.manual_seed(3)
        product = x * tr.DropPath(0.25).mask(x)
        torch.manual_seed(3)
        self.assertClose(product, tr.drop_path(x, 0.25))

    def test_same_numbers_as_drop_path_with_fewer_rows_computed(self):
        branch = nn.Linear(6, 6)
        seen = []
        hook = branch.register_forward_hook(lambda module, inputs, output: seen.append(inputs[0].shape[0]))
        x = torch.randn(64, 5, 6)
        torch.manual_seed(7)
        fast = tr.residual_drop_path(x, branch, 0.4)
        self.assertEqual(len(seen), 1)
        torch.manual_seed(7)
        kept = int((S.drop_path_mask(x, 0.4) != 0).sum())
        self.assertEqual(seen[0], kept)                              # only the kept examples were computed
        self.assertLess(kept, 64)
        torch.manual_seed(7)
        slow = x + tr.drop_path(branch(x), 0.4)
        self.assertClose(fast.detach(), slow.detach(), atol=1e-6)
        hook.remove()
        fast.sum().backward()
        self.assertIsNotNone(branch.weight.grad)

    def test_inference_and_edge_cases(self):
        branch = nn.Linear(6, 6)
        x = torch.randn(8, 6)
        with torch.no_grad():
            self.assertClose(tr.residual_drop_path(x, branch, 0.4, False), x + branch(x))
            self.assertClose(tr.residual_drop_path(x, branch, 0.4, False, scaling="expectation"), x + 0.6 * branch(x))
            self.assertClose(tr.residual_drop_path(x, branch, 0.0), x + branch(x))

            def never(_):
                raise AssertionError("the branch must not be called")

            self.assertIs(tr.residual_drop_path(x, never, 1.0), x)
            self.assertIs(tr.residual_drop_path(x, never, mask=torch.zeros(1, 1)), x)
            results = {tr.residual_drop_path(x, branch, 0.5, mode="batch").equal(x) for _ in range(30)}
            self.assertEqual(results, {True, False})                 # the whole mini-batch at once
        with self.assertRaises(ValueError):
            tr.residual_drop_path(x, branch, mask=torch.ones(8, 6))
        with self.assertRaises(ValueError):
            tr.residual_drop_path(x, branch, mask=torch.ones(3, 1))
        with self.assertRaises(ValueError):
            tr.residual_drop_path(x, nn.Linear(6, 4), 0.0)
        with self.assertRaises(ValueError):
            tr.residual_drop_path(x, nn.Linear(6, 4), mask=torch.tensor([1.0, 0, 1, 1, 0, 1, 1, 1]).reshape(8, 1))

    def test_one_draw_for_two_branches(self):
        attention, feed_forward = nn.Linear(6, 6), nn.Linear(6, 6)
        x = torch.randn(32, 4, 6)
        with torch.no_grad():
            mask = S.drop_path_mask(x, 0.5)
            z = tr.residual_drop_path(x, attention, mask=mask)
            out = tr.residual_drop_path(z, feed_forward, mask=mask)
            dropped = mask.flatten() == 0
            self.assertTrue(torch.equal(out[dropped], x[dropped]))   # the whole block is skipped
            y = x + 2.0 * attention(x)
            self.assertClose(out[~dropped], (y + 2.0 * feed_forward(y))[~dropped], atol=1e-5)


class TestDropAttention(TestCase):
    def attention(self, *shape):
        return torch.rand(*shape).softmax(dim=-1)

    def test_rows_still_sum_to_one(self):
        attention = self.attention(4, 2, 50, 60)
        out = T.drop_attention(attention, 0.3)
        self.assertClose(out.sum(dim=-1), torch.ones(4, 2, 50), atol=1e-5)
        self.assertAlmostEqual((out == 0).float().mean().item(), 0.3, delta=0.02)
        self.assertIs(T.drop_attention(attention, 0.3, training=False), attention)
        self.assertIs(T.drop_attention(attention, 0.0), attention)
        self.assertClose(T.drop_attention(attention, 1.0), attention)                 # empty rows are left alone

    def test_rescaling_rules(self):
        ones = torch.ones(8, 40, 40)
        self.assertClose(T.drop_attention(ones, 0.2, rescale="none").unique(), torch.tensor([0.0, 1.0]))
        self.assertClose(T.drop_attention(ones, 0.2, rescale="inverted").unique(), torch.tensor([0.0, 1.25]))
        attention = self.attention(8, 40, 40)
        mean = torch.zeros_like(attention)
        for _ in range(3000):
            mean += T.drop_attention(attention, 0.2, rescale="inverted") / 3000
        self.assertClose(mean, attention, atol=0.01)

    def run_lengths(self, row):
        lengths, current = [], 0
        for value in row.tolist():
            if value == 0:
                current += 1
            elif current:
                lengths.append(current)
                current = 0
        return lengths                                               # a run that reaches the end is not counted

    def test_windows(self):
        ones = torch.ones(200, 1, 80)
        out = T.drop_attention(ones, 0.3, window=3, rescale="none")[:, 0]
        lengths = [length for row in out for length in self.run_lengths(row)]
        self.assertGreaterEqual(min(lengths), 3)
        self.assertIn(3, lengths)
        self.assertAlmostEqual((out == 0).float().mean().item(), 1 - (1 - 0.1) ** 3, delta=0.02)
        self.assertClose(tr.DropAttention(0.3, 3).keep_probability(), 0.9 ** 3)

    def test_columns_and_heads(self):
        ones = torch.ones(16, 4, 30, 30)
        columns = T.drop_attention(ones, 0.3, variant="column", rescale="none") == 0
        self.assertTrue(torch.equal(columns.all(dim=-2), columns.any(dim=-2)))        # a key goes for every query
        self.assertFalse(torch.equal(columns[:, 0], columns[:, 1]))
        shared = T.drop_attention(ones, 0.3, rescale="none", share_heads=True)
        self.assertClose(shared, shared[:, :1].expand_as(shared))
        both = T.drop_attention(ones, 0.3, variant="column", rescale="none", share_heads=True)
        self.assertClose(both, both[:, :1, :1].expand_as(both))

    def test_module_and_block(self):
        module = tr.DropAttention()
        self.assertEqual(module.p, 0.2)
        attention = self.attention(2, 5, 5)
        self.assertIs(module.eval()(attention), attention)
        self.assertIn("window=1", repr(module))
        for options in ({"window": 0}, {"variant": "row"}, {"rescale": "sum"}):
            with self.assertRaises(ValueError):
                tr.DropAttention(0.2, **options)
        with self.assertRaises(ValueError):
            T.drop_attention(torch.ones(5), 0.2)
        block = tr.SelfAttention(16, num_heads=4, drop_attention=0.5, attention_window=2)
        plain = tr.SelfAttention(16, num_heads=4)
        plain.load_state_dict(block.state_dict())
        x = torch.randn(3, 7, 16)
        with torch.no_grad():
            self.assertFalse(torch.allclose(block(x), plain(x)))
            self.assertClose(block.eval()(x), plain.eval()(x))


class TestExplicitDropout(TestCase):
    def test_linear_penalty(self):
        x = torch.randn(5, 4, dtype=torch.float64)
        weight = torch.randn(3, 4, dtype=torch.float64)
        value = T.explicit_dropout_linear(x, weight, 0.3)
        self.assertClose(value, 0.5 * 0.09 * (x @ weight.t()).pow(2).sum(), atol=1e-12)
        dropped = x * torch.empty(40000, 5, 4, dtype=torch.float64).bernoulli_(0.3)   # the part dropout removes
        sampled = 0.5 * (dropped @ weight.t()).pow(2).sum(dim=(1, 2)).mean()
        exact = T.explicit_dropout_linear(x, weight, 0.3, exact=True)
        self.assertClose(exact, sampled, rtol=0.03, atol=0.0)
        self.assertGreater(exact.item(), value.item())
        batch = torch.randn(6, 5, 4, dtype=torch.float64)
        each = torch.stack([T.explicit_dropout_linear(b, weight, 0.3) for b in batch])
        self.assertClose(T.explicit_dropout_linear(batch, weight, 0.3), each.mean(), atol=1e-12)

    def test_attention_penalties(self):
        x = torch.randn(5, 4, dtype=torch.float64)
        w_q, w_k, w_v = (torch.randn(3, 4, dtype=torch.float64) for _ in range(3))
        expected = 0.5 * 0.04 * (x @ w_q.t() @ w_k @ x.t()).pow(2).sum()
        self.assertClose(T.explicit_dropout_attention(x, w_q, w_k), expected, atol=1e-10)
        attention = torch.rand(5, 5, dtype=torch.float64).softmax(dim=-1)
        self.assertClose(T.explicit_dropout_mixed(attention, x, w_v),
                         0.5 * 0.04 * (attention @ x @ w_v.t()).pow(2).sum(), atol=1e-12)
        batch = torch.randn(3, 5, 4, dtype=torch.float64)
        each = torch.stack([T.explicit_dropout_attention(b, w_q, w_k) for b in batch])
        self.assertClose(T.explicit_dropout_attention(batch, w_q, w_k), each.mean(), atol=1e-10)

    def test_module(self):
        module = tr.ExplicitDropout()
        self.assertEqual(module.p, 0.2)
        layer = nn.Linear(4, 3)
        x = torch.randn(2, 5, 4, requires_grad=True)
        value = module(x, layer.weight)
        self.assertClose(value.detach(), T.explicit_dropout_linear(x, layer.weight, 0.2).detach())
        value.backward()
        self.assertIsNotNone(layer.weight.grad)
        self.assertIsNotNone(x.grad)
        self.assertEqual(list(module.parameters()), [])
        w = torch.randn(3, 4)
        self.assertClose(module.attention(x.detach(), w, w), T.explicit_dropout_attention(x.detach(), w, w, 0.2))
        attention = torch.rand(2, 5, 5).softmax(-1)
        self.assertClose(module.mixed(attention, x.detach(), w), T.explicit_dropout_mixed(attention, x.detach(), w))
        self.assertEqual(T.explicit_dropout_linear(x.detach(), w, 0.0).item(), 0.0)
        self.assertIn("exact=True", repr(tr.ExplicitDropout(exact=True)))
        with self.assertRaises(ValueError):
            tr.ExplicitDropout(1.5)

    def test_cards(self):
        for name in ("shake_shake", "shake_drop", "swapout", "max_dropout", "spectral_dropout",
                     "adversarial_dropout"):
            self.assertIn(name, tr.available("structured"))
        for name in ("drop_attention", "explicit_dropout"):
            self.assertIn(name, tr.available("transformer"))
        self.assertEqual(len(tr.available("structured")), 10)
        self.assertEqual(len(tr.available("transformer")), 5)


if __name__ == "__main__":
    unittest.main()
