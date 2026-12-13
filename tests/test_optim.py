"""Sharpness-aware steps, gradient noise and early stopping."""
from __future__ import annotations

import copy
import math
import unittest

import torch.nn.functional as F
from _helpers import TestCase, nn, torch, tr

optim = tr.optim
A = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)


def quadratic(start=(1.0, -2.0, 0.5)):
    """A parameter ``w`` with the loss ``0.5 * sum(A * w^2)``, whose gradient is ``A * w``."""
    w = nn.Parameter(torch.tensor(start, dtype=torch.float64))
    return w, (lambda: 0.5 * (A * w * w).sum())


def closure_for(wrapper, loss_fn):
    def closure():
        wrapper.zero_grad()
        loss = loss_fn()
        loss.backward()
        return loss
    return closure


class TestSAM(TestCase):
    def test_one_step_by_hand(self):
        w, loss_fn = quadratic()
        start = w.detach().clone()
        sam = optim.SAM(torch.optim.SGD([w], lr=0.1), rho=0.05)
        loss = sam.step(closure_for(sam, loss_fn))
        g = A * start
        perturbed = start + 0.05 * g / g.norm()
        self.assertClose(w.detach(), start - 0.1 * A * perturbed, atol=1e-12)
        self.assertClose(loss.detach(), 0.5 * (A * start * start).sum(), atol=1e-12)
        self.assertAlmostEqual(sam.last_grad_norm, g.norm().item(), places=12)
        self.assertFalse(sam.perturbed)

    def test_the_two_halves(self):
        w, loss_fn = quadratic()
        start = w.detach().clone()
        sam = optim.SAM(torch.optim.SGD([w], lr=0.1), rho=0.2)
        loss_fn().backward()
        sam.first_step()
        g = A * start
        self.assertTrue(sam.perturbed)
        self.assertClose(w.detach(), start + 0.2 * g / g.norm(), atol=1e-12)
        self.assertIsNone(w.grad)                                # cleared for the second pass
        with self.assertRaises(RuntimeError):
            sam.first_step()
        sam.restore()
        self.assertTrue(torch.equal(w.detach(), start))          # exactly, not up to rounding
        with self.assertRaises(RuntimeError):
            sam.second_step()
        with self.assertRaises(RuntimeError):
            sam.first_step()                                     # no gradients

    def test_maximum_norm(self):
        w, loss_fn = quadratic()
        start = w.detach().clone()
        sam = optim.SAM(torch.optim.SGD([w], lr=0.1), rho=0.05, norm=float("inf"))
        loss_fn().backward()
        sam.first_step()
        self.assertClose(w.detach(), start + 0.05 * torch.sign(A * start), atol=1e-12)
        sam.restore()

    def test_asam_scales_with_the_weights(self):
        weight = nn.Parameter(torch.tensor([[1.0, -2.0], [0.5, 4.0]], dtype=torch.float64))
        bias = nn.Parameter(torch.tensor([0.3, -0.1], dtype=torch.float64))
        start_w, start_b = weight.detach().clone(), bias.detach().clone()
        sam = optim.SAM(torch.optim.SGD([weight, bias], lr=0.1), rho=0.5, adaptive=True, eta=0.01)
        ((weight ** 3).sum() + (bias ** 2).sum()).backward()
        g_w, g_b = 3 * start_w ** 2, 2 * start_b
        scale = start_w.abs() + 0.01                             # biases are not rescaled
        norm = torch.sqrt((scale * g_w).pow(2).sum() + g_b.pow(2).sum())
        sam.first_step()
        self.assertClose(weight.detach(), start_w + 0.5 * scale * scale * g_w / norm, atol=1e-12)
        self.assertClose(bias.detach(), start_b + 0.5 * g_b / norm, atol=1e-12)
        self.assertAlmostEqual(sam.last_grad_norm, norm.item(), places=12)
        sam.restore()

    def test_asam_is_invariant_to_rescaling_of_the_weights(self):
        """Scaling a weight by c scales its ASAM perturbation by c as well (for eta = 0)."""
        moves = []
        for c in (1.0, 10.0):
            weight = nn.Parameter(c * torch.tensor([[1.0, -2.0], [0.5, 4.0]], dtype=torch.float64))
            sam = optim.SAM(torch.optim.SGD([weight], lr=0.1), rho=0.5, adaptive="element", eta=0.0)
            before = weight.detach().clone()
            ((weight / c) ** 3).sum().backward()                 # the same function of the unscaled weight
            sam.first_step()
            moves.append((weight.detach() - before) / c)
            sam.restore()
        self.assertClose(moves[0], moves[1], atol=1e-12)

    def test_filter_mode_uses_the_norm_of_each_filter(self):
        kernel = nn.Parameter(torch.randn(3, 2, 2, 2, dtype=torch.float64))
        start = kernel.detach().clone()
        sam = optim.SAM(torch.optim.SGD([kernel], lr=0.1), rho=0.5, adaptive="filter")
        (kernel ** 2).sum().backward()
        g = 2 * start
        scale = (start.flatten(1).norm(dim=1) + 0.01).view(3, 1, 1, 1)
        sam.first_step()
        self.assertClose(kernel.detach(), start + 0.5 * scale * scale * g / (scale * g).norm(), atol=1e-12)
        sam.restore()

    def test_a_group_can_carry_its_own_radius(self):
        a = nn.Parameter(torch.tensor([3.0], dtype=torch.float64))
        b = nn.Parameter(torch.tensor([4.0], dtype=torch.float64))
        base = torch.optim.SGD([{"params": [a]}, {"params": [b], "rho": 0.0}], lr=0.1)
        sam = optim.SAM(base, rho=1.0)
        (a + b).sum().backward()                                 # gradient (1, 1), norm sqrt(2)
        sam.first_step()
        self.assertClose(a.detach(), 3.0 + 1.0 / math.sqrt(2.0), atol=1e-12)
        self.assertClose(b.detach(), 4.0, atol=1e-12)
        self.assertIs(sam.param_groups, base.param_groups)
        sam.restore()

    def test_an_exception_in_the_second_pass_restores_the_weights(self):
        w, loss_fn = quadratic()
        start = w.detach().clone()
        sam = optim.SAM(torch.optim.SGD([w], lr=0.1), rho=0.5)
        calls = []

        def closure():
            calls.append(1)
            if len(calls) == 2:
                raise ValueError("second pass")
            sam.zero_grad()
            loss = loss_fn()
            loss.backward()
            return loss

        with self.assertRaises(ValueError):
            sam.step(closure)
        self.assertTrue(torch.equal(w.detach(), start))
        self.assertFalse(sam.perturbed)

    def test_the_second_pass_can_skip_the_running_statistics(self):
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(6, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 3))
        reference = copy.deepcopy(model)
        x, y = torch.randn(16, 6), torch.randint(0, 3, (16,))
        sam = optim.SAM(torch.optim.SGD(model.parameters(), lr=0.1), rho=0.5)
        sam.step(closure_for(sam, lambda: F.cross_entropy(model(x), y)), model=model)
        reference(x)                                             # one training pass at the starting weights
        self.assertEqual(int(model[1].num_batches_tracked), 1)
        self.assertClose(model[1].running_mean, reference[1].running_mean)
        self.assertClose(model[1].running_var, reference[1].running_var)
        self.assertTrue(model[1].track_running_stats)
        sam.step(closure_for(sam, lambda: F.cross_entropy(model(x), y)))        # without model=: both passes count
        self.assertEqual(int(model[1].num_batches_tracked), 3)

    def test_it_lowers_the_loss_of_a_small_network(self):
        for kwargs in ({}, {"adaptive": True, "rho": 0.5}, {"norm": float("inf"), "rho": 0.01},
                       {"adaptive": "filter", "rho": 0.5}):
            with self.subTest(kwargs=kwargs):
                torch.manual_seed(1)
                model = nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 3))
                x, y = torch.randn(32, 6), torch.randint(0, 3, (32,))
                sam = optim.SAM(torch.optim.SGD(model.parameters(), lr=0.2), **kwargs)
                closure = closure_for(sam, lambda: F.cross_entropy(model(x), y))
                first = sam.step(closure).item()
                for _ in range(60):
                    last = sam.step(closure).item()
                self.assertLess(last, first - 0.1)

    def test_arguments_and_state(self):
        w, _ = quadratic()
        base = torch.optim.SGD([w], lr=0.1, momentum=0.9)
        with self.assertRaises(TypeError):
            optim.SAM([w])
        with self.assertRaises(ValueError):
            optim.SAM(base, rho=-1.0)
        with self.assertRaises(ValueError):
            optim.SAM(base, adaptive="layer")
        with self.assertRaises(ValueError):
            optim.SAM(base, norm=1)
        sam = optim.SAM(base, rho=0.3)
        state = sam.state_dict()
        other = optim.SAM(torch.optim.SGD([w], lr=0.5, momentum=0.9), rho=0.05)
        other.load_state_dict(state)
        self.assertEqual(other.rho, 0.3)
        self.assertEqual(other.optimizer.param_groups[0]["lr"], 0.1)
        self.assertIn("SAM(SGD", repr(sam))


class TestFriendlySAM(TestCase):
    def test_two_steps_by_hand(self):
        w, loss_fn = quadratic()
        w0 = w.detach().clone()
        sam = optim.FriendlySAM(torch.optim.SGD([w], lr=0.1), rho=0.05, sigma=1.0, lam=0.6)
        closure = closure_for(sam, loss_fn)
        sam.step(closure)
        g0 = A * w0
        m = 0.4 * g0                                             # the average starts at zero
        d = g0 - m
        w1 = w0 - 0.1 * A * (w0 + 0.05 * d / d.norm())
        self.assertClose(w.detach(), w1, atol=1e-12)
        sam.step(closure)
        g1 = A * w1
        m = 0.6 * m + 0.4 * g1
        d = g1 - m
        w2 = w1 - 0.1 * A * (w1 + 0.05 * d / d.norm())
        self.assertClose(w.detach(), w2, atol=1e-12)

    def test_sigma_zero_is_sam(self):
        results = []
        for cls, kwargs in ((optim.SAM, {}), (optim.FriendlySAM, {"sigma": 0.0})):
            w, loss_fn = quadratic()
            sam = cls(torch.optim.SGD([w], lr=0.1), rho=0.1, **kwargs)
            for _ in range(3):
                sam.step(closure_for(sam, loss_fn))
            results.append(w.detach().clone())
        self.assertClose(results[0], results[1], atol=1e-12)

    def test_the_average_survives_a_state_dict(self):
        w, loss_fn = quadratic()
        sam = optim.FriendlySAM(torch.optim.SGD([w], lr=0.1), lam=0.6)
        sam.step(closure_for(sam, loss_fn))
        state = copy.deepcopy(sam.state_dict())
        clone_w = nn.Parameter(w.detach().clone())
        clone = optim.FriendlySAM(torch.optim.SGD([clone_w], lr=0.1), lam=0.6)
        clone.load_state_dict(state)
        sam.step(closure_for(sam, loss_fn))
        clone.step(closure_for(clone, lambda: 0.5 * (A * clone_w * clone_w).sum()))
        self.assertClose(clone_w.detach(), w.detach(), atol=1e-12)
        with self.assertRaises(ValueError):
            optim.FriendlySAM(torch.optim.SGD([w], lr=0.1), lam=1.0)


class TestGSAM(TestCase):
    def test_one_step_by_hand(self):
        w, loss_fn = quadratic()
        w0 = w.detach().clone()
        sam = optim.GSAM(torch.optim.SGD([w], lr=0.1), rho=0.2, alpha=0.3)
        sam.step(closure_for(sam, loss_fn))
        g = A * w0
        g_p = A * (w0 + 0.2 * g / g.norm())
        orthogonal = g - (g @ g_p) / (g_p @ g_p) * g_p
        self.assertClose(orthogonal @ g_p, 0.0, atol=1e-12)
        self.assertClose(w.detach(), w0 - 0.1 * (g_p - 0.3 * orthogonal), atol=1e-12)

    def test_alpha_zero_is_sam(self):
        results = []
        for cls, kwargs in ((optim.SAM, {}), (optim.GSAM, {"alpha": 0.0})):
            w, loss_fn = quadratic()
            sam = cls(torch.optim.SGD([w], lr=0.1), rho=0.1, **kwargs)
            sam.step(closure_for(sam, loss_fn))
            results.append(w.detach().clone())
        self.assertClose(results[0], results[1], atol=1e-12)

    def test_radius_schedule(self):
        self.assertAlmostEqual(optim.gsam_rho(0.1, 0.0, 0.1, 0.02, 0.04), 0.04)
        self.assertAlmostEqual(optim.gsam_rho(0.0, 0.0, 0.1, 0.02, 0.04), 0.02)
        self.assertAlmostEqual(optim.gsam_rho(0.05, 0.0, 0.1, 0.02, 0.04), 0.03)
        self.assertEqual(optim.gsam_rho(0.1, 0.1, 0.1, 0.02, 0.04), 0.04)


class TestGradientNoise(TestCase):
    def test_schedule_and_size_of_the_noise(self):
        weight = nn.Parameter(torch.zeros(200, 200))
        unused = nn.Parameter(torch.zeros(3))
        noise = optim.GradientNoise([weight, unused], eta=0.3, gamma=0.55)
        self.assertAlmostEqual(noise.std, math.sqrt(0.3))
        weight.grad = torch.zeros_like(weight)
        noise.step()
        self.assertAlmostEqual(weight.grad.std().item(), math.sqrt(0.3), delta=0.01)
        self.assertAlmostEqual(weight.grad.mean().item(), 0.0, delta=0.01)
        self.assertIsNone(unused.grad)
        self.assertEqual(noise.t, 1)
        self.assertAlmostEqual(noise.std, math.sqrt(0.3 / 2 ** 0.55))
        for _ in range(9):
            noise.step()
        self.assertAlmostEqual(noise.std, math.sqrt(0.3 / 11 ** 0.55))
        self.assertIn("t=10", repr(noise))

    def test_function_and_arguments(self):
        model = nn.Linear(4, 2)
        model(torch.randn(3, 4)).sum().backward()
        before = model.weight.grad.clone()
        optim.add_gradient_noise_(model, 0.0)
        self.assertTrue(torch.equal(model.weight.grad, before))
        optim.add_gradient_noise_(model, 0.5)
        self.assertFalse(torch.equal(model.weight.grad, before))
        with self.assertRaises(ValueError):
            optim.add_gradient_noise_(model, -1.0)
        with self.assertRaises(ValueError):
            optim.GradientNoise(model, eta=-0.1)
        self.assertEqual(len(optim.GradientNoise(model).params), 2)


class TestEarlyStopping(TestCase):
    def test_patience(self):
        stop = optim.EarlyStopping(patience=2)
        self.assertEqual([stop.step(v) for v in (1.0, 0.9, 0.95, 0.97, 0.5)], [False, False, False, True, False])
        self.assertEqual((stop.best, stop.best_step, stop.bad_steps, stop.steps), (0.5, 5, 0, 5))

    def test_mode_and_min_delta(self):
        stop = optim.EarlyStopping(patience=1, mode="max", min_delta=0.05)
        self.assertFalse(stop.step(0.50))
        self.assertTrue(stop.step(0.54))                         # not more than min_delta better
        self.assertFalse(stop.step(torch.tensor(0.56)))
        self.assertEqual(stop.best, torch.tensor(0.56).item())
        with self.assertRaises(ValueError):
            optim.EarlyStopping(patience=0)
        with self.assertRaises(ValueError):
            optim.EarlyStopping(mode="up")

    def test_the_best_weights_come_back(self):
        model = nn.Linear(2, 1)
        stop = optim.EarlyStopping(patience=3)
        stop.step(1.0, model)
        best = copy.deepcopy(model.state_dict())
        with torch.no_grad():
            model.weight.add_(1.0)
        stop.step(2.0, model)
        stop.restore(model)
        self.assertTrue(torch.equal(model.weight, best["weight"]))
        with self.assertRaises(RuntimeError):
            optim.EarlyStopping(keep_best=False).restore(model)


class TestPrechelt(TestCase):
    def test_generalization_loss(self):
        stop = optim.PrecheltStopping("GL", 5.0)
        self.assertEqual([stop.step(v) for v in (1.0, 0.9, 0.93, 0.96)], [False, False, False, True])
        self.assertAlmostEqual(stop.generalization_loss(), 100 * (0.96 / 0.9 - 1))
        self.assertEqual((stop.best, stop.best_step, stop.reason, stop.epoch), (0.9, 2, "GL", 4))
        self.assertTrue(stop.step(0.5))                          # once stopped, it stays stopped

    def test_progress_quotient(self):
        stop = optim.PrecheltStopping("PQ", 0.5, strip=2)
        self.assertFalse(stop.step(1.0, 1.0))
        self.assertFalse(stop.step(0.9, 0.8))                    # end of strip 1: GL = 0
        self.assertFalse(stop.step(0.95, 0.7))
        self.assertTrue(stop.step(1.2, 0.69))                    # end of strip 2
        progress = 1000 * ((0.7 + 0.69) / (2 * 0.69) - 1)
        self.assertAlmostEqual(stop.progress(), progress)
        self.assertGreater(100 * (1.2 / 0.9 - 1) / progress, 0.5)
        with self.assertRaises(ValueError):
            fresh = optim.PrecheltStopping("PQ", 0.5, strip=1)
            fresh.step(1.0)

    def test_successive_increases(self):
        stop = optim.PrecheltStopping("UP", 2, strip=2)
        values = (1.0, 0.9, 0.95, 0.96, 0.97, 0.99, 1.1, 1.2)
        self.assertEqual([stop.step(v) for v in values], [False, False, False, False, False, True, True, True])
        stop = optim.PrecheltStopping("up", 2, strip=2)
        values = (1.0, 0.9, 0.95, 0.96, 0.97, 0.80, 1.1, 0.99)   # the run of increases is broken at epoch 6
        self.assertEqual([stop.step(v) for v in values], [False] * 8)
        with self.assertRaises(ValueError):
            optim.PrecheltStopping("UP", 1.5)

    def test_minimal_progress_and_arguments(self):
        stop = optim.PrecheltStopping("GL", 50.0, strip=2, min_progress=0.1)
        self.assertFalse(stop.step(1.0, 1.0))
        self.assertFalse(stop.step(1.0, 0.5))
        self.assertFalse(stop.step(1.0, 0.5))
        self.assertTrue(stop.step(1.0, 0.5))                     # no progress in the strip
        self.assertEqual(stop.reason, "progress")
        with self.assertRaises(ValueError):
            optim.PrecheltStopping("XX", 1.0)
        with self.assertRaises(ValueError):
            optim.PrecheltStopping("GL", 1.0).step(0.0)
        with self.assertRaises(ValueError):
            optim.PrecheltStopping("GL", 1.0).step(1.0, -1.0)
        model = nn.Linear(2, 1)
        stop = optim.PrecheltStopping("GL", 1.0)
        stop.step(1.0, model=model)
        with torch.no_grad():
            model.weight.zero_()
        stop.restore(model)
        self.assertNotEqual(model.weight.abs().sum().item(), 0.0)

    def test_cards(self):
        self.assertEqual(tr.available("optimization"), ["early_stopping", "friendly_sam", "gradient_noise", "gsam",
                                                        "prechelt_stopping", "sam"])
        self.assertIs(tr.get("sam"), optim.SAM)


class TestFrozenRunningStats(TestCase):
    def test_statistics_are_not_updated_inside_the_block(self):
        model = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4))
        x = torch.randn(8, 4)
        model(x)
        mean = model[1].running_mean.clone()
        with tr.frozen_running_stats(model, None):
            inside = model(x)
            self.assertFalse(model[1].track_running_stats)
        self.assertTrue(model[1].track_running_stats)
        self.assertTrue(torch.equal(model[1].running_mean, mean))
        self.assertEqual(int(model[1].num_batches_tracked), 1)
        self.assertClose(inside.mean(dim=0), model[1].bias.detach().expand(4), atol=1e-5)     # batch statistics
        model.eval()
        with tr.frozen_running_stats(model):
            evaluated = model(x)
        self.assertClose(evaluated, model(x))                    # evaluation mode is not affected

    def test_the_flag_comes_back_after_an_exception(self):
        model = nn.BatchNorm1d(3)
        with self.assertRaises(KeyError):
            with tr.frozen_running_stats(model):
                raise KeyError("x")
        self.assertTrue(model.track_running_stats)


if __name__ == "__main__":
    unittest.main()
