"""Penalties and constraints added in 0.2.0: derivatives, singular values, and anchors."""
from __future__ import annotations

import math
import unittest

import torch.nn.functional as F
from _helpers import TestCase, mlp, nn, torch, tr

P = tr.penalties


def top_singular(weight: torch.Tensor) -> torch.Tensor:
    return torch.linalg.svdvals(weight.detach().reshape(weight.shape[0], -1))[0]


class TestJacobian(TestCase):
    def test_exact_norm_of_a_linear_map(self):
        model = nn.Linear(5, 3)
        x = torch.randn(7, 5, requires_grad=True)
        value = P.jacobian_penalty(model(x), x, -1, reduction="none")
        self.assertClose(value.detach(), model.weight.detach().pow(2).sum().expand(7), atol=1e-5)

    def test_exact_norm_against_autograd(self):
        model = nn.Sequential(nn.Linear(5, 8), nn.Tanh(), nn.Linear(8, 3)).double()
        x = torch.randn(4, 5, dtype=torch.float64, requires_grad=True)
        value = P.jacobian_penalty(model(x), x, -1, reduction="none")
        for row in range(4):
            jacobian = torch.autograd.functional.jacobian(model, x[row].detach())
            self.assertClose(value[row].detach(), jacobian.pow(2).sum(), atol=1e-10)

    def test_random_projections_are_unbiased(self):
        model = nn.Sequential(nn.Linear(5, 8), nn.Tanh(), nn.Linear(8, 3)).double()
        x = torch.randn(32, 5, dtype=torch.float64, requires_grad=True)
        logits = model(x)
        exact = P.jacobian_penalty(logits, x, -1, create_graph=False)
        estimate = P.jacobian_penalty(logits, x, 400, create_graph=False)
        self.assertClose(estimate, exact, rtol=0.05, atol=0.0)
        one = P.jacobian_penalty(logits, x, 1, reduction="none", create_graph=False)
        self.assertEqual(one.shape, (32,))
        self.assertTrue(bool((one >= 0).all()))

    def test_reductions_and_graph(self):
        model = nn.Linear(5, 3)
        x = torch.randn(6, 5, requires_grad=True)
        logits = model(x)
        each = P.jacobian_penalty(logits, x, -1, reduction="none")
        self.assertClose(P.jacobian_penalty(logits, x, -1).detach(), each.mean().detach())
        self.assertClose(P.jacobian_penalty(logits, x, -1, reduction="sum").detach(), each.sum().detach(), atol=1e-5)
        self.assertClose(P.jacobian_penalty(logits, x, -1, reduction="max").detach(), each.max().detach())
        self.assertFalse(P.jacobian_penalty(logits, x, -1, create_graph=False).requires_grad)
        P.jacobian_penalty(logits, x, -1).backward()
        self.assertClose(model.weight.grad, 2.0 * model.weight.detach(), atol=1e-5)      # d |W|^2 / dW
        for bad in (0, -2):
            with self.assertRaises(ValueError):
                P.jacobian_penalty(model(x), x, bad)
        with self.assertRaises(ValueError):
            P.jacobian_penalty(model(x), x, -1, reduction="median")

    def test_module_and_images(self):
        model = nn.Sequential(nn.Conv2d(2, 3, 3), nn.Flatten(), nn.Linear(3 * 4 * 4, 5))
        x = torch.randn(3, 2, 6, 6, requires_grad=True)
        regulariser = P.JacobianRegularizer(n_proj=-1)
        value = regulariser(model(x), x)
        self.assertEqual(value.shape, ())
        self.assertGreater(value.item(), 0.0)
        self.assertIn("n_proj=-1", repr(regulariser))
        torch.manual_seed(4)
        a = P.JacobianRegularizer()(model(x), x)
        torch.manual_seed(4)
        b = P.jacobian_penalty(model(x), x, 1)
        self.assertClose(a.detach(), b.detach())


class TestInputGradient(TestCase):
    def test_cross_entropy_of_a_linear_model(self):
        model = nn.Linear(5, 4)
        x = torch.randn(6, 5, requires_grad=True)
        y = torch.randint(0, 4, (6,))
        logits = model(x)
        each = F.cross_entropy(logits, y, reduction="none")
        value = P.input_gradient_penalty(each, x, reduction="none")
        gradient = (logits.softmax(-1) - F.one_hot(y, 4)).detach() @ model.weight.detach()   # W^T (p - y)
        self.assertClose(value.detach(), gradient.pow(2).sum(dim=1), atol=1e-6)
        self.assertClose(P.input_gradient_penalty(each, x).detach(), gradient.pow(2).sum(dim=1).mean(), atol=1e-6)
        self.assertClose(P.input_gradient_penalty(each.sum(), x, reduction="sum").detach(),
                         gradient.pow(2).sum(), atol=1e-6)                                # a scalar is the sum
        self.assertClose(P.InputGradientPenalty("max")(each, x).detach(), gradient.pow(2).sum(dim=1).max(), atol=1e-6)

    def test_it_can_be_trained(self):
        model = nn.Sequential(nn.Linear(5, 8), nn.Tanh(), nn.Linear(8, 3))
        x = torch.randn(6, 5, requires_grad=True)
        y = torch.randint(0, 3, (6,))
        penalty = P.InputGradientPenalty()(F.cross_entropy(model(x), y, reduction="none"), x)
        penalty.backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters() if p.ndim == 2))
        measured = P.input_gradient_penalty(F.cross_entropy(model(x), y, reduction="none"), x, create_graph=False)
        self.assertFalse(measured.requires_grad)


class TestHessianPenalty(TestCase):
    def quadratic(self, matrix):
        return lambda z: ((z @ matrix) * z).sum(dim=1)                       # z^T A z, one value per row

    def test_a_diagonal_hessian_costs_nothing(self):
        z = torch.randn(8, 4, dtype=torch.float64)
        diagonal = torch.diag(torch.tensor([1.0, -2.0, 0.5, 3.0], dtype=torch.float64))
        self.assertClose(P.hessian_penalty(self.quadratic(diagonal), z, k=6), 0.0, atol=1e-18)

    def test_it_estimates_twice_the_squared_off_diagonal_entries(self):
        matrix = torch.randn(4, 4, dtype=torch.float64)
        hessian = matrix + matrix.t()
        off = hessian - torch.diag(torch.diag(hessian))
        z = torch.randn(256, 4, dtype=torch.float64)
        value = P.hessian_penalty(self.quadratic(matrix), z, k=200, reduction="mean")
        self.assertClose(value, 2.0 * off.pow(2).sum(), rtol=0.05, atol=0.0)
        largest = P.hessian_penalty(self.quadratic(matrix), z, k=200)
        self.assertGreaterEqual(largest.item(), value.item())

    def test_several_outputs_are_summed(self):
        a, b = torch.randn(4, 4, dtype=torch.float64), torch.randn(4, 4, dtype=torch.float64)
        z = torch.randn(8, 4, dtype=torch.float64)
        f, g = self.quadratic(a), self.quadratic(b)
        values = []
        for fn in (lambda t: (f(t), g(t)), f, g):
            torch.manual_seed(9)
            values.append(P.hessian_penalty(fn, z))
        self.assertClose(values[0], values[1] + values[2], atol=1e-12)

    def test_a_given_centre_saves_a_pass(self):
        calls = []

        def fn(t):
            calls.append(1)
            return t.pow(2).sum(dim=1)

        z = torch.randn(4, 3)
        P.hessian_penalty(fn, z, k=3)
        self.assertEqual(len(calls), 7)
        del calls[:]
        P.HessianPenalty(k=3)(fn, z, fn_z=z.pow(2).sum(dim=1))
        self.assertEqual(len(calls), 6)

    def test_gradient_and_arguments(self):
        mixing = nn.Parameter(torch.randn(4, 4, dtype=torch.float64))
        z = torch.randn(16, 4, dtype=torch.float64)
        penalty = P.HessianPenalty(k=4, epsilon=0.1, reduction="mean")
        penalty(lambda t: ((t @ mixing) * t).sum(dim=1), z).backward()
        self.assertTrue(bool(torch.isfinite(mixing.grad).all()))
        self.assertGreater(mixing.grad.abs().sum().item(), 0.0)
        self.assertIn("k=4", repr(penalty))
        with self.assertRaises(ValueError):
            P.hessian_penalty(lambda t: t, z, k=1)
        with self.assertRaises(ValueError):
            P.hessian_penalty(lambda t: t, z, reduction="sum")


class TestRKHSBounds(TestCase):
    def test_perturbation_bound_of_a_linear_map(self):
        model = nn.Linear(5, 3, bias=False).double()
        x = torch.randn(6, 5, dtype=torch.float64)
        norms = model.weight.detach().norm(dim=1)
        value = P.perturbation_penalty(model, x, 0.7)
        self.assertClose(value.detach(), 0.7 * norms.sum(), atol=1e-10)          # sup_d w.d = radius |w|
        value.backward()
        self.assertClose(model.weight.grad, 0.7 * model.weight.detach() / norms[:, None], atol=1e-10)
        self.assertClose(P.perturbation_penalty(model, x, 0.7, classes=[1]).detach(), 0.7 * norms[1], atol=1e-10)
        self.assertClose(P.perturbation_penalty(model, x, 0.7, steps=1, step_size=0.1).detach(), 0.1 * norms.sum(),
                         atol=1e-10)                                             # one short step
        with self.assertRaises(ValueError):
            P.perturbation_penalty(model, x, 0.7, steps=0)

    def test_perturbation_bound_is_not_above_the_lipschitz_bound(self):
        model = nn.Sequential(nn.Linear(5, 8), nn.Tanh(), nn.Linear(8, 2)).double()
        x = torch.randn(10, 5, dtype=torch.float64)
        bound = top_singular(model[0].weight) * model[2].weight.detach().norm(dim=1).sum()    # tanh is 1-Lipschitz
        value = P.perturbation_penalty(model, x, 0.5).item()
        self.assertGreater(value, 0.0)
        self.assertLessEqual(value, 0.5 * bound.item() + 1e-9)

    def test_module(self):
        model = nn.Sequential(nn.Linear(5, 8), nn.Tanh(), nn.Linear(8, 3))
        x = torch.randn(6, 5, requires_grad=True)
        logits = model(x)
        self.assertClose(P.RKHSLowerBound()(logits, x).detach(),
                         P.jacobian_penalty(logits, x, -1, reduction="max").detach())
        bound = P.RKHSLowerBound("perturbation", radius=0.5, steps=3)
        self.assertClose(bound(model, x.detach()).detach(),
                         P.perturbation_penalty(model, x.detach(), 0.5, steps=3).detach(), atol=1e-6)
        self.assertIn("perturbation", repr(bound))
        with self.assertRaises(ValueError):
            P.RKHSLowerBound("deformation")


class TestSpectralNorm(TestCase):
    def test_exact_penalty(self):
        model = mlp()
        expected = top_singular(model[0].weight).pow(2) + top_singular(model[2].weight).pow(2)
        self.assertClose(P.spectral_norm_penalty(model).detach(), expected, atol=1e-5)
        conv = nn.Conv2d(3, 4, 3)
        self.assertClose(P.spectral_norm_penalty(conv).detach(), top_singular(conv.weight).pow(2), atol=1e-5)
        self.assertClose(P.spectral_norm_penalty(model, include="2.*").detach(), top_singular(model[2].weight).pow(2),
                         atol=1e-5)
        self.assertEqual(P.spectral_norm_penalty(model, include="nothing").item(), 0.0)

    def test_power_iteration_converges_to_the_exact_value(self):
        model = mlp()
        penalty = P.SpectralNormPenalty(model, iterations=300)
        self.assertClose(penalty().detach(), P.spectral_norm_penalty(model).detach(), rtol=1e-4, atol=0.0)
        self.assertEqual(penalty.names, ["0.weight", "2.weight"])
        self.assertEqual(list(penalty.parameters()), [])                     # the model is not owned
        self.assertEqual(sorted(penalty.state_dict()), ["v0", "v1"])
        self.assertIn("weights=2", repr(penalty))

    def test_one_iteration_per_call_improves_over_the_calls(self):
        model = nn.Linear(6, 8, bias=False)
        penalty = P.SpectralNormPenalty(model)
        exact = top_singular(model.weight).pow(2).item()
        first = penalty().item()
        for _ in range(300):
            last = penalty().item()
        self.assertLessEqual(first, exact * (1 + 1e-5))                      # a lower bound of the norm
        self.assertAlmostEqual(last, exact, delta=1e-4 * exact)

    def test_gradient_of_half_the_value_is_sigma_u_v(self):
        model = nn.Linear(6, 8, bias=False)
        penalty = P.SpectralNormPenalty(model, iterations=300)
        (0.5 * penalty()).backward()
        u, s, vh = torch.linalg.svd(model.weight.detach(), full_matrices=False)
        self.assertClose(model.weight.grad, s[0] * torch.outer(u[:, 0], vh[0]), atol=1e-3)

    def test_evaluation_does_not_move_the_vectors(self):
        model = mlp()
        penalty = P.SpectralNormPenalty(model)
        before = penalty.v0.clone()
        penalty.eval()
        penalty()
        self.assertClose(penalty.v0, before)
        penalty.train()
        penalty()
        self.assertFalse(torch.allclose(penalty.v0, before))
        with self.assertRaises(ValueError):
            P.SpectralNormPenalty(model, iterations=0)
        self.assertEqual(P.SpectralNormPenalty(model, include="nothing")().item(), 0.0)


class TestConstraints(TestCase):
    def test_spectral_projection_clips_the_singular_values(self):
        model = mlp()
        with torch.no_grad():
            model[0].weight.mul_(3.0)
        before = torch.linalg.svdvals(model[0].weight.detach())
        small = model[2].weight.detach().clone() * 0.01
        with torch.no_grad():
            model[2].weight.copy_(small)
        bias = model[0].bias.detach().clone()
        P.spectral_projection_(model, 1.0)
        self.assertClose(torch.linalg.svdvals(model[0].weight.detach()), before.clamp(max=1.0), atol=1e-5)
        self.assertTrue(torch.equal(model[2].weight.detach(), small))        # inside the ball: untouched
        self.assertTrue(torch.equal(model[0].bias.detach(), bias))
        with self.assertRaises(ValueError):
            P.spectral_projection_(model, 0.0)

    def test_spectral_projection_is_the_nearest_point(self):
        weight = torch.randn(5, 4, dtype=torch.float64) * 2.0
        projected = weight.clone()
        P.spectral_projection_(projected, 1.0)
        distance = (projected - weight).norm()
        for _ in range(20):
            other = torch.randn(5, 4, dtype=torch.float64)
            other = other / torch.linalg.matrix_norm(other, ord=2).clamp_min(1.0)   # a point of the ball
            self.assertLessEqual(distance.item(), (other - weight).norm().item() + 1e-12)

    def test_radius_schedule_and_projection_class(self):
        self.assertAlmostEqual(P.spectral_radius_schedule(0.8, 0, 2.0), 1.6)
        self.assertAlmostEqual(P.spectral_radius_schedule(0.8, 2.0, 2.0), 0.8 * (1 + math.exp(-1.0)))
        self.assertAlmostEqual(P.spectral_radius_schedule(0.8, 1e6, 2.0), 0.8)
        model = mlp()
        with torch.no_grad():
            for layer in (model[0], model[2]):
                layer.weight.mul_(10.0)
        projection = P.SpectralProjection(model, tau=0.5, kappa=2.0)
        projection.step()
        self.assertEqual(projection.steps, 1)
        radius = 0.5 * (1 + math.exp(-0.5))
        self.assertAlmostEqual(projection.radius(), radius)
        self.assertClose(top_singular(model[0].weight), radius, atol=1e-5)
        for _ in range(60):
            projection()
        self.assertClose(top_singular(model[2].weight), 0.5, atol=1e-5)
        self.assertEqual(P.SpectralProjection(model, tau=0.7).radius(), 0.7)

    def test_max_norm(self):
        weight = torch.tensor([[3.0, 4.0], [0.3, 0.4]])
        P.max_norm_(weight, 1.0)
        self.assertClose(weight, torch.tensor([[0.6, 0.8], [0.3, 0.4]]), atol=1e-6)
        model = nn.Sequential(nn.Conv2d(2, 4, 3), nn.Flatten(), nn.Linear(4 * 4 * 4, 3))
        with torch.no_grad():
            model[0].weight.mul_(20.0)
            model[0].bias.fill_(9.0)
        untouched = model[2].weight.detach().clone()
        constraint = P.MaxNorm(model, 3.0)
        constraint.step()
        self.assertClose(model[0].weight.detach().flatten(1).norm(dim=1), torch.full((4,), 3.0), atol=1e-4)
        self.assertTrue(torch.equal(model[2].weight.detach(), untouched))    # rows shorter than 3 are left alone
        self.assertClose(model[0].bias.detach(), torch.full((4,), 9.0))
        self.assertTrue(model[0].weight.requires_grad)
        with self.assertRaises(ValueError):
            P.max_norm_(model, -1.0)

    def test_parseval_retraction(self):
        weight = torch.randn(4, 6, dtype=torch.float64)
        expected = 1.1 * weight - 0.1 * weight @ weight.t() @ weight
        stepped = weight.clone()
        P.parseval_retraction_(stepped, 0.1)
        self.assertClose(stepped, expected, atol=1e-12)
        q, _ = torch.linalg.qr(torch.randn(6, 4, dtype=torch.float64))
        orthonormal = q.t().clone()                                          # four orthonormal rows
        fixed = orthonormal.clone()
        P.parseval_retraction_(fixed, 0.1)
        self.assertClose(fixed, orthonormal, atol=1e-12)
        near = orthonormal + 0.05 * torch.randn(4, 6, dtype=torch.float64)
        before = (near @ near.t() - torch.eye(4, dtype=torch.float64)).norm().item()
        for _ in range(100):
            P.parseval_retraction_(near, 0.1)
        after = (near @ near.t() - torch.eye(4, dtype=torch.float64)).norm().item()
        self.assertLess(after, 1e-6 * before)

    def test_parseval_on_a_subset_of_rows(self):
        model = nn.Linear(6, 8, bias=False)
        before = model.weight.detach().clone()
        constraint = P.Parseval(model, beta=0.1, row_fraction=0.5)
        constraint.step()
        changed = (model.weight.detach() != before).any(dim=1)
        self.assertEqual(int(changed.sum()), 4)
        index = changed.nonzero().flatten()
        subset = before[index]
        self.assertClose(model.weight.detach()[index], 1.1 * subset - 0.1 * subset @ subset.t() @ subset, atol=1e-6)
        for bad in (0.0, 1.5):
            with self.assertRaises(ValueError):
                P.parseval_retraction_(model, row_fraction=bad)

    def test_simplex_projection(self):
        self.assertClose(P.simplex_projection(torch.tensor([0.5, 0.5, 2.0])), torch.tensor([0.0, 0.0, 1.0]))
        self.assertClose(P.simplex_projection(torch.tensor([0.2, 0.9])), torch.tensor([0.15, 0.85]))
        inside = torch.tensor([0.1, 0.6, 0.3])
        self.assertClose(P.simplex_projection(inside), inside)
        for _ in range(10):
            values = torch.randn(7, dtype=torch.float64) * 2.0
            projected = P.simplex_projection(values)
            self.assertClose(projected.sum(), 1.0, atol=1e-12)
            self.assertGreaterEqual(projected.min().item(), 0.0)
            shift = (values - projected)[projected > 0]
            self.assertClose(shift, shift[0].expand_as(shift), atol=1e-12)   # one threshold on the support
            self.assertTrue(bool((values[projected == 0] <= shift[0] + 1e-12).all()))
        with self.assertRaises(ValueError):
            P.simplex_projection(torch.zeros(2, 2))


class TestOrthogonality(TestCase):
    def residual(self, weight):
        flat = weight.detach().reshape(weight.shape[0], -1)
        return flat @ flat.t() - torch.eye(flat.shape[0], dtype=flat.dtype), flat

    def test_modes_by_hand(self):
        weight = torch.randn(4, 6, dtype=torch.float64)
        residual, flat = self.residual(weight)
        other = flat.t() @ flat - torch.eye(6, dtype=torch.float64)
        self.assertClose(P.orthogonality(weight, "so"), residual.pow(2).sum(), atol=1e-10)
        self.assertClose(P.orthogonality(weight, "dso"), residual.pow(2).sum() + other.pow(2).sum(), atol=1e-10)
        self.assertClose(P.orthogonality(weight, "mc"), residual.abs().max(), atol=1e-12)
        self.assertClose(P.orthogonality(weight, "l1"), residual.abs().sum(), atol=1e-10)
        gram = flat @ flat.t()
        self.assertClose(P.orthogonality(weight, "off_diagonal"), (gram - torch.diag(torch.diag(gram))).pow(2).sum(),
                         atol=1e-10)
        exact = torch.linalg.matrix_norm(residual, ord=2)
        self.assertLessEqual(P.orthogonality(weight, "srip").item(), exact.item() + 1e-10)
        self.assertClose(P.orthogonality(weight, "srip", iterations=500), exact, rtol=1e-4, atol=0.0)

    def test_orthonormal_filters_cost_nothing(self):
        q, _ = torch.linalg.qr(torch.randn(6, 4, dtype=torch.float64))
        rows = q.t().clone()
        for mode in ("so", "mc", "srip", "off_diagonal", "l1"):
            self.assertClose(P.orthogonality(rows, mode), 0.0, atol=1e-10, msg=mode)
        self.assertClose(P.orthogonality(rows, "dso"), 2.0, atol=1e-10)      # W^T W is a projection of rank 4 in R^6
        self.assertClose(P.orthogonality(3.0 * rows, "off_diagonal"), 0.0, atol=1e-10)   # the norms are free
        self.assertGreater(P.orthogonality(3.0 * rows, "so").item(), 1.0)

    def test_models_convolutions_and_gradient(self):
        model = nn.Sequential(nn.Conv2d(2, 4, 3), nn.Flatten(), nn.Linear(4 * 4 * 4, 3))
        conv_residual, _ = self.residual(model[0].weight)
        linear_residual, _ = self.residual(model[2].weight)
        self.assertClose(P.OrthogonalityPenalty()(model).detach(),
                         conv_residual.pow(2).sum() + linear_residual.pow(2).sum(), atol=1e-4)
        self.assertClose(P.BigGANOrthogonality()(model).detach(), P.orthogonality(model, "off_diagonal").detach())
        self.assertClose(P.OrthogonalityPenalty("mc", include="0.*")(model).detach(), conv_residual.abs().max())
        linear = nn.Linear(6, 4, bias=False).double()
        P.orthogonality(linear, "so").backward()
        residual, flat = self.residual(linear.weight)
        self.assertClose(linear.weight.grad, 4.0 * residual @ flat, atol=1e-10)
        P.OrthogonalityPenalty("srip")(linear).backward()
        self.assertTrue(bool(torch.isfinite(linear.weight.grad).all()))
        self.assertIn("srip", repr(P.OrthogonalityPenalty("srip")))
        self.assertEqual(P.orthogonality(model, include="nothing").item(), 0.0)
        with self.assertRaises(ValueError):
            P.orthogonality(model, "sro")
        with self.assertRaises(ValueError):
            P.orthogonality(model, "srip", iterations=0)


class TestL2SP(TestCase):
    def moved(self):
        model = mlp()
        start = {name: p.detach().clone() for name, p in model.named_parameters()}
        return model, start

    def shift(self, model):
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.1 * torch.randn_like(p))

    def test_value_by_hand(self):
        model, start = self.moved()
        penalty = P.L2SP(model, alpha=0.4, beta=0.02, novel=["2.*"])
        self.assertEqual(penalty.anchored, ["0.weight"])
        self.assertEqual(penalty.new, ["2.weight"])
        self.assertClose(penalty().detach(), 0.01 * start["2.weight"].pow(2).sum(), atol=1e-6)
        self.shift(model)
        expected = (0.2 * (model[0].weight.detach() - start["0.weight"]).pow(2).sum()
                    + 0.01 * model[2].weight.detach().pow(2).sum())
        self.assertClose(penalty().detach(), expected, atol=1e-6)
        penalty().backward()
        self.assertClose(model[0].weight.grad, 0.4 * (model[0].weight.detach() - start["0.weight"]), atol=1e-6)
        self.assertClose(model[2].weight.grad, 0.02 * model[2].weight.detach(), atol=1e-6)
        self.assertIsNone(model[0].bias.grad)

    def test_the_start_is_a_buffer_and_the_model_is_not_owned(self):
        model, _ = self.moved()
        penalty = P.L2SP(model, alpha=0.1)
        self.assertEqual(list(penalty.parameters()), [])
        self.assertEqual(sorted(penalty.state_dict()), ["start0", "start1"])
        self.assertIn("anchored=2", repr(penalty))
        everything = P.L2SP(model, alpha=0.1, weights_only=False)
        self.assertEqual(len(everything.anchored), 4)
        self.assertEqual(P.L2SP(model, alpha=0.1, novel="*").anchored, [])

    def test_l1_and_group_norms(self):
        model, start = self.moved()
        l1 = P.L2SP(model, alpha=0.3, novel=["2.*"], norm="l1", beta=0.0)
        group = P.L2SP(model, alpha=0.3, novel=["2.*"], norm="group", beta=0.0)
        group().backward()
        self.assertTrue(bool(torch.isfinite(model[0].weight.grad).all()))    # finite at the starting point
        self.shift(model)
        difference = model[0].weight.detach() - start["0.weight"]
        self.assertClose(l1().detach(), 0.3 * difference.abs().sum(), atol=1e-6)
        self.assertClose(group().detach(), 0.3 * math.sqrt(6.0) * difference.norm(dim=1).sum(), atol=1e-6)

    def test_fisher_weights(self):
        model, start = self.moved()
        fisher = {"0.weight": torch.rand(8, 6), "2.weight": torch.rand(3, 8)}
        penalty = P.L2SP(model, alpha=0.5, fisher=fisher, beta=0.0)
        self.shift(model)
        expected = sum(0.25 * (fisher[name] * (dict(model.named_parameters())[name].detach() - start[name]).pow(2)).sum()
                       for name in fisher)
        self.assertClose(penalty().detach(), expected, atol=1e-6)
        with self.assertRaises(KeyError):
            P.L2SP(model, alpha=0.5, fisher={"0.weight": fisher["0.weight"]})
        with self.assertRaises(ValueError):
            P.L2SP(model, alpha=0.5, fisher=fisher, norm="l1")
        with self.assertRaises(ValueError):
            P.L2SP(model, alpha=0.5, norm="l3")

    def test_cards(self):
        names = tr.available("penalty")
        for name in ("jacobian", "input_gradient", "hessian_penalty", "rkhs_lower_bound", "spectral_norm_penalty",
                     "spectral_projection", "max_norm", "parseval", "orthogonality", "biggan_orthogonality", "l2_sp"):
            self.assertIn(name, names)
        self.assertEqual(len(names), 11)


if __name__ == "__main__":
    unittest.main()
