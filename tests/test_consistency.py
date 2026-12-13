"""Consistency and representation losses added in 0.2.0."""
from __future__ import annotations

import math
import unittest

import torch.nn.functional as F
from _helpers import TestCase, nn, torch, tr

losses = tr.losses


def entropy(p: torch.Tensor) -> torch.Tensor:
    return -(p * p.log()).sum(dim=-1)


class TestHelpers(TestCase):
    def test_softmax_mse(self):
        a, b = torch.randn(5, 4), torch.randn(5, 4)
        pa, pb = a.softmax(-1), b.softmax(-1)
        self.assertClose(losses.softmax_mse(a, b), (pa - pb).pow(2).mean())
        self.assertClose(losses.softmax_mse(a, b, average_classes=False), (pa - pb).pow(2).sum(dim=1).mean())
        a.requires_grad_(True)
        b.requires_grad_(True)
        losses.softmax_mse(a, b).backward()
        self.assertIsNone(b.grad)                                # the target is a constant by default
        losses.softmax_mse(a, b, detach_target=False).backward()
        self.assertIsNotNone(b.grad)

    def test_rampup(self):
        self.assertAlmostEqual(losses.gaussian_rampup(0, 80), math.exp(-5.0))
        self.assertAlmostEqual(losses.gaussian_rampup(40, 80), math.exp(-1.25))
        self.assertEqual(losses.gaussian_rampup(80, 80), 1.0)
        self.assertEqual(losses.gaussian_rampup(200, 80), 1.0)
        self.assertEqual(losses.gaussian_rampup(3, 0), 1.0)

    def test_kl_and_entropy(self):
        a, b = torch.randn(6, 3), torch.randn(6, 3)
        pa, pb = a.softmax(-1), b.softmax(-1)
        expected = (pa * (pa.log() - pb.log())).sum(dim=1)
        self.assertClose(losses.kl_divergence(a, b, "none"), expected, atol=1e-5)
        self.assertClose(losses.kl_divergence(a, b), expected.mean(), atol=1e-5)
        self.assertClose(losses.kl_divergence(a, b, "sum"), expected.sum(), atol=1e-5)
        self.assertClose(losses.kl_divergence(a, a), 0.0)
        self.assertClose(losses.entropy_loss(a), entropy(pa).mean(), atol=1e-5)
        with self.assertRaises(ValueError):
            losses.kl_divergence(a, b, "mean")


class TestVAT(TestCase):
    def linear(self):
        torch.manual_seed(3)
        return nn.Linear(5, 4, bias=False).double()

    def fisher(self, model, x):
        """The matrix H with KL(p(x) || p(x + r)) = 0.5 r^T H r + O(r^3) for a linear-softmax model."""
        p = model(x).softmax(-1)
        w = model.weight
        return w.t() @ (torch.diag(p) - torch.outer(p, p)) @ w

    def test_one_power_iteration_by_hand(self):
        model = self.linear()
        x = torch.randn(1, 5, dtype=torch.float64)
        torch.manual_seed(11)
        value = losses.vat_loss(model, x, eps=0.5)
        torch.manual_seed(11)
        direction = torch.randn_like(x)
        direction = direction / direction.norm()
        with torch.no_grad():
            adversarial = self.fisher(model, x[0]) @ direction[0]            # the gradient, up to a factor xi
            adversarial = adversarial / adversarial.norm()
            expected = losses.kl_divergence(model(x), model(x + 0.5 * adversarial))
        self.assertClose(value.detach(), expected, atol=1e-7)

    def test_many_iterations_find_the_dominant_direction(self):
        model = self.linear()
        x = torch.randn(1, 5, dtype=torch.float64)
        value = losses.vat_loss(model, x, eps=0.3, iterations=200).item()
        with torch.no_grad():
            top = torch.linalg.eigh(self.fisher(model, x[0])).eigenvectors[:, -1]
            candidates = [losses.kl_divergence(model(x), model(x + sign * 0.3 * top)).item() for sign in (1, -1)]
        self.assertTrue(min(abs(value - c) for c in candidates) < 1e-6, (value, candidates))
        random = losses.kl_divergence(model(x), model(x + 0.3 * F.normalize(torch.randn_like(x), dim=1))).item()
        self.assertGreater(value, random)

    def test_gradient_reaches_the_model_only_through_the_perturbed_pass(self):
        model = nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 3))
        x = torch.randn(10, 6)
        loss = losses.vat_loss(model, x, eps=1.0)
        self.assertGreaterEqual(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))
        self.assertFalse(x.requires_grad)
        self.assertClose(losses.vat_loss(model, x, eps=0.0), 0.0, atol=1e-7)
        clean = model(x)
        with_logits = losses.vat_loss(model, x, eps=1.0, logits=clean)
        (gradient,) = torch.autograd.grad(with_logits, clean, allow_unused=True)
        self.assertIsNone(gradient)                              # the clean prediction is detached

    def test_running_statistics_are_left_alone(self):
        model = nn.Sequential(nn.Linear(6, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 3))
        x = torch.randn(12, 6)
        losses.vat_loss(model, x, eps=1.0)
        self.assertEqual(int(model[1].num_batches_tracked), 0)
        self.assertTrue(model[1].track_running_stats)
        losses.vat_loss(model, x, eps=1.0, freeze_stats=False)
        self.assertEqual(int(model[1].num_batches_tracked), 3)   # clean, power iteration, adversarial

    def test_module_and_arguments(self):
        model = nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 3))
        x = torch.randn(10, 6)
        vat = losses.VATLoss(1.0, entropy=True)
        logits = model(x)
        torch.manual_seed(5)
        total = vat(model, x, logits=logits)
        torch.manual_seed(5)
        plain = losses.vat_loss(model, x, 1.0, logits=logits)
        self.assertClose(total.detach(), (plain + losses.entropy_loss(logits)).detach(), atol=1e-6)
        with self.assertRaises(ValueError):
            vat(model, x)
        with self.assertRaises(ValueError):
            losses.vat_loss(model, x, eps=-1.0)
        with self.assertRaises(ValueError):
            losses.vat_loss(model, x, eps=1.0, iterations=0)
        self.assertIn("eps=1", repr(vat))


class TestMeanTeacher(TestCase):
    def test_update_is_a_moving_average(self):
        student = nn.Linear(3, 2)
        teacher = losses.MeanTeacher(student, decay=0.9)
        start = student.weight.detach().clone()
        with torch.no_grad():
            student.weight.add_(1.0)
        self.assertEqual(teacher.update(), 0.9)
        self.assertClose(teacher.teacher.weight, 0.9 * start + 0.1 * (start + 1.0))
        self.assertEqual(teacher.update(decay=0.5), 0.5)
        self.assertClose(teacher.teacher.weight, 0.5 * (start + 0.1) + 0.5 * (start + 1.0))
        self.assertEqual(teacher.steps, 2)

    def test_the_teacher_is_not_trained_and_the_student_is_not_owned(self):
        student = nn.Linear(3, 2)
        teacher = losses.MeanTeacher(student)
        self.assertTrue(all(not p.requires_grad for p in teacher.parameters()))
        self.assertEqual(len(list(teacher.parameters())), 2)
        self.assertIs(teacher.student, student)
        self.assertTrue(all(p.requires_grad for p in student.parameters()))
        out = teacher(torch.randn(4, 3))
        self.assertFalse(out.requires_grad)

    def test_warmup_starts_from_the_student(self):
        student = nn.Linear(3, 2)
        teacher = losses.MeanTeacher(student, decay=0.999, warmup=True)
        with torch.no_grad():
            student.weight.fill_(2.0)
        self.assertEqual(teacher.update(), 0.0)                  # 1 - 1/1
        self.assertClose(teacher.teacher.weight, torch.full((2, 3), 2.0))
        self.assertEqual(teacher.update(), 0.5)                  # 1 - 1/2
        for _ in range(5000):
            alpha = teacher.update()
        self.assertEqual(alpha, 0.999)

    def test_buffers(self):
        for mode, expected in (("copy", 5.0), ("ema", 0.5 * 0.0 + 0.5 * 5.0), ("keep", 0.0)):
            with self.subTest(mode=mode):
                student = nn.BatchNorm1d(2)
                teacher = losses.MeanTeacher(student, decay=0.5, buffers=mode)
                with torch.no_grad():
                    student.running_mean.fill_(5.0)
                    student.num_batches_tracked.fill_(7)
                teacher.update()
                self.assertClose(teacher.teacher.running_mean, torch.full((2,), expected))
                self.assertEqual(int(teacher.teacher.num_batches_tracked), 0 if mode == "keep" else 7)
        with self.assertRaises(ValueError):
            losses.MeanTeacher(nn.Linear(2, 2), buffers="average")
        with self.assertRaises(ValueError):
            losses.MeanTeacher(nn.Linear(2, 2), decay=1.5)

    def test_consistency_cost(self):
        student = nn.Linear(3, 4)
        teacher = losses.MeanTeacher(student)
        a, b = torch.randn(5, 4, requires_grad=True), torch.randn(5, 4)
        expected = (a.softmax(-1) - b.softmax(-1)).pow(2).sum(dim=1).mean()
        self.assertClose(teacher.consistency(a, b).detach(), expected.detach())
        averaged = losses.MeanTeacher(student, average_classes=True)
        self.assertClose(averaged.consistency(a, b).detach(), expected.detach() / 4)


class TestPiAndTemporal(TestCase):
    def test_pi_model(self):
        pi = losses.PiModel()
        a, b = torch.randn(6, 5, requires_grad=True), torch.randn(6, 5, requires_grad=True)
        value = pi(a, b)
        self.assertClose(value.detach(), (a.softmax(-1) - b.softmax(-1)).pow(2).mean().detach())
        value.backward()
        self.assertIsNotNone(b.grad)                             # both passes are trained by default
        self.assertAlmostEqual(pi.weight(80, 0.1), 10.0)
        self.assertAlmostEqual(pi.weight(0, 1.0), 100.0 * math.exp(-5.0))
        detached = losses.PiModel(detach_target=True)
        c = torch.randn(6, 5, requires_grad=True)
        detached(a, c).backward()
        self.assertIsNone(c.grad)

    def test_temporal_ensemble_follows_algorithm_2(self):
        ensemble = losses.TemporalEnsemble(4, 3, alpha=0.6)
        index = torch.arange(4)
        z1, z2 = torch.randn(4, 3), torch.randn(4, 3)
        p1, p2 = z1.softmax(-1), z2.softmax(-1)
        self.assertClose(ensemble.targets(index), torch.zeros(4, 3))                 # first epoch
        self.assertClose(ensemble.loss(z1, index), p1.pow(2).mean())
        ensemble.record(index, z1)
        self.assertClose(ensemble.targets(index), torch.zeros(4, 3))                 # unchanged within the epoch
        ensemble.end_epoch()
        self.assertClose(ensemble.targets(index), p1)                                # 0.4 p1 / (1 - 0.6)
        ensemble.record(index, z2)
        ensemble.end_epoch()
        expected = (0.6 * 0.4 * p1 + 0.4 * p2) / (1 - 0.6 ** 2)
        self.assertClose(ensemble.targets(index), expected)
        self.assertClose(ensemble.loss(z2, index), (p2 - expected).pow(2).mean())
        self.assertClose(ensemble.targets(index).sum(dim=1), torch.ones(4), atol=1e-5)

    def test_examples_that_were_not_seen_keep_their_target(self):
        ensemble = losses.TemporalEnsemble(4, 3)
        z = torch.randn(2, 3)
        ensemble.record(torch.tensor([0, 2]), z)
        ensemble.end_epoch()
        targets = ensemble.targets(torch.arange(4))
        self.assertClose(targets[[0, 2]], z.softmax(-1))
        self.assertClose(targets[[1, 3]], torch.zeros(2, 3))
        self.assertEqual(ensemble.updates.tolist(), [1, 0, 1, 0])
        self.assertFalse(bool(ensemble.seen.any()))
        logits = torch.randn(4, 3, requires_grad=True)
        ensemble.loss(logits, torch.arange(4)).backward()
        self.assertIsNotNone(logits.grad)
        self.assertEqual(len(ensemble.state_dict()), 4)
        with self.assertRaises(ValueError):
            losses.TemporalEnsemble(4, 3, alpha=1.0)


class TestExpectationLinearAndFraternal(TestCase):
    def test_penalty_formula(self):
        a, b = torch.randn(5, 3, 2), torch.randn(5, 3, 2)
        self.assertClose(losses.expectation_linear_penalty(a, b), (a - b).pow(2).sum(dim=(1, 2)).mean())

    def test_the_module_compares_the_dropout_and_the_deterministic_pass(self):
        model = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Dropout(0.5), nn.Linear(32, 3))
        x = torch.randn(8, 6)
        torch.manual_seed(2)
        penalty, output = losses.ExpectationLinear()(model, x)
        self.assertTrue(model.training)                          # the mode is put back
        torch.manual_seed(2)
        stochastic = model(x)
        deterministic = model.eval()(x)
        model.train()
        self.assertClose(output.detach(), stochastic.detach())
        self.assertClose(penalty.detach(), (stochastic - deterministic).pow(2).sum(dim=1).mean().detach(), atol=1e-5)
        self.assertGreater(penalty.item(), 0.0)
        penalty.backward()
        self.assertIsNotNone(model[0].weight.grad)
        model.eval()
        penalty, _ = losses.ExpectationLinear()(model, x)
        self.assertClose(penalty.detach(), 0.0)
        self.assertFalse(model.training)

    def test_a_given_stochastic_output_is_used(self):
        model = nn.Linear(4, 2)
        x = torch.randn(3, 4)
        given = model(x) + 1.0
        penalty, output = losses.ExpectationLinear()(model, x, stochastic=given)
        self.assertIs(output, given)
        self.assertClose(penalty.detach(), 2.0, atol=1e-5)       # two outputs, each off by one

    def test_fraternal_loss(self):
        a, b = torch.randn(4, 7, 5), torch.randn(4, 7, 5)
        y = torch.randint(0, 5, (4, 7))
        ce = 0.5 * (F.cross_entropy(a.reshape(-1, 5), y.reshape(-1)) + F.cross_entropy(b.reshape(-1, 5), y.reshape(-1)))
        total, task, penalty = losses.fraternal_loss(a, b, y, 0.1, return_parts=True)
        self.assertClose(task, ce)
        self.assertClose(penalty, (a - b).pow(2).mean())
        self.assertClose(total, ce + 0.1 * (a - b).pow(2).mean())
        self.assertClose(losses.FraternalDropout(0.1)(a, b, y), total)
        self.assertClose(losses.fraternal_loss(a, a, y, 5.0), F.cross_entropy(a.reshape(-1, 5), y.reshape(-1)))


class TestR3F(TestCase):
    def test_noise(self):
        embeddings = torch.randn(200, 50, requires_grad=True)
        noisy = losses.r3f_noise(embeddings, 1e-2)
        self.assertFalse(noisy.requires_grad)
        gap = noisy - embeddings.detach()
        self.assertLessEqual(gap.abs().max().item(), 1e-2 * 1.0001)
        self.assertAlmostEqual(gap.std().item(), 1e-2 / math.sqrt(3.0), delta=2e-4)      # uniform on [-eps, eps]
        normal = losses.r3f_noise(embeddings, 1e-2, "normal", detach=False) - embeddings
        self.assertTrue(normal.requires_grad)
        self.assertAlmostEqual(normal.std().item(), 1e-2, delta=3e-4)
        with self.assertRaises(ValueError):
            losses.r3f_noise(embeddings, 1e-2, "laplace")

    def test_penalty_is_the_sum_of_both_divergences(self):
        a, b = torch.randn(6, 4), torch.randn(6, 4)
        self.assertClose(losses.r3f_penalty(a, b), 2.0 * losses.symmetric_kl(a, b), atol=1e-5)
        self.assertClose(losses.r3f_penalty(a, a), 0.0)

    def test_module(self):
        head = nn.Linear(6, 3)
        embeddings = torch.randn(16, 6, requires_grad=True)
        penalty = losses.R3F(eps=0.5)(head, embeddings)
        self.assertGreater(penalty.item(), 0.0)
        penalty.backward()
        self.assertIsNotNone(head.weight.grad)
        self.assertIsNotNone(embeddings.grad)                    # through the clean pass
        self.assertClose(losses.R3F(eps=0.0)(head, embeddings).detach(), 0.0, atol=1e-7)
        clean = head(embeddings).detach()
        self.assertGreater(losses.R3F(eps=0.5, noise="normal")(head, embeddings, clean).item(), 0.0)
        with self.assertRaises(ValueError):
            losses.R3F(noise="laplace")


class TestMultiSampleDropout(TestCase):
    def test_training_averages_the_samples(self):
        head = nn.Linear(8, 3)
        msd = losses.MultiSampleDropout(head, p=0.3, samples=4)
        features = torch.randn(16, 8)
        mean, samples = msd(features, return_samples=True)
        self.assertEqual(samples.shape, (4, 16, 3))
        self.assertClose(mean, samples.mean(dim=0))
        self.assertFalse(torch.allclose(samples[0], samples[1]))
        y = torch.randint(0, 3, (16,))
        expected = torch.stack([F.cross_entropy(s, y) for s in samples]).mean()
        self.assertClose(losses.multi_sample_loss(samples, y), expected)
        self.assertEqual(msd(features).shape, (16, 3))

    def test_evaluation_is_one_pass_without_dropout(self):
        head = nn.Linear(8, 3)
        msd = losses.MultiSampleDropout(head, p=0.9, samples=4).eval()
        features = torch.randn(5, 8)
        out, samples = msd(features, return_samples=True)
        self.assertClose(out, head(features))
        self.assertEqual(samples.shape, (1, 5, 3))
        with self.assertRaises(ValueError):
            losses.MultiSampleDropout(head, samples=0)
        self.assertEqual(losses.MultiSampleDropout(head).p, 0.5)


class TestCutoffObjective(TestCase):
    def test_js_consistency(self):
        a, b = torch.randn(5, 4), torch.randn(5, 4)
        pa, pb = a.softmax(-1), b.softmax(-1)
        average = 0.5 * (pa + pb)
        expected = 0.5 * ((pa * (pa / average).log()).sum(1).mean() + (pb * (pb / average).log()).sum(1).mean())
        self.assertClose(losses.js_consistency([a, b]), expected, atol=1e-6)
        self.assertClose(losses.js_consistency([a, a, a]), 0.0, atol=1e-6)
        self.assertLessEqual(losses.js_consistency([a, b]).item(), math.log(2.0))

    def test_objective(self):
        a, b, c = torch.randn(5, 4), torch.randn(5, 4), torch.randn(5, 4)
        y = torch.randint(0, 4, (5,))
        expected = (F.cross_entropy(a, y) + 0.3 * (F.cross_entropy(b, y) + F.cross_entropy(c, y))
                    + 3.0 * losses.js_consistency([a, b, c]))
        self.assertClose(losses.cutoff_loss(a, [b, c], y, alpha=0.3, beta=3.0), expected, atol=1e-6)


class TestRepresentation(TestCase):
    def test_decov_by_hand(self):
        h = torch.tensor([[1.0, 2.0, 0.0], [3.0, 2.0, 1.0], [5.0, 8.0, 2.0], [7.0, 0.0, 9.0]])
        centred = h - h.mean(dim=0)
        covariance = centred.t() @ centred / 4
        off = covariance - torch.diag(torch.diag(covariance))
        self.assertClose(losses.decov_loss(h), 0.5 * off.pow(2).sum())
        self.assertClose(losses.DeCov()(h), 0.5 * off.pow(2).sum())
        independent = torch.tensor([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
        self.assertClose(losses.decov_loss(independent), 0.0)
        with self.assertRaises(ValueError):
            losses.decov_loss(torch.randn(2, 3, 4))

    def test_vicreg_terms(self):
        z = torch.randn(64, 6) * 3.0                             # standard deviation above gamma
        self.assertClose(losses.variance_term(z), 0.0)
        small = torch.randn(64, 6) * 0.1
        expected = F.relu(1.0 - torch.sqrt(small.var(dim=0) + 1e-4)).mean()
        self.assertClose(losses.variance_term(small), expected)
        covariance = torch.cov(z.t())
        off = covariance - torch.diag(torch.diag(covariance))
        self.assertClose(losses.covariance_term(z), off.pow(2).sum() / 6, atol=1e-4, rtol=1e-5)

    def test_vicreg_conventions(self):
        z1, z2 = torch.randn(16, 10) * 0.5, torch.randn(16, 10) * 0.5
        total, invariance, variance, covariance = losses.vicreg_loss(z1, z2, return_parts=True)
        self.assertClose(invariance, (z1 - z2).pow(2).mean())
        self.assertClose(variance, losses.variance_term(z1) + losses.variance_term(z2))
        self.assertClose(covariance, losses.covariance_term(z1) + losses.covariance_term(z2))
        self.assertClose(total, 25 * invariance + 25 * variance + covariance, rtol=1e-6)
        _, inv_equation, var_equation, _ = losses.vicreg_loss(z1, z2, convention="equation", return_parts=True)
        self.assertClose(inv_equation, 10 * invariance, rtol=1e-6)
        self.assertClose(var_equation, variance)
        _, inv_code, var_code, cov_code = losses.vicreg_loss(z1, z2, convention="code", return_parts=True)
        self.assertClose(inv_code, invariance)
        self.assertClose(var_code, 0.5 * variance)
        self.assertClose(cov_code, covariance)

    def test_vicreg_module_and_arguments(self):
        z1, z2 = torch.randn(8, 5, requires_grad=True), torch.randn(8, 5)
        module = losses.VICReg(1.0, 2.0, 3.0)
        total, invariance, variance, covariance = module.parts(z1, z2)
        self.assertClose(module(z1, z2).detach(), (invariance + 2 * variance + 3 * covariance).detach(), rtol=1e-6)
        module(z1, z2).backward()
        self.assertIsNotNone(z1.grad)
        self.assertClose(losses.vicreg_loss(z2, z2, 1.0, 0.0, 0.0), 0.0)
        with self.assertRaises(ValueError):
            losses.vicreg_loss(z1, torch.randn(8, 4))
        with self.assertRaises(ValueError):
            losses.vicreg_loss(torch.randn(1, 5), torch.randn(1, 5))
        with self.assertRaises(ValueError):
            losses.VICReg(convention="paper")


class TestFloodingAndConfidence(TestCase):
    def test_flooding(self):
        self.assertClose(losses.flooding(torch.tensor(0.20), 0.05), 0.20)
        self.assertClose(losses.flooding(torch.tensor(0.02), 0.05), 0.08)
        above = torch.tensor(0.2, requires_grad=True)
        below = torch.tensor(0.02, requires_grad=True)
        flood = losses.Flooding(0.05)
        (flood(above) + flood(below)).backward()
        self.assertEqual(above.grad.item(), 1.0)
        self.assertEqual(below.grad.item(), -1.0)                # gradient ascent below the flood level
        self.assertClose(losses.Flooding()(torch.tensor(0.3)), 0.3)
        with self.assertRaises(ValueError):
            losses.flooding(torch.tensor(1.0), -0.1)
        with self.assertRaises(ValueError):
            losses.Flooding(-0.1)

    def test_confidence_penalty_module(self):
        logits = torch.randn(7, 4)
        h = entropy(logits.softmax(-1))
        self.assertClose(losses.ConfidencePenalty(0.3)(logits), -0.3 * h.mean(), atol=1e-6)
        thresholded = losses.ConfidencePenalty(0.3, threshold=1.0)(logits)
        self.assertClose(thresholded, 0.3 * F.relu(1.0 - h).mean(), atol=1e-6)
        self.assertIs(tr.get("confidence_penalty"), losses.ConfidencePenalty)

    def test_cards(self):
        names = tr.available("loss")
        for name in ("vat", "mean_teacher", "pi_model", "temporal_ensemble", "expectation_linear", "fraternal_dropout",
                     "r3f", "multi_sample_dropout", "decov", "vicreg", "flooding", "confidence_penalty", "rdrop"):
            self.assertIn(name, names)
        self.assertEqual(len(names), 13)


if __name__ == "__main__":
    unittest.main()
