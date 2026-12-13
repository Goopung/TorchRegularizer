"""Weight penalties, weight-decay groups, and regularizers that are terms of the loss."""
from __future__ import annotations

import math
import unittest

import torch.nn.functional as F

from _helpers import TestCase, mlp, nn, torch, tr
from torchregularizer import losses as L
from torchregularizer import penalties as P


class TestNormPenalties(TestCase):
    def test_weights_only_by_default(self):
        model = mlp()
        w1, w2 = model[0].weight.detach(), model[2].weight.detach()
        b1, b2 = model[0].bias.detach(), model[2].bias.detach()
        self.assertClose(P.l1(model).detach(), w1.abs().sum() + w2.abs().sum(), atol=1e-5)
        self.assertClose(P.l2(model).detach(), w1.pow(2).sum() + w2.pow(2).sum(), atol=1e-5)
        everything = w1.abs().sum() + w2.abs().sum() + b1.abs().sum() + b2.abs().sum()
        self.assertClose(P.l1(model, weights_only=False).detach(), everything, atol=1e-5)

    def test_gate_parameters_are_never_penalised(self):
        model = mlp()
        before = P.l2(model).detach().clone()
        tr.convert(model, tr.FreeGate())
        self.assertClose(P.l2(model).detach(), before, atol=1e-6)
        self.assertClose(P.l2(model, weights_only=False).detach(),
                         sum(p.detach().pow(2).sum() for p in tr.weight_parameters(model)), atol=1e-5)

    def test_selection(self):
        model = mlp()
        w1 = model[0].weight.detach()
        self.assertClose(P.l2(model, include="0.*").detach(), w1.pow(2).sum(), atol=1e-6)
        self.assertClose(P.l2(model, exclude=["2.*"]).detach(), w1.pow(2).sum(), atol=1e-6)
        self.assertClose(P.l2(model, include=lambda name, p: p.shape[0] == 8).detach(), w1.pow(2).sum(), atol=1e-6)
        nothing = P.l2(model, include="nothing")
        self.assertEqual(float(nothing), 0.0)
        self.assertFalse(nothing.requires_grad)

    def test_frozen_parameters_are_skipped(self):
        model = mlp()
        model[0].weight.requires_grad_(False)
        self.assertClose(P.l2(model).detach(), model[2].weight.detach().pow(2).sum(), atol=1e-6)

    def test_tensor_sources(self):
        a, b = torch.randn(3, 4), torch.randn(5)
        self.assertClose(P.l1(a), a.abs().sum(), atol=1e-6)
        self.assertClose(P.l2([a, b]), a.pow(2).sum() + b.pow(2).sum(), atol=1e-5)
        self.assertEqual(float(P.l2([])), 0.0)

    def test_l2_is_the_weight_decay_of_sgd(self):
        model = nn.Linear(4, 3, bias=False)
        (0.5 * 0.1 * P.l2(model)).backward()
        self.assertClose(model.weight.grad, 0.1 * model.weight.detach(), atol=1e-7)

    def test_elastic_net(self):
        w = torch.randn(4, 5)
        self.assertClose(P.elastic_net(w, 0.3), 0.3 * w.abs().sum() + 0.35 * w.pow(2).sum(), atol=1e-5)
        self.assertClose(P.elastic_net(w, 1.0), w.abs().sum(), atol=1e-5)
        with self.assertRaises(ValueError):
            P.elastic_net(w, 1.5)


class TestGroupLasso(TestCase):
    def test_output_groups(self):
        w = torch.randn(4, 5)
        self.assertClose(P.group_lasso(w), math.sqrt(5) * w.norm(dim=1).sum(), atol=1e-5)
        self.assertClose(P.group_lasso(w, scale_by_size=False), w.norm(dim=1).sum(), atol=1e-5)

    def test_input_groups(self):
        w = torch.randn(4, 5)
        self.assertClose(P.group_lasso(w, "input"), math.sqrt(4) * w.norm(dim=0).sum(), atol=1e-5)

    def test_convolution_kernels(self):
        w = torch.randn(6, 3, 3, 3)
        self.assertClose(P.group_lasso(w), math.sqrt(27) * w.flatten(1).norm(dim=1).sum(), atol=1e-4)
        per_channel = w.transpose(0, 1).flatten(1).norm(dim=1)
        self.assertClose(P.group_lasso(w, "input"), math.sqrt(54) * per_channel.sum(), atol=1e-4)

    def test_model_and_eps(self):
        model = mlp()
        want = (math.sqrt(6) * model[0].weight.detach().norm(dim=1).sum()
                + math.sqrt(8) * model[2].weight.detach().norm(dim=1).sum())
        self.assertClose(P.group_lasso(model).detach(), want, atol=1e-5)
        zero = torch.zeros(2, 3, requires_grad=True)
        P.group_lasso(zero, eps=1e-8).backward()
        self.assertTrue(bool(torch.isfinite(zero.grad).all()))
        with self.assertRaises(ValueError):
            P.group_lasso(zero, "layer")
        self.assertEqual(float(P.group_lasso(torch.randn(5))), 0.0)        # a vector has no groups


class TestOrthogonal(TestCase):
    def test_zero_for_orthogonal_matrices(self):
        q, _ = torch.linalg.qr(torch.randn(6, 6, dtype=torch.float64))
        self.assertClose(P.orthogonal(q), 0.0, atol=1e-20)
        self.assertClose(P.orthogonal(q[:4]), 0.0, atol=1e-20)             # wide: orthonormal rows
        self.assertClose(P.orthogonal(q[:, :4]), 0.0, atol=1e-20)          # tall: orthonormal columns

    def test_value(self):
        w = torch.randn(3, 5, dtype=torch.float64)
        self.assertClose(P.orthogonal(w), (w @ w.t() - torch.eye(3, dtype=torch.float64)).pow(2).sum(), atol=1e-12)
        self.assertClose(P.orthogonal(2 * torch.eye(4)), 4 * 9.0, atol=1e-5)
        conv = torch.randn(4, 2, 3, 3, dtype=torch.float64)
        flat = conv.flatten(1)
        self.assertClose(P.orthogonal(conv), (flat @ flat.t() - torch.eye(4, dtype=torch.float64)).pow(2).sum(),
                         atol=1e-12)

    def test_model(self):
        model = mlp()
        self.assertGreater(float(P.orthogonal(model).detach()), 0.0)
        self.assertClose(P.orthogonal(model, include="2.*").detach(), P.orthogonal(model[2].weight).detach(),
                         atol=1e-6)


class TestDecayGroups(TestCase):
    def model(self):
        model = nn.Sequential(nn.Linear(6, 8), nn.LayerNorm(8), nn.ReLU(), nn.Linear(8, 3))
        return tr.convert(model, tr.FreeGate())

    def test_three_groups(self):
        model = self.model()
        groups = P.decay_groups(model, 0.05, gate_lr=1e-3)
        self.assertEqual(len(groups), 3)
        decay, plain, gates = groups
        self.assertEqual(decay["weight_decay"], 0.05)
        self.assertEqual({id(p) for p in decay["params"]}, {id(model[0].weight), id(model[3].weight)})
        self.assertEqual(plain["weight_decay"], 0.0)
        self.assertEqual(len(plain["params"]), 4)                   # two biases, the weight and bias of the norm
        self.assertEqual(gates["weight_decay"], 0.0)
        self.assertEqual(gates["lr"], 1e-3)
        self.assertEqual({id(p) for p in gates["params"]}, {id(p) for p in tr.gate_parameters(model)})
        every = [id(p) for g in groups for p in g["params"]]
        self.assertEqual(len(every), len(set(every)))
        self.assertEqual(set(every), {id(p) for p in model.parameters()})

    def test_with_adamw(self):
        model = self.model()
        optimizer = torch.optim.AdamW(P.decay_groups(model, 0.05, gate_lr=1e-3), lr=1e-2)
        self.assertEqual([g["lr"] for g in optimizer.param_groups], [1e-2, 1e-2, 1e-3])
        self.assertEqual([g["weight_decay"] for g in optimizer.param_groups], [0.05, 0.0, 0.0])
        model(torch.randn(4, 6)).sum().backward()
        optimizer.step()

    def test_no_decay_patterns_and_frozen_parameters(self):
        model = self.model()
        groups = P.decay_groups(model, 0.05, no_decay=["3.weight"])
        self.assertEqual([id(p) for p in groups[0]["params"]], [id(model[0].weight)])
        self.assertNotIn("lr", groups[2])
        model[0].weight.requires_grad_(False)
        groups = P.decay_groups(model, 0.05)
        self.assertEqual([id(p) for p in groups[0]["params"]], [id(model[3].weight)])

    def test_plain_model(self):
        groups = P.decay_groups(mlp(), 0.05)
        self.assertEqual(len(groups), 2)


class TestWeightPenaltyModule(TestCase):
    def test_module(self):
        model = mlp()
        self.assertClose(P.WeightPenalty("l1", 1e-3)(model).detach(), 1e-3 * P.l1(model).detach(), atol=1e-9)
        self.assertClose(P.WeightPenalty("group_lasso", 0.5, groups="input")(model).detach(),
                         0.5 * P.group_lasso(model, "input").detach(), atol=1e-6)
        self.assertClose(P.WeightPenalty("elastic_net", 2.0, l1_ratio=0.2)(model).detach(),
                         2.0 * P.elastic_net(model, 0.2).detach(), atol=1e-5)
        self.assertIn("'l1'", repr(P.WeightPenalty("l1", 1e-3)))
        with self.assertRaises(ValueError):
            P.WeightPenalty("l3", 1.0)


class TestSymmetricKL(TestCase):
    def test_value(self):
        a, b = torch.randn(5, 4, dtype=torch.float64), torch.randn(5, 4, dtype=torch.float64)
        p, q = a.softmax(-1), b.softmax(-1)
        want = 0.5 * ((p * (p / q).log()).sum(-1) + (q * (q / p).log()).sum(-1))
        self.assertClose(L.symmetric_kl(a, b, reduction="none"), want, atol=1e-12)
        self.assertClose(L.symmetric_kl(a, b), want.mean(), atol=1e-12)
        self.assertClose(L.symmetric_kl(a, b, reduction="sum"), want.sum(), atol=1e-12)
        self.assertClose(L.symmetric_kl(a, b), L.symmetric_kl(b, a), atol=1e-12)
        self.assertClose(L.symmetric_kl(a, a), 0.0, atol=1e-15)
        self.assertTrue(bool((want >= 0).all()))

    def test_mask(self):
        a, b = torch.randn(2, 6, 4, dtype=torch.float64), torch.randn(2, 6, 4, dtype=torch.float64)
        mask = torch.zeros(2, 6, dtype=torch.bool)
        mask[0, :4] = True
        mask[1, :2] = True
        each = L.symmetric_kl(a, b, reduction="none")
        self.assertEqual(tuple(each.shape), (2, 6))
        self.assertClose(L.symmetric_kl(a, b, mask=mask), each[mask].mean(), atol=1e-12)
        self.assertClose(L.symmetric_kl(a, b, mask=torch.zeros(2, 6)), 0.0)
        with self.assertRaises(ValueError):
            L.symmetric_kl(a, b, reduction="mean")


class TestRDrop(TestCase):
    def test_conventions(self):
        a, b = torch.randn(6, 5), torch.randn(6, 5)
        y = torch.randint(0, 5, (6,))
        ce1, ce2 = F.cross_entropy(a, y), F.cross_entropy(b, y)
        kl = L.symmetric_kl(a, b)
        self.assertClose(L.rdrop_loss(a, b, y, alpha=0.7), ce1 + ce2 + 0.7 * kl, atol=1e-6)
        self.assertClose(L.rdrop_loss(a, b, y, alpha=0.7, convention="mean"), 0.5 * (ce1 + ce2) + 0.7 * kl,
                         atol=1e-6)
        total, task, divergence = L.rdrop_loss(a, b, y, alpha=0.7, return_parts=True)
        self.assertClose(task, ce1 + ce2, atol=1e-6)
        self.assertClose(divergence, kl, atol=1e-6)
        self.assertClose(total, task + 0.7 * divergence, atol=1e-6)
        with self.assertRaises(ValueError):
            L.rdrop_loss(a, b, y, convention="sum")

    def test_equal_passes(self):
        a = torch.randn(6, 5)
        y = torch.randint(0, 5, (6,))
        self.assertClose(L.rdrop_loss(a, a, y, alpha=5.0), 2 * F.cross_entropy(a, y), atol=1e-6)

    def test_sequences_and_mask(self):
        a, b = torch.randn(2, 7, 5), torch.randn(2, 7, 5)
        y = torch.randint(0, 5, (2, 7))
        mask = torch.ones(2, 7, dtype=torch.bool)
        mask[1, 4:] = False
        got = L.rdrop_loss(a, b, y, alpha=1.0, mask=mask)
        ce1 = F.cross_entropy(a[mask], y[mask])
        ce2 = F.cross_entropy(b[mask], y[mask])
        kl = L.symmetric_kl(a, b, reduction="none")[mask].mean()
        self.assertClose(got, ce1 + ce2 + kl, atol=1e-5)
        full = L.rdrop_loss(a, b, y, alpha=1.0)
        self.assertClose(full, F.cross_entropy(a.reshape(-1, 5), y.reshape(-1))
                         + F.cross_entropy(b.reshape(-1, 5), y.reshape(-1)) + L.symmetric_kl(a, b), atol=1e-5)

    def test_label_smoothing(self):
        a, b = torch.randn(6, 5), torch.randn(6, 5)
        y = torch.randint(0, 5, (6,))
        want = (F.cross_entropy(a, y, label_smoothing=0.1) + F.cross_entropy(b, y, label_smoothing=0.1)
                + L.symmetric_kl(a, b))
        self.assertClose(L.rdrop_loss(a, b, y, label_smoothing=0.1), want, atol=1e-6)

    def test_module_and_top_level_names(self):
        a, b = torch.randn(6, 5), torch.randn(6, 5)
        y = torch.randint(0, 5, (6,))
        module = tr.RDropLoss(alpha=0.3, convention="mean")
        self.assertClose(module(a, b, y), L.rdrop_loss(a, b, y, 0.3, convention="mean"), atol=1e-7)
        self.assertIs(tr.rdrop_loss, L.rdrop_loss)
        self.assertIn("alpha=0.3", repr(module))
        self.assertEqual(tr.info("rdrop").family, "loss")

    def test_two_passes(self):
        model = nn.Sequential(nn.Linear(6, 32), nn.Dropout(0.5), nn.Linear(32, 3)).train()
        x = torch.randn(8, 6)
        one, two = L.two_passes(model, x)
        self.assertEqual((tuple(one.shape), tuple(two.shape)), ((8, 3), (8, 3)))
        self.assertFalse(torch.allclose(one, two))
        one, two = L.two_passes(model, x, duplicate=False)
        self.assertFalse(torch.allclose(one, two))
        model.eval()
        one, two = L.two_passes(model, x)
        self.assertClose(one, two, atol=1e-6)

    def test_training_step(self):
        model = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), tr.Dropout(0.3), nn.Linear(32, 3)).train()
        x, y = torch.randn(8, 6), torch.randint(0, 3, (8,))
        loss = tr.rdrop_loss(*L.two_passes(model, x), y, alpha=0.5)
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))


class TestConfidencePenalty(TestCase):
    def test_negative_entropy(self):
        logits = torch.randn(6, 5, dtype=torch.float64)
        p = logits.softmax(-1)
        entropy = -(p * p.log()).sum(-1)
        self.assertClose(L.confidence_penalty(logits, 0.3), -0.3 * entropy.mean(), atol=1e-12)
        self.assertClose(L.confidence_penalty(logits, 0.3, reduction="sum"), -0.3 * entropy.sum(), atol=1e-12)
        self.assertClose(L.confidence_penalty(logits, 0.3, reduction="none"), -0.3 * entropy, atol=1e-12)
        self.assertClose(L.confidence_penalty(torch.zeros(2, 4), 1.0), -math.log(4.0), atol=1e-6)
        self.assertIs(tr.confidence_penalty, L.confidence_penalty)

    def test_threshold(self):
        logits = torch.tensor([[10.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
        p = logits.softmax(-1)
        entropy = -(p * p.log()).sum(-1)
        got = L.confidence_penalty(logits, 2.0, threshold=0.5, reduction="none")
        self.assertClose(got, torch.stack([2.0 * (0.5 - entropy[0]), torch.zeros((), dtype=torch.float64)]),
                         atol=1e-12)
        with self.assertRaises(ValueError):
            L.confidence_penalty(logits, reduction="batchmean")

    def test_label_smoothing(self):
        logits, y = torch.randn(6, 5), torch.randint(0, 5, (6,))
        self.assertClose(L.label_smoothing_loss(logits, y, 0.2), F.cross_entropy(logits, y, label_smoothing=0.2))


if __name__ == "__main__":
    unittest.main()
