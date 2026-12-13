"""The structural room and the alignment: the estimator against brute force, its identities, its statistics."""
from __future__ import annotations

import io
import math
import unittest
import warnings

import torch.nn.functional as F

from _helpers import TestCase, mlp, nn, torch, tr
from torchregularizer import analysis as A
from torchregularizer.analysis.room import _Blocks, _box_allocation

DOUBLE = torch.float64


def data(n=24, d_in=6, classes=3):
    return torch.randn(n, d_in, dtype=DOUBLE), torch.randint(0, classes, (n,))


def gated(model, keep=0.7, **options):
    """A network in double precision with a uniform gate whose keep rate is exact in double precision."""
    return tr.convert(model.double(), tr.FixedGate(torch.tensor(keep, dtype=DOUBLE), **options))


def per_sample_gradients(forward, weights, x, y):
    """Gradient of the loss of every single example with respect to each tensor of ``weights``, by brute force."""
    grads = [[] for _ in weights]
    losses = []
    for n in range(x.shape[0]):
        loss = F.cross_entropy(forward(x[n:n + 1], *weights), y[n:n + 1])
        for store, g in zip(grads, torch.autograd.grad(loss, weights)):
            store.append(g)
        losses.append(loss.detach())
    return [torch.stack(g) for g in grads], torch.stack(losses)


def used_weights(model, multiplier):
    """Leaf copies of the weights that the gated layers use at inference."""
    return [(layer.weight.detach() * multiplier).requires_grad_(True) for _, layer in tr.masked_layers(model)]


def flat(tensors):
    return torch.cat([t.reshape(-1) for t in tensors])


def synthetic(per_sample, *, weight=None, blocks=8, keep=0.5, damping=0.0, seed=0, shapes=None,
              match="mean_keep_rate"):
    """A Curvature built directly from a matrix of per-sample gradients (samples x connections)."""
    n, p = per_sample.shape
    weight = torch.ones(p, dtype=DOUBLE) if weight is None else weight
    ids = torch.randperm(n, generator=torch.Generator().manual_seed(seed)) % blocks
    grad_sum = torch.zeros(blocks, p, dtype=DOUBLE).index_add_(0, ids, per_sample)
    sq_sum = torch.zeros(blocks, p, dtype=DOUBLE).index_add_(0, ids, per_sample.pow(2))
    counts = torch.bincount(ids, minlength=blocks).double()
    shapes = [(p,)] if shapes is None else shapes
    names = [f"layer{i}" for i in range(len(shapes))]
    return A.Curvature(names, shapes, weight, grad_sum, sq_sum, counts, counts.clone(), [keep] * len(shapes),
                       match, damping)


class TokenNet(nn.Module):
    """A gated layer applied to every token, mean pooling, a gated head."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(5, 8)
        self.head = nn.Linear(8, 3)

    def forward(self, x):
        return self.head(torch.tanh(self.embed(x)).mean(dim=1))


class TwiceNet(nn.Module):
    """One gated layer used twice in the forward pass (shared weights)."""

    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(6, 6)
        self.head = nn.Linear(6, 3)

    def forward(self, x):
        return self.head(torch.tanh(self.layer(torch.tanh(self.layer(x)))))


# --------------------------------------------------------------------- gradients
class TestPerSampleGradients(TestCase):
    def check(self, model, forward, x, y, multiplier=0.7, reference=0.7, **options):
        curvature = A.collect_curvature(model, (x, y), blocks=1, damping=0.0, **options)
        weights = used_weights(model, multiplier)
        grads, losses = per_sample_gradients(forward, weights, x, y)
        n = x.shape[0]
        self.assertClose(curvature.grad_sum[0], flat([g.sum(0) for g in grads]), atol=1e-10)
        self.assertClose(curvature.sq_sum[0], flat([g.pow(2).sum(0) for g in grads]), atol=1e-10)
        raw = flat([layer.weight.detach() * multiplier / reference for _, layer in tr.masked_layers(model)])
        self.assertClose(curvature.weight, raw, atol=1e-12)
        psi, a = curvature.psi_a()
        self.assertClose(psi, -raw * flat([g.mean(0) for g in grads]), atol=1e-10)
        self.assertClose(a, 0.5 * raw.pow(2) * flat([g.pow(2).mean(0) for g in grads]), atol=1e-10)
        self.assertAlmostEqual(curvature.loss, float(losses.mean()), places=10)
        self.assertEqual(curvature.num_samples, n)
        self.assertAlmostEqual(curvature.keep, reference, places=7)
        return curvature

    def test_multilayer_perceptron(self):
        model = gated(mlp())
        x, y = data()

        def forward(x, w1, w2):
            return F.linear(torch.relu(F.linear(x, w1, model[0].bias)), w2, model[2].bias)

        curvature = self.check(model, forward, x, y)
        self.assertEqual(curvature.names, ["0", "2"])
        self.assertEqual(curvature.shapes, [(8, 6), (3, 8)])
        self.assertEqual(curvature.num_connections, 72)
        self.assertIn("connections=72", repr(curvature))

    def test_token_inputs(self):
        model = gated(TokenNet())
        x, y = torch.randn(10, 7, 5, dtype=DOUBLE), torch.randint(0, 3, (10,))

        def forward(x, w1, w2):
            hidden = torch.tanh(F.linear(x, w1, model.embed.bias)).mean(dim=1)
            return F.linear(hidden, w2, model.head.bias)

        self.check(model, forward, x, y)
        # the same numbers when the per-sample gradients are built in small chunks
        whole = A.collect_curvature(model, (x, y), blocks=1, damping=0.0)
        chunked = A.collect_curvature(model, (x, y), blocks=1, damping=0.0, max_elements=1)
        self.assertClose(chunked.sq_sum, whole.sq_sum, atol=1e-12)

    def test_a_layer_used_twice(self):
        model = gated(TwiceNet())
        x, y = data(12)

        def forward(x, w1, w2):
            hidden = torch.tanh(F.linear(torch.tanh(F.linear(x, w1, model.layer.bias)), w1, model.layer.bias))
            return F.linear(hidden, w2, model.head.bias)

        self.check(model, forward, x, y)

    def test_inverted_scaling(self):
        model = tr.convert(mlp(), tr.DropConnect(0.3, scaling="inverted")).double()
        x, y = data()

        def forward(x, w1, w2):
            return F.linear(torch.relu(F.linear(x, w1, model[0].bias)), w2, model[2].bias)

        # the layers use W at inference; the raw weight of the decomposition w~ = kappa * w is W / kappa_bar
        self.check(model, forward, x, y, multiplier=1.0, reference=0.7)

    def test_psi_is_minus_the_derivative_of_the_loss(self):
        model = gated(mlp())
        x, y = data()
        psi, _ = A.collect_curvature(model, (x, y), blocks=1, damping=0.0).psi_a()

        def loss(gates):
            with torch.no_grad(), tr.fixed_gate(model, gates):
                return float(F.cross_entropy(model(x), y))

        eps = 1e-6
        for name, index, position in (("0", (2, 3), 2 * 6 + 3), ("2", (1, 5), 48 + 1 * 8 + 5)):
            gates = {"0": torch.full((8, 6), 0.7, dtype=DOUBLE), "2": torch.full((3, 8), 0.7, dtype=DOUBLE)}
            gates[name][index] += eps
            up = loss(gates)
            gates[name][index] -= 2 * eps
            down = loss(gates)
            self.assertAlmostEqual((up - down) / (2 * eps), -float(psi[position]), places=7)

    def test_psi_under_inverted_scaling(self):
        model = tr.convert(mlp(), tr.DropConnect(0.3, scaling="inverted")).double()
        x, y = data()
        psi, _ = A.collect_curvature(model, (x, y), blocks=1, damping=0.0).psi_a()
        eps = 1e-6
        values = []
        for sign in (1, -1):
            multiplier = torch.ones(8, 6, dtype=DOUBLE)
            multiplier[2, 3] += sign * eps / 0.7                       # kappa = 0.7 +- eps
            with torch.no_grad(), tr.fixed_gate(model, {"0": multiplier, "2": 1.0}):
                values.append(float(F.cross_entropy(model(x), y)))
        self.assertAlmostEqual((values[0] - values[1]) / (2 * eps), -float(psi[2 * 6 + 3]), places=7)

    def test_layer_sensitivity(self):
        model = gated(mlp())
        x, y = data()
        sensitivity = A.collect_curvature(model, (x, y), blocks=1).layer_sensitivity()
        eps = 1e-6
        for name in ("0", "2"):
            values = []
            for sign in (1, -1):
                gates = {"0": 0.7, "2": 0.7}
                gates[name] += sign * eps
                with torch.no_grad(), tr.fixed_gate(model, gates):
                    values.append(float(F.cross_entropy(model(x), y)))
            self.assertAlmostEqual((values[0] - values[1]) / (2 * eps), sensitivity[name], places=7)

    def test_in_place_activations(self):
        plain = gated(mlp())
        inplace = gated(nn.Sequential(nn.Linear(6, 8), nn.ReLU(inplace=True), nn.Linear(8, 3)))
        inplace.load_state_dict(plain.state_dict())
        x, y = data()
        one = A.collect_curvature(plain, (x, y), blocks=1)
        two = A.collect_curvature(inplace, (x, y), blocks=1)
        self.assertClose(two.grad_sum, one.grad_sum, atol=1e-12)
        self.assertClose(two.sq_sum, one.sq_sum, atol=1e-12)

    def test_frozen_network(self):
        model = gated(mlp())
        x, y = data()
        want = A.collect_curvature(model, (x, y), blocks=1)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        with torch.no_grad():                                          # also inside a no-grad block
            got = A.collect_curvature(model, (x, y), blocks=1)
        self.assertClose(got.grad_sum, want.grad_sum, atol=1e-12)
        self.assertClose(got.sq_sum, want.sq_sum, atol=1e-12)

    def test_batches_do_not_change_the_sums(self):
        model = gated(mlp())
        x, y = data(24)
        whole = A.collect_curvature(model, (x, y), blocks=1)
        loader = [(x[i:i + 7], y[i:i + 7]) for i in range(0, 24, 7)]
        split = A.collect_curvature(model, loader, blocks=1)
        self.assertClose(split.grad_sum, whole.grad_sum, atol=1e-11)
        self.assertClose(split.sq_sum, whole.sq_sum, atol=1e-11)
        self.assertEqual(split.num_samples, 24)

    def test_the_model_is_left_as_it_was(self):
        model = gated(mlp()).train()
        before = [p.detach().clone() for p in model.parameters()]
        x, y = data()
        A.collect_curvature(model, (x, y))
        self.assertTrue(model.training)
        for _, layer in tr.masked_layers(model):
            self.assertIsNone(layer._probe)
            self.assertIsNone(layer._fixed)
        for parameter, old in zip(model.parameters(), before):
            self.assertIsNone(parameter.grad)
            self.assertClose(parameter, old)

    def test_convolutions_are_skipped_with_a_warning(self):
        model = nn.Sequential(nn.Conv2d(2, 3, 3), nn.Flatten(), nn.Linear(3 * 4, 3))
        tr.convert(model, tr.FixedGate(0.7), types=(nn.Linear, nn.Conv2d)).double()
        x, y = torch.randn(8, 2, 4, 4, dtype=DOUBLE), torch.randint(0, 3, (8,))
        with self.assertWarns(UserWarning):
            curvature = A.collect_curvature(model, (x, y), blocks=1)
        self.assertEqual(curvature.names, ["2"])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            A.collect_curvature(model, (x, y), layers="2", blocks=1)   # asked for explicitly: no warning
        only_conv = nn.Sequential(nn.Conv2d(2, 3, 3), nn.Flatten(), nn.Linear(12, 3))
        tr.convert(only_conv, tr.FixedGate(0.7), types=(nn.Conv2d,)).double()
        with self.assertWarns(UserWarning), self.assertRaises(ValueError):
            A.collect_curvature(only_conv, (x, y))


# ----------------------------------------------------------------------- options
class TestCollectOptions(TestCase):
    def test_blocks_are_balanced_and_exhaustive(self):
        model = gated(mlp())
        x, y = data(22)
        one = A.collect_curvature(model, (x, y), blocks=1)
        four = A.collect_curvature(model, (x, y), blocks=4)
        self.assertEqual(four.blocks, 4)
        self.assertEqual(sorted(four.counts.tolist()), [5.0, 5.0, 6.0, 6.0])
        self.assertClose(four.grad_sum.sum(0), one.grad_sum[0], atol=1e-11)
        self.assertClose(four.sq_sum.sum(0), one.sq_sum[0], atol=1e-11)
        self.assertAlmostEqual(four.loss, one.loss, places=12)
        other = A.collect_curvature(model, (x, y), blocks=4, seed=1)
        self.assertFalse(torch.equal(other.grad_sum, four.grad_sum))    # another assignment of the samples
        with self.assertRaises(ValueError):
            A.collect_curvature(model, (x, y), blocks=0)

    @staticmethod
    def code_loss(outputs, targets):
        """A loss that encodes the example: block sums of it tell which examples a block holds."""
        return outputs.sum(dim=1) * 0 + targets.to(outputs.dtype)

    def members(self, curvature):
        return [{n for n in range(16) if (int(round(float(v))) >> n) & 1} for v in curvature.loss_sum]

    def test_groups_stay_together(self):
        model = gated(mlp())
        x = torch.randn(16, 6, dtype=DOUBLE)
        codes = 2.0 ** torch.arange(16, dtype=DOUBLE)
        labels = [n // 2 for n in range(16)]                            # pairs of examples from one image
        loader = [(x[:6], codes[:6], labels[:6]), (x[6:], codes[6:], labels[6:])]
        by_sequence = A.collect_curvature(model, loader, self.code_loss, blocks=4, groups=labels)
        by_callable = A.collect_curvature(model, loader, self.code_loss, blocks=4, groups=lambda batch: batch[2])
        for curvature in (by_sequence, by_callable):
            members = self.members(curvature)
            self.assertEqual(sorted(n for block in members for n in block), list(range(16)))
            for block in members:
                self.assertEqual(len(block), 4)                         # balanced over the groups
                for n in block:
                    self.assertIn(n ^ 1, block)                         # the partner is in the same block
        ungrouped = self.members(A.collect_curvature(model, loader, self.code_loss, blocks=4))
        self.assertTrue(any((n ^ 1) not in block for block in ungrouped for n in block))
        with self.assertRaises(ValueError):
            A.collect_curvature(model, loader, self.code_loss, blocks=4, groups=labels[:10])

    def test_block_assignment_helper(self):
        assigner = _Blocks(4, 0, None)
        ids = torch.cat([assigner.assign(6, None), assigner.assign(6, None)])
        self.assertEqual(sorted(torch.bincount(ids, minlength=4).tolist()), [3, 3, 3, 3])
        tensor_labels = _Blocks(3, 0, torch.tensor([5, 5, 9, 9, 5]))
        ids = tensor_labels.assign(5, None).tolist()
        self.assertEqual(ids[0], ids[1])
        self.assertEqual(ids[0], ids[4])
        self.assertEqual(ids[2], ids[3])

    def test_max_samples(self):
        model = gated(mlp())
        x, y = data(24)
        loader = [(x[i:i + 8], y[i:i + 8]) for i in range(0, 24, 8)]
        limited = A.collect_curvature(model, loader, blocks=1, max_samples=10)
        first = A.collect_curvature(model, (x[:10], y[:10]), blocks=1)
        self.assertEqual(limited.num_samples, 10)
        self.assertClose(limited.grad_sum, first.grad_sum, atol=1e-11)
        self.assertClose(limited.sq_sum, first.sq_sum, atol=1e-11)
        self.assertAlmostEqual(limited.loss, first.loss, places=12)

    def test_keep_rate_of_the_uniform_gate(self):
        model = tr.convert(mlp(), lambda name, layer: tr.FixedGate(0.5 if name == "0" else 0.8)).double()
        x, y = data()
        pooled = A.collect_curvature(model, (x, y))
        self.assertEqual(pooled.reference, [pooled.reference[0]] * 2)
        self.assertAlmostEqual(pooled.keep, 0.6, places=7)
        by_layer_mean = A.collect_curvature(model, (x, y), pooling="layers")
        self.assertAlmostEqual(by_layer_mean.keep, 0.65, places=7)
        per_layer = A.collect_curvature(model, (x, y), match="per_layer")
        self.assertClose(per_layer.reference, [0.5, 0.8], atol=1e-7)
        self.assertAlmostEqual(per_layer.keep, 0.6, places=7)
        given = A.collect_curvature(model, (x, y), keep=0.9)
        self.assertEqual(given.reference, [0.9, 0.9])
        mapped = A.collect_curvature(model, (x, y), keep={"0": 0.4, "2": 0.7}, match="per_layer")
        self.assertEqual(mapped.reference, [0.4, 0.7])
        # the network is evaluated at that rate
        with torch.no_grad(), tr.fixed_gate(model, 0.9):
            self.assertAlmostEqual(given.loss, float(F.cross_entropy(model(x), y)), places=10)
        with self.assertRaises(KeyError):
            A.collect_curvature(model, (x, y), keep={"0": 0.4})
        with self.assertRaises(ValueError):
            A.collect_curvature(model, (x, y), keep=0.0)
        with self.assertRaises(ValueError):
            A.collect_curvature(model, (x, y), match="median")

    def test_selected_layers(self):
        model = gated(mlp())
        x, y = data()
        curvature = A.collect_curvature(model, (x, y), layers="2", blocks=1)
        self.assertEqual(curvature.names, ["2"])
        self.assertEqual(curvature.num_connections, 24)
        both = A.collect_curvature(model, (x, y), blocks=1)
        self.assertClose(curvature.grad_sum[0], both.grad_sum[0, 48:], atol=1e-12)

    def test_custom_forward_and_structured_inputs(self):
        class Wrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = mlp()

            def forward(self, inputs, scale=1.0):
                return self.net(inputs["features"]) * scale

        model = gated(Wrapper())
        x, y = data()
        plain = A.collect_curvature(model.net, (x, y), blocks=1)
        wrapped = A.collect_curvature(model, [({"features": x}, y)], blocks=1,
                                      forward=lambda m, inputs: m(inputs, scale=1.0))
        self.assertEqual(wrapped.names, ["net.0", "net.2"])
        self.assertClose(wrapped.grad_sum, plain.grad_sum, atol=1e-12)

    def test_other_losses(self):
        model = gated(mlp(d_out=1))
        x = torch.randn(12, 6, dtype=DOUBLE)
        target = torch.randn(12, 1, dtype=DOUBLE)
        curvature = A.collect_curvature(model, (x, target), lambda out, t: (out - t).pow(2), blocks=1)
        with torch.no_grad(), tr.fixed_gate(model, 0.7):
            self.assertAlmostEqual(curvature.loss, float((model(x) - target).pow(2).mean()), places=10)

    def test_storage_precision(self):
        model = tr.convert(mlp(), tr.FixedGate(0.7))
        x, y = torch.randn(12, 6), torch.randint(0, 3, (12,))
        self.assertEqual(A.collect_curvature(model, (x, y)).grad_sum.dtype, DOUBLE)       # double by default
        self.assertEqual(A.collect_curvature(model, (x, y), dtype=torch.float32).grad_sum.dtype, torch.float32)

    def test_errors(self):
        model = gated(mlp())
        x, y = data()
        with self.assertRaises(ValueError):
            A.collect_curvature(model, (x, y), lambda out, t: F.cross_entropy(out, t))    # one number
        with self.assertRaises(TypeError):
            A.collect_curvature(model, [x])                                               # no targets
        with self.assertRaises(ValueError):
            A.collect_curvature(model, [])
        with self.assertRaises(ValueError):
            A.collect_curvature(mlp().double(), (x, y))                                   # nothing is gated
        for _, layer in tr.masked_layers(model):                                          # cleaned up after errors
            self.assertIsNone(layer._probe)
            self.assertIsNone(layer._fixed)


# ---------------------------------------------------------------- box allocation
def reference_box(psi, a, lower, upper):
    """Plain bisection on the multiplier, in double precision."""
    low = float((psi - 2 * a * upper).min())
    high = float((psi - 2 * a * lower).max())
    for _ in range(300):
        nu = 0.5 * (low + high)
        total = float(torch.minimum(torch.maximum((psi - nu) / (2 * a), lower), upper).sum())
        if total > 0:
            low = nu
        else:
            high = nu
    return torch.minimum(torch.maximum((psi - nu) / (2 * a), lower), upper)


class TestBoxAllocation(TestCase):
    def problem(self, size, scale, keep=0.3, seed=0):
        generator = torch.Generator().manual_seed(seed)
        psi = scale * torch.randn(size, generator=generator, dtype=DOUBLE)
        a = torch.rand(size, generator=generator, dtype=DOUBLE) + 0.05
        lower = torch.full((size,), -keep, dtype=DOUBLE)
        return psi, a, lower, lower + 1.0

    def test_known_solution(self):
        psi = torch.tensor([10.0, -10.0], dtype=DOUBLE)
        a = torch.ones(2, dtype=DOUBLE)
        lower = torch.full((2,), -0.3, dtype=DOUBLE)
        self.assertClose(_box_allocation(psi, a, lower, lower + 1), [0.3, -0.3], atol=1e-12)

    def test_inactive_bounds_give_the_closed_form(self):
        psi, a, lower, upper = self.problem(200, 0.01)
        psi_bar = (psi / a).sum() / (1 / a).sum()
        self.assertClose(_box_allocation(psi, a, lower, upper), (psi - psi_bar) / (2 * a), atol=1e-13)

    def test_against_bisection(self):
        for seed, (size, scale, keep) in enumerate([(50, 0.5, 0.3), (500, 2.0, 0.7), (500, 20.0, 0.5),
                                                    (3, 5.0, 0.9), (2000, 1.0, 0.05), (40, 100.0, 1.0)]):
            with self.subTest(size=size, scale=scale, keep=keep):
                psi, a, lower, upper = self.problem(size, scale, keep, seed)
                got = _box_allocation(psi, a, lower, upper)
                self.assertClose(got, reference_box(psi, a, lower, upper), atol=1e-9)
                self.assertLess(abs(float(got.sum())), 1e-9)
                self.assertTrue(bool(((got >= lower) & (got <= upper)).all()))

    def test_optimality(self):
        psi, a, lower, upper = self.problem(60, 3.0)
        best = _box_allocation(psi, a, lower, upper)
        gain = lambda d: float((psi * d).sum() - (a * d.pow(2)).sum())      # noqa: E731
        generator = torch.Generator().manual_seed(1)
        for _ in range(200):
            step = torch.randn(60, generator=generator, dtype=DOUBLE)
            step -= step.mean()
            other = best + 0.05 * step
            if bool(((other >= lower) & (other <= upper)).all()):
                self.assertLessEqual(gain(other), gain(best) + 1e-12)
        # the multiplier is the same on all coordinates strictly inside the box
        inside = (best > lower + 1e-9) & (best < upper - 1e-9)
        marginal = psi - 2 * a * best
        self.assertGreater(int(inside.sum()), 3)
        self.assertLess(float(marginal[inside].max() - marginal[inside].min()), 1e-8)
        nu = float(marginal[inside].mean())
        self.assertTrue(bool((marginal[best >= upper - 1e-12] >= nu - 1e-8).all()))
        self.assertTrue(bool((marginal[best <= lower + 1e-12] <= nu + 1e-8).all()))

    def test_connections_without_curvature_take_up_budget_for_free(self):
        psi = torch.tensor([0.4, -0.2, 0.1, 0.0, 0.0, 0.0], dtype=DOUBLE)
        a = torch.tensor([1.0, 2.0, 0.5, 0.0, 0.0, 0.0], dtype=DOUBLE)
        lower = torch.full((6,), -0.5, dtype=DOUBLE)
        got = _box_allocation(psi, a, lower, lower + 1)
        # the three connections with curvature get their unconstrained optimum psi / (2 a)
        self.assertClose(got[:3], [0.2, -0.05, 0.1], atol=1e-9)
        self.assertLess(abs(float(got.sum())), 1e-9)
        self.assertTrue(bool(((got >= lower) & (got <= lower + 1)).all()))
        # too little free budget: the free connection saturates at its lower bound and the two others
        # solve the problem for what is left, (1 - nu) / 2 + (0.6 - nu) / 2 = 0.3, so nu = 0.5
        a = torch.tensor([1.0, 1.0, 0.0], dtype=DOUBLE)
        lower = torch.full((3,), -0.3, dtype=DOUBLE)
        got = _box_allocation(torch.tensor([1.0, 0.6, 0.0], dtype=DOUBLE), a, lower, lower + 1)
        self.assertClose(got, [0.25, 0.05, -0.3], atol=1e-9)
        # the same with a bound active among the others: nu = 2.8, the second connection at its lower bound
        got = _box_allocation(torch.tensor([4.0, 2.0, 0.0], dtype=DOUBLE), a, lower, lower + 1)
        self.assertClose(got, [0.6, -0.3, -0.3], atol=1e-9)
        nothing = _box_allocation(torch.zeros(4, dtype=DOUBLE), torch.zeros(4, dtype=DOUBLE),
                                  torch.full((4,), -0.5, dtype=DOUBLE), torch.full((4,), 0.5, dtype=DOUBLE))
        self.assertClose(nothing, torch.zeros(4), atol=0.0)

    def test_degenerate_inputs(self):
        lower = torch.full((5,), -0.5, dtype=DOUBLE)
        zero = _box_allocation(torch.full((5,), 0.3, dtype=DOUBLE), torch.ones(5, dtype=DOUBLE), lower, lower + 1)
        self.assertClose(zero, torch.zeros(5), atol=1e-15)                # equal values: nothing to allocate
        single = _box_allocation(torch.tensor([2.0], dtype=DOUBLE), torch.ones(1, dtype=DOUBLE),
                                 lower[:1], lower[:1] + 1)
        self.assertClose(single, [0.0], atol=1e-15)


# -------------------------------------------------------------------------- room
class TestRoom(TestCase):
    def curvature(self, n=64, **options):
        model = gated(mlp(), 0.6)
        return A.collect_curvature(model, data(n), **options), model

    def test_closed_form(self):
        generator = torch.Generator().manual_seed(0)
        g = torch.randn(50, 12, generator=generator, dtype=DOUBLE) + 0.3
        weight = torch.randn(12, generator=generator, dtype=DOUBLE)
        curvature = synthetic(g, weight=weight, blocks=1)
        psi = -weight * g.mean(0)
        a = 0.5 * weight.pow(2) * g.pow(2).mean(0)
        psi_bar = (psi / a).sum() / (1 / a).sum()
        estimate = curvature.room()
        self.assertAlmostEqual(estimate.plug_in, float(0.25 * ((psi - psi_bar).pow(2) / a).sum()), places=12)
        self.assertClose(curvature.optimal_allocation(clip=False), (psi - psi_bar) / (2 * a), atol=1e-12)
        self.assertTrue(math.isnan(estimate.cross_fit))                    # one block: no cross-fitting
        self.assertTrue(math.isnan(estimate.held_out))
        self.assertEqual(estimate.divisions, 0)
        self.assertEqual(estimate.value, estimate.plug_in)
        self.assertAlmostEqual(estimate.per_layer["layer0"], estimate.plug_in, places=12)
        self.assertEqual(estimate.loss, 1.0)
        self.assertAlmostEqual(estimate.percent, 100 * estimate.plug_in, places=9)

    def test_identities(self):
        curvature, _ = self.curvature()
        estimate = curvature.room()
        star = curvature.optimal_allocation(clip=False)
        self.assertLess(abs(float(star.sum())), 1e-9)
        self.assertAlmostEqual(curvature.quadratic_gain(star), estimate.plug_in, places=10)   # the optimum
        feasible = curvature.optimal_allocation()
        self.assertLess(abs(float(feasible.sum())), 1e-9)
        self.assertGreaterEqual(float(feasible.min()), -0.6 - 1e-12)
        self.assertLessEqual(float(feasible.max()), 0.4 + 1e-12)
        self.assertAlmostEqual(curvature.quadratic_gain(feasible), estimate.feasible, places=12)
        self.assertLessEqual(estimate.feasible, estimate.plug_in + 1e-12)
        self.assertGreater(estimate.feasible, 0.0)
        self.assertAlmostEqual(sum(estimate.per_layer.values()), estimate.cross_fit, places=10)
        self.assertEqual(estimate.divisions, 20)
        self.assertEqual((estimate.num_samples, estimate.num_connections, estimate.blocks), (64, 72, 8))
        self.assertAlmostEqual(estimate.keep, 0.6, places=7)
        self.assertEqual(estimate.value, estimate.cross_fit)
        self.assertAlmostEqual(estimate.normalized, estimate.cross_fit / estimate.loss, places=12)
        self.assertIs(estimate.curvature, curvature)
        # any other allocation gains less than the optimum
        generator = torch.Generator().manual_seed(0)
        for _ in range(20):
            other = star + 0.01 * torch.randn(72, generator=generator, dtype=DOUBLE)
            self.assertLess(curvature.quadratic_gain(other - other.mean()), estimate.plug_in)

    def test_report(self):
        curvature, _ = self.curvature()
        estimate = curvature.room()
        text = str(estimate)
        for part in ("structural room", "cross-fitted", "plug-in", "feasible in [0, 1]", "held out",
                     "samples 64", "gated connections 72"):
            self.assertIn(part, text)
        record = estimate.as_dict()
        self.assertNotIn("curvature", record)
        self.assertEqual(record["percent"], estimate.percent)
        self.assertEqual(set(record["per_layer"]), {"0", "2"})

    def test_a_room_larger_than_the_loss_is_flagged(self):
        generator = torch.Generator().manual_seed(0)
        means = 2.0 * torch.randn(30, generator=generator, dtype=DOUBLE)    # very uneven mean gradients
        g = torch.randn(200, 30, generator=generator, dtype=DOUBLE) + means
        curvature = synthetic(g, blocks=4)
        estimate = curvature.room()
        self.assertEqual(estimate.loss, 1.0)                              # the synthetic loss is one per example
        self.assertGreater(estimate.value, 1.0)
        self.assertTrue(estimate.extrapolated)
        self.assertIn("extrapolated", str(estimate))
        self.assertTrue(estimate.as_dict()["extrapolated"])
        small = synthetic(0.01 * torch.randn(200, 30, generator=generator, dtype=DOUBLE) + 1.0, blocks=4).room()
        self.assertFalse(small.extrapolated)
        self.assertNotIn("extrapolated", str(small))

    def test_clipping_is_exact_when_the_bounds_are_inactive(self):
        generator = torch.Generator().manual_seed(0)
        g = 0.01 * torch.randn(200, 30, generator=generator, dtype=DOUBLE) + 1.0
        curvature = synthetic(g, blocks=4)
        self.assertClose(curvature.optimal_allocation(), curvature.optimal_allocation(clip=False), atol=1e-12)
        estimate = curvature.room()
        self.assertAlmostEqual(estimate.feasible, estimate.plug_in, places=12)

    def test_damping(self):
        undamped, model = self.curvature(damping=0.0)
        x_y = data(64)
        strong = A.collect_curvature(model, x_y, damping=10.0)
        weak = A.collect_curvature(model, x_y, damping=0.0)
        self.assertLess(strong.room().plug_in, weak.room().plug_in)          # more curvature, less room
        _, a = weak.psi_a()
        damped = strong.damp(a)
        self.assertClose(damped[:48], a[:48] + 10.0 * a[:48].mean(), atol=1e-15)      # layer by layer
        self.assertClose(damped[48:], a[48:] + 10.0 * a[48:].mean(), atol=1e-15)
        self.assertClose(undamped.damp(a), a)

    def test_divisions(self):
        curvature = synthetic(torch.randn(40, 5, dtype=DOUBLE), blocks=4)
        splits = curvature.divisions()
        self.assertEqual(len(splits), 3)                                    # all of them: C(4, 2) / 2
        for one, two in splits:
            self.assertEqual(sorted(one + two), [0, 1, 2, 3])
            self.assertEqual(len(one), 2)
        self.assertEqual(len({tuple(one) for one, _ in splits}), 3)
        eight = synthetic(torch.randn(40, 5, dtype=DOUBLE), blocks=8)
        self.assertEqual(len(eight.divisions(100)), 35)
        chosen = eight.divisions(20, seed=3)
        self.assertEqual(len(chosen), 20)
        self.assertEqual(len({tuple(one) for one, _ in chosen}), 20)
        self.assertEqual(chosen, eight.divisions(20, seed=3))
        self.assertNotEqual(chosen, eight.divisions(20, seed=4))
        odd = synthetic(torch.randn(40, 5, dtype=DOUBLE), blocks=5)
        self.assertTrue(all(len(one) == 2 and len(two) == 2 for one, two in odd.divisions()))
        self.assertEqual(synthetic(torch.randn(40, 5, dtype=DOUBLE), blocks=1).divisions(), [])
        self.assertEqual(eight.divisions(0), [])

    def test_cross_fitting_removes_the_bias_of_sampling_noise(self):
        # pure noise: no connection is worth more than another, so the room is zero
        generator = torch.Generator().manual_seed(0)
        noise = torch.randn(400, 2000, generator=generator, dtype=DOUBLE)
        estimate = synthetic(noise).room()
        self.assertTrue(2.0 < estimate.plug_in < 3.0)                       # about connections / (2 samples)
        self.assertLess(abs(estimate.cross_fit), 0.45)
        self.assertLess(estimate.held_out, 0.0)                             # fitting noise costs on fresh data
        self.assertLessEqual(estimate.feasible, estimate.plug_in + 1e-12)

    def test_cross_fitting_recovers_a_known_room(self):
        generator = torch.Generator().manual_seed(0)
        mu = 0.05 * torch.randn(200, generator=generator, dtype=DOUBLE)
        a = 0.5 * (mu.pow(2) + 1.0)
        psi = -mu
        psi_bar = (psi / a).sum() / (1 / a).sum()
        truth = float(0.25 * ((psi - psi_bar).pow(2) / a).sum())
        cross, plug, held = [], [], []
        for seed in range(10):
            sample = mu + torch.randn(1000, 200, generator=generator, dtype=DOUBLE)
            estimate = synthetic(sample, seed=seed).room()
            cross.append(estimate.cross_fit)
            plug.append(estimate.plug_in)
            held.append(estimate.held_out)
        self.assertAlmostEqual(sum(cross) / 10, truth, delta=0.04)
        self.assertGreater(sum(plug) / 10, truth + 0.06)                    # inflated by about P / (2 N) = 0.1
        self.assertLess(sum(held) / 10, truth)                              # the conservative side
        self.assertLess(sum(held) / 10, sum(plug) / 10)

    def test_per_layer_match(self):
        generator = torch.Generator().manual_seed(0)
        g = torch.randn(80, 20, generator=generator, dtype=DOUBLE) + 0.5
        pooled = synthetic(g, shapes=[(3, 4), (8,)], blocks=4)
        within = synthetic(g, shapes=[(3, 4), (8,)], blocks=4, match="per_layer")
        star = within.optimal_allocation(clip=False)
        self.assertLess(abs(float(star[:12].sum())), 1e-10)
        self.assertLess(abs(float(star[12:].sum())), 1e-10)
        self.assertGreater(abs(float(pooled.optimal_allocation(clip=False)[:12].sum())), 1e-6)
        self.assertLessEqual(within.room().plug_in, pooled.room().plug_in + 1e-12)      # a stricter constraint
        feasible = within.optimal_allocation()
        self.assertLess(abs(float(feasible[:12].sum())), 1e-9)
        self.assertEqual(list(within.split(star)), ["layer0", "layer1"])
        self.assertEqual(tuple(within.split(star)["layer0"].shape), (3, 4))
        self.assertClose(within.flatten(within.split(star)), star)
        with self.assertRaises(KeyError):
            within.flatten({"layer0": star[:12]})
        with self.assertRaises(ValueError):
            synthetic(g, match="median")
        with self.assertRaises(ValueError):
            synthetic(g, shapes=[(3, 4)])

    def test_saving_and_loading(self):
        curvature, _ = self.curvature()
        buffer = io.BytesIO()
        torch.save(curvature.state_dict(), buffer)
        buffer.seek(0)
        restored = A.Curvature.from_state_dict(torch.load(buffer))
        self.assertEqual(restored.names, curvature.names)
        self.assertEqual(restored.shapes, curvature.shapes)
        one, two = curvature.room(), restored.room()
        self.assertEqual((one.cross_fit, one.plug_in, one.feasible, one.held_out),
                         (two.cross_fit, two.plug_in, two.feasible, two.held_out))

    def test_oracle_gate(self):
        curvature, model = self.curvature()
        gate = curvature.oracle_gate()
        self.assertEqual(set(gate), {"0", "2"})
        self.assertEqual(tuple(gate["0"].shape), (8, 6))
        self.assertEqual(gate["0"].dtype, torch.get_default_dtype())
        every = torch.cat([g.reshape(-1) for g in gate.values()]).double()
        self.assertTrue(bool(((every >= 0) & (every <= 1)).all()))
        self.assertAlmostEqual(float(every.mean()), 0.6, places=6)          # the same mean keep rate
        self.assertGreater(float(every.std()), 0.01)
        unclipped = curvature.oracle_gate(clip=False, dtype=DOUBLE)
        self.assertClose(curvature.flatten(unclipped), 0.6 + curvature.optimal_allocation(clip=False), atol=1e-12)
        # the gate can be put on a network for the oracle check
        oracle = tr.convert(mlp(), lambda name, layer: tr.FixedGate(gate[name]))
        self.assertAlmostEqual(A.mean_keep(oracle), 0.6, places=6)
        self.assertFalse(A.keep_statistics(oracle).uniform)
        oracle.train()
        self.assertEqual(tuple(oracle(torch.randn(4, 6)).shape), (4, 3))

    def test_estimate_room(self):
        model = gated(mlp(), 0.6)
        x, y = data(64)
        estimate = A.estimate_room(model, (x, y))
        again = A.estimate_room(model, (x, y))
        self.assertEqual((estimate.cross_fit, estimate.plug_in), (again.cross_fit, again.plug_in))
        other = A.estimate_room(model, (x, y), seed=1)
        self.assertAlmostEqual(other.plug_in, estimate.plug_in, places=10)   # the blocks do not matter here
        self.assertNotEqual(other.cross_fit, estimate.cross_fit)
        fast = A.estimate_room(model, (x, y), held_out=False, divisions=5, blocks=4, damping=1e-2)
        self.assertTrue(math.isnan(fast.held_out))
        self.assertEqual((fast.blocks, fast.divisions), (4, 3))
        self.assertIsInstance(estimate.curvature, A.Curvature)
        self.assertEqual(float(A.per_example_cross_entropy(model(x), y).shape[0]), 64.0)

    def test_room_of_a_gate_with_learned_scale(self):
        # the uniform gate is read off an adaptive gate when no keep rate is given
        model = tr.convert(mlp(), tr.TargetedDropout(0.5, 0.5)).double()
        x, y = data(32)
        estimate = A.estimate_room(model, (x, y))
        self.assertAlmostEqual(estimate.keep, A.mean_keep(model), places=7)
        with torch.no_grad(), tr.fixed_gate(model, estimate.keep):
            self.assertAlmostEqual(estimate.loss, float(F.cross_entropy(model(x), y)), places=9)


# --------------------------------------------------------------------- alignment
class TestAlignment(TestCase):
    def curvature(self, match="mean_keep_rate"):
        generator = torch.Generator().manual_seed(0)
        g = torch.randn(400, 20, generator=generator, dtype=DOUBLE) + 0.4 * torch.randn(20, generator=generator,
                                                                                        dtype=DOUBLE)
        weight = torch.randn(20, generator=generator, dtype=DOUBLE)
        return synthetic(g, weight=weight, shapes=[(3, 4), (8,)], match=match, damping=1e-3)

    def test_the_optimal_allocation_is_perfectly_aligned(self):
        curvature = self.curvature()
        star = curvature.optimal_allocation(clip=False)
        plug_in = curvature.room().plug_in
        result = curvature.alignment(star)
        self.assertTrue(result.defined)
        self.assertAlmostEqual(result.rho, 1.0, places=12)
        self.assertAlmostEqual(result.ratio, 1.0, places=12)
        self.assertAlmostEqual(result.predicted_gain, plug_in, places=10)
        self.assertAlmostEqual(result.bound, plug_in, places=10)
        self.assertAlmostEqual(result.room.plug_in, plug_in, places=12)
        self.assertAlmostEqual(result.keep, 0.5)

    def test_size_and_sign(self):
        curvature = self.curvature()
        star = curvature.optimal_allocation(clip=False)
        plug_in = curvature.room().plug_in
        for scale in (0.25, 0.5, 2.0, 3.0):
            result = curvature.alignment(scale * star)
            self.assertAlmostEqual(result.rho, 1.0, places=12)
            self.assertAlmostEqual(result.ratio, scale, places=12)
            self.assertAlmostEqual(result.predicted_gain, (2 * scale - scale ** 2) * plug_in, places=10)
            self.assertAlmostEqual(result.bound, plug_in, places=10)
        opposite = curvature.alignment(-star)
        self.assertAlmostEqual(opposite.rho, -1.0, places=12)
        self.assertAlmostEqual(opposite.predicted_gain, -3 * plug_in, places=10)
        self.assertEqual(opposite.bound, 0.0)

    def test_theory_holds_for_any_allocation(self):
        curvature = self.curvature()
        plug_in = curvature.room().plug_in
        generator = torch.Generator().manual_seed(1)
        seen_positive = seen_negative = False
        for _ in range(50):
            delta = 0.05 * torch.randn(20, generator=generator, dtype=DOUBLE)
            delta -= delta.mean()
            result = curvature.alignment(delta)
            self.assertTrue(-1.0 <= result.rho <= 1.0)
            self.assertAlmostEqual(result.predicted_gain,
                                   A.predicted_gain(result.rho, result.ratio, plug_in), places=10)
            self.assertAlmostEqual(result.predicted_gain, curvature.quadratic_gain(delta), places=12)
            self.assertLessEqual(result.predicted_gain, result.bound + 1e-12)
            self.assertAlmostEqual(result.bound, A.gain_bound(result.rho, plug_in), places=10)
            self.assertLessEqual(result.bound, plug_in + 1e-12)
            seen_positive = seen_positive or result.rho > 0
            seen_negative = seen_negative or result.rho < 0
        self.assertTrue(seen_positive and seen_negative)

    def test_mapping_and_flat_input(self):
        curvature = self.curvature()
        generator = torch.Generator().manual_seed(2)
        delta = torch.randn(20, generator=generator, dtype=DOUBLE)
        delta -= delta.mean()
        flat_result = curvature.alignment(delta)
        mapped = A.allocation_alignment(curvature, curvature.split(delta))
        self.assertEqual((flat_result.rho, flat_result.ratio), (mapped.rho, mapped.ratio))
        self.assertIn("alignment rho", str(flat_result))
        self.assertIn("room", flat_result.as_dict())
        with self.assertRaises(ValueError):
            curvature.alignment(delta[:10])

    def test_uniform_gate_has_no_alignment(self):
        result = self.curvature().alignment(torch.zeros(20, dtype=DOUBLE))
        self.assertFalse(result.defined)
        self.assertTrue(math.isnan(result.rho))
        self.assertEqual(result.predicted_gain, 0.0)
        self.assertIn("undefined", str(result))

    def test_allocation_must_sum_to_zero(self):
        curvature = self.curvature()
        with self.assertWarns(UserWarning):
            curvature.alignment(torch.ones(20, dtype=DOUBLE) * 0.1 + curvature.optimal_allocation(clip=False))
        within = self.curvature("per_layer")
        star = within.optimal_allocation(clip=False)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertAlmostEqual(within.alignment(star).rho, 1.0, places=12)
        shifted = star.clone()
        shifted[:12] += 0.1
        shifted[12:] -= 0.15                                             # zero in total, not within the layers
        with self.assertWarns(UserWarning):
            within.alignment(shifted)

    def test_cross_fitted_alignment(self):
        curvature = self.curvature()
        result = curvature.alignment(curvature.optimal_allocation(clip=False))
        # the norm of the optimal allocation is taken from the cross-fitted room, which is smaller than plug-in
        self.assertGreater(result.room.cross_fit, 0.0)
        self.assertAlmostEqual(result.rho_cross_fit, math.sqrt(result.room.plug_in / result.room.cross_fit),
                               places=10)
        noise = synthetic(torch.randn(40, 20, generator=torch.Generator().manual_seed(5), dtype=DOUBLE))
        splits = [noise.room(seed=s).cross_fit for s in range(3)]
        if any(v <= 0 for v in splits):
            seed = [v <= 0 for v in splits].index(True)
            delta = noise.optimal_allocation(clip=False)
            self.assertTrue(math.isnan(A.allocation_alignment(noise, delta, seed=seed).rho_cross_fit))

    def test_a_network_with_the_optimal_gate(self):
        model = gated(mlp(), 0.6)
        x, y = data(64)
        curvature = A.collect_curvature(model, (x, y))
        star = curvature.optimal_allocation(clip=False)
        scale = 0.5 * 0.4 / float(star.abs().max())                       # small enough to stay inside [0, 1]
        gate = curvature.split(0.6 + scale * star)
        tr.convert(model, lambda name, layer: tr.FixedGate(gate[name]))   # the same weights, the new gate
        self.assertAlmostEqual(A.mean_keep(model), 0.6, places=12)
        result = A.estimate_alignment(model, (x, y))
        self.assertAlmostEqual(result.rho, 1.0, places=9)
        self.assertAlmostEqual(result.ratio, scale, places=9)
        self.assertAlmostEqual(result.keep, 0.6, places=12)
        self.assertAlmostEqual(result.predicted_gain, (2 * scale - scale ** 2) * result.room.plug_in, places=9)
        # the gate in reverse is anti-aligned
        reverse = curvature.split(0.6 - scale * star)
        tr.convert(model, lambda name, layer: tr.FixedGate(reverse[name]))
        self.assertAlmostEqual(A.estimate_alignment(model, (x, y)).rho, -1.0, places=9)

    def test_learned_gates(self):
        x, y = data(48)
        for gate in (tr.FreeGate(0.6), tr.TargetedDropout(0.5, 0.5)):
            with self.subTest(gate=type(gate).__name__):
                model = tr.convert(mlp(), gate).double()
                if isinstance(gate, tr.FreeGate):
                    with torch.no_grad():
                        for parameter in tr.gate_parameters(model):
                            parameter.normal_()
                result = A.estimate_alignment(model, (x, y))
                self.assertTrue(result.defined)
                self.assertTrue(-1.0 <= result.rho <= 1.0)
                self.assertAlmostEqual(result.keep, A.mean_keep(model), places=7)
                self.assertLessEqual(result.predicted_gain, result.bound + 1e-12)
                self.assertTrue(model.training)

    def test_per_layer_match(self):
        model = tr.convert(mlp(), tr.FreeGate(0.6)).double()
        with torch.no_grad():
            for parameter in tr.gate_parameters(model):
                parameter.normal_()
        x, y = data(48)
        with warnings.catch_warnings():
            warnings.simplefilter("error")                                # the allocation sums to zero per layer
            result = A.estimate_alignment(model, (x, y), match="per_layer")
        self.assertEqual(result.room.curvature.match, "per_layer")
        keeps = A.keep_probabilities(model)
        self.assertClose(result.room.curvature.reference, [float(keeps["0"].mean()), float(keeps["2"].mean())],
                         atol=1e-9)

    def test_uniform_and_continuous_gates(self):
        x, y = data(32)
        uniform = tr.convert(mlp(), tr.DropConnect(0.3)).double()
        with self.assertWarns(UserWarning):
            self.assertFalse(A.estimate_alignment(uniform, (x, y)).defined)
        soft = tr.convert(mlp(), tr.VariationalDropout()).double()
        with torch.no_grad():
            for _, layer in tr.masked_layers(soft):
                layer.mask.log_sigma2.normal_(-3.0, 1.0)
        with self.assertWarns(UserWarning) as caught:
            result = A.estimate_alignment(soft, (x, y))
        self.assertIn("non-Bernoulli", str(caught.warning))
        self.assertTrue(result.defined)

    def test_input_dependent_gate(self):
        model = nn.Sequential(nn.Linear(6, 8), tr.MaskedLinear(8, 3, mask=tr.Standout(nn.ReLU()))).double()
        x, y = data(40)
        loader = [(x[:20], y[:20]), (x[20:], y[20:])]
        result = A.estimate_alignment(model, loader)
        self.assertTrue(result.defined)
        self.assertEqual(result.room.curvature.names, ["1"])
        self.assertAlmostEqual(result.keep, A.mean_keep(model, data=loader), places=9)

    def test_options(self):
        model = tr.convert(mlp(), tr.FreeGate(0.6)).double()
        with torch.no_grad():
            for parameter in tr.gate_parameters(model):
                parameter.normal_()
        x, y = data(32)
        for bad in ({"keep": 0.5}, {"pooling": "layers"}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                A.estimate_alignment(model, (x, y), **bad)
        with self.assertRaises(ValueError):
            A.estimate_alignment(mlp().double(), (x, y))
        only_head = A.estimate_alignment(model, (x, y), layers="2", blocks=4, damping=1e-2)
        self.assertEqual(only_head.room.curvature.names, ["2"])
        self.assertEqual(only_head.room.blocks, 4)


if __name__ == "__main__":
    unittest.main()
