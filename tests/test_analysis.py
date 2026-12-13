"""Analysis tools: keep statistics, the scale-matched control, the gain decomposition, landscape, diagnostics."""
from __future__ import annotations

import math
import unittest
import warnings

import torch.nn.functional as F

from _helpers import TestCase, batch, mlp, nn, torch, tr
from torchregularizer import analysis as A


def two_rate_model():
    """Layer "0" (48 connections) kept at 0.5, layer "2" (24 connections) at 0.8."""
    return tr.convert(mlp(), lambda name, layer: tr.FixedGate(0.5 if name == "0" else 0.8))


class TestKeep(TestCase):
    def test_keep_probabilities(self):
        model = two_rate_model()
        keeps = A.keep_probabilities(model)
        self.assertEqual(list(keeps), ["0", "2"])
        self.assertEqual(tuple(keeps["0"].shape), (8, 6))
        self.assertClose(keeps["0"], 0.5)
        self.assertClose(keeps["2"], 0.8)
        self.assertEqual(list(A.keep_probabilities(model, "2")), ["2"])
        self.assertEqual(list(A.keep_probabilities(model, lambda name, layer: layer.in_features == 6)), ["0"])
        with self.assertRaises(ValueError):
            A.keep_probabilities(mlp())
        with self.assertRaises(ValueError):
            A.keep_probabilities(model, "nothing")

    def test_two_ways_of_pooling(self):
        model = two_rate_model()
        self.assertAlmostEqual(A.mean_keep(model), (48 * 0.5 + 24 * 0.8) / 72, places=6)
        self.assertAlmostEqual(A.mean_keep(model, pooling="layers"), 0.65, places=6)
        self.assertAlmostEqual(A.mean_keep(model, "0"), 0.5, places=6)
        with self.assertRaises(ValueError):
            A.mean_keep(model, pooling="median")

    def test_statistics(self):
        model = two_rate_model()
        stats = A.keep_statistics(model)
        self.assertEqual([row.name for row in stats.layers], ["0", "2"])
        self.assertEqual([row.connections for row in stats.layers], [48, 24])
        self.assertEqual(stats.connections, 72)
        self.assertAlmostEqual(stats.mean, 0.6, places=6)
        self.assertAlmostEqual(stats.mean_of_layers, 0.65, places=6)
        self.assertAlmostEqual(stats.std, math.sqrt((48 * 0.01 + 24 * 0.04) / 72), places=6)
        self.assertFalse(stats.uniform)
        row = stats.layers[0]
        self.assertEqual((row.distribution, row.scaling, row.method), ("bernoulli", "expectation", "Fixed gate"))
        self.assertAlmostEqual(row.std, 0.0, places=7)
        self.assertEqual(row.below_half, 0.0)
        self.assertIn("mean", row.as_dict())
        text = str(stats)
        self.assertIn("pooled", text)
        self.assertIn("mean of layer means: 0.650", text)
        self.assertTrue(A.keep_statistics(tr.convert(mlp(), tr.DropConnect(0.3))).uniform)

    def test_adaptive_gate(self):
        model = tr.convert(mlp(), tr.TargetedDropout(0.5, 0.75))
        stats = A.keep_statistics(model)
        self.assertFalse(stats.uniform)
        self.assertGreater(stats.layers[0].below_half, 0.3)
        self.assertEqual(stats.layers[0].method, "Targeted Dropout")
        self.assertAlmostEqual(stats.mean, A.mean_keep(model), places=6)

    def test_conventions_and_laws(self):
        model = tr.convert(mlp(), lambda name, layer: tr.DropConnect(0.3, scaling="inverted") if name == "0"
                           else tr.VariationalDropout())
        self.assertEqual(A.gate_scalings(model), {"0": "inverted", "2": "inverted"})
        self.assertEqual(A.gate_distributions(model), {"0": "bernoulli", "2": "gaussian"})

    def test_unit_level_gates_are_reported_per_connection(self):
        model = tr.convert(mlp(), tr.Dropout(0.25))
        keeps = A.keep_probabilities(model)
        self.assertEqual(tuple(keeps["2"].shape), (3, 8))
        self.assertAlmostEqual(A.mean_keep(model), 0.75, places=6)


class TestScaleMatchedControl(TestCase):
    def test_reads_the_scale_of_a_gate(self):
        model = tr.convert(mlp(), tr.TargetedDropout(0.5, 0.75))
        control = A.ScaleMatchedControl.from_model(model)
        self.assertAlmostEqual(control.keep, A.mean_keep(model), places=7)
        self.assertEqual(control.scaling, "expectation")
        self.assertEqual(control.method, "Targeted Dropout")
        self.assertEqual(control.match, "mean_keep_rate")
        self.assertEqual(set(control.per_layer), {"0", "2"})
        self.assertIn("Targeted Dropout", repr(control))

    def test_builds_uniform_dropconnect_at_that_scale(self):
        model = tr.convert(mlp(), tr.TargetedDropout(0.5, 0.75))
        control = A.ScaleMatchedControl.from_model(model)
        fresh = mlp()
        weights = [fresh[0].weight, fresh[2].weight]
        before = [w.detach().clone() for w in weights]
        built = control.build(fresh)
        self.assertIs(built, fresh)
        for name, layer in tr.masked_layers(built):
            self.assertIsInstance(layer.mask, tr.FixedGate)
            self.assertEqual(layer.mask.scaling, "expectation")
            self.assertClose(layer.mask.keep, control.keep, atol=1e-7)
        self.assertIs(built[0].weight, weights[0])
        self.assertClose(built[0].weight, before[0])                 # the weights are not touched
        self.assertAlmostEqual(A.mean_keep(built), control.keep, places=6)
        self.assertTrue(A.keep_statistics(built).uniform)
        self.assertEqual(len(tr.gate_parameters(built)), 0)

    def test_only_the_gated_layers_are_gated(self):
        model = tr.convert(mlp(), tr.FreeGate(), include="0")
        control = A.ScaleMatchedControl.from_model(model)
        built = control.build(mlp())
        self.assertEqual([name for name, _ in tr.masked_layers(built)], ["0"])
        everything = control.build(mlp(), include="*")
        self.assertEqual([name for name, _ in tr.masked_layers(everything)], ["0", "2"])
        with self.assertRaises(ValueError):
            control.build(nn.Sequential(nn.Flatten(), nn.Linear(6, 3)))      # no layer named "0" of that kind

    def test_per_layer_match(self):
        model = two_rate_model()
        control = A.ScaleMatchedControl.from_model(model, match="per_layer")
        self.assertAlmostEqual(control.rate("0"), 0.5, places=6)
        self.assertAlmostEqual(control.rate("2"), 0.8, places=6)
        self.assertAlmostEqual(control.keep, 0.6, places=6)
        built = control.build(mlp())
        self.assertClose(built[0].mask.keep, 0.5, atol=1e-6)
        self.assertClose(built[2].mask.keep, 0.8, atol=1e-6)
        with self.assertRaises(KeyError):
            control.rate("7")
        pooled = A.ScaleMatchedControl.from_model(model)
        self.assertAlmostEqual(pooled.rate("0"), 0.6, places=6)
        self.assertAlmostEqual(A.ScaleMatchedControl.from_model(model, pooling="layers").keep, 0.65, places=6)

    def test_several_seeds(self):
        models = [tr.convert(mlp(), tr.FixedGate(k)) for k in (0.5, 0.6, 0.7)]
        control = A.ScaleMatchedControl.from_models(models)
        self.assertAlmostEqual(control.keep, 0.6, places=6)
        self.assertAlmostEqual(control.per_layer["2"], 0.6, places=6)
        with self.assertRaises(ValueError):
            A.ScaleMatchedControl.from_models([])
        with self.assertRaises(ValueError):
            A.ScaleMatchedControl.from_models([models[0], tr.convert(mlp(), tr.FixedGate(0.5), include="0")])

    def test_scaling_convention_of_the_gate(self):
        inverted = tr.convert(mlp(), tr.DropConnect(0.3, scaling="inverted"))
        control = A.ScaleMatchedControl.from_model(inverted)
        self.assertEqual(control.scaling, "inverted")
        self.assertEqual(control.build(mlp())[0].mask.scaling, "inverted")
        mixed = tr.convert(mlp(), lambda name, layer: tr.DropConnect(0.3, scaling="inverted") if name == "0"
                           else tr.DropConnect(0.3))
        with self.assertRaises(ValueError):
            A.ScaleMatchedControl.from_model(mixed)
        self.assertEqual(A.ScaleMatchedControl.from_model(mixed, scaling="expectation").scaling, "expectation")

    def test_continuous_noise_gets_a_warning(self):
        model = tr.convert(mlp(), tr.SoftDropConnect(0.5))
        with self.assertWarns(UserWarning):
            control = A.ScaleMatchedControl.from_model(model)
        self.assertAlmostEqual(control.keep, 0.84375, places=5)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            A.ScaleMatchedControl.from_model(tr.convert(mlp(), tr.DropConnect(0.3)))      # Bernoulli: no warning

    def test_convolutions(self):
        def make():
            return nn.Sequential(nn.Conv2d(3, 4, 3), nn.Flatten(), nn.Linear(4 * 4, 2))

        model = tr.convert(make(), tr.FreeGate(), types=(nn.Linear, nn.Conv2d))
        control = A.ScaleMatchedControl.from_model(model)
        self.assertTrue(control.conv)
        built = control.build(make())
        self.assertIsInstance(built[0], tr.MaskedConv2d)
        self.assertIsInstance(built[2], tr.MaskedLinear)

    def test_constructor(self):
        control = A.ScaleMatchedControl(0.62, scaling="inverted")
        self.assertEqual(control.rate(), 0.62)
        self.assertEqual(control.gate().scaling, "inverted")
        self.assertEqual(float(control.gate().keep), float(torch.tensor(0.62)))
        built = control.build(mlp())                                 # no record of layers: every linear layer
        self.assertEqual(len(list(tr.masked_layers(built))), 2)
        for bad in ({"keep": 1.2}, {"keep": 0.5, "match": "median"}, {"keep": 0.5, "scaling": "none"},
                    {"keep": 0.5, "match": "per_layer"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                A.ScaleMatchedControl(**bad)


class TestBudgetMatched(TestCase):
    GRID = {-1.0: 0.93, -0.5: 0.82, 0.0: 0.66, 1.0: 0.31, 2.0: 0.08}

    def test_smallest_threshold_within_the_budget(self):
        self.assertEqual(A.budget_matched(self.GRID, 0.70), 0.0)
        self.assertEqual(A.budget_matched(self.GRID, 0.66), 0.0)
        self.assertEqual(A.budget_matched(self.GRID, 0.90), -0.5)
        self.assertEqual(A.budget_matched(self.GRID, 0.95), -1.0)
        self.assertEqual(A.budget_matched(self.GRID, 0.10), 2.0)
        self.assertEqual(A.budget_matched(list(self.GRID.items()), 0.5), 1.0)

    def test_tolerance(self):
        self.assertEqual(A.budget_matched(self.GRID, 0.655), 1.0)
        self.assertEqual(A.budget_matched(self.GRID, 0.655, tolerance=0.01), 0.0)

    def test_errors(self):
        with self.assertRaises(ValueError):
            A.budget_matched(self.GRID, 0.05)
        with self.assertRaises(ValueError):
            A.budget_matched({}, 0.5)
        with self.assertWarns(UserWarning):
            A.budget_matched({0.0: 0.5, 1.0: 0.6}, 0.55)


class TestGainDecomposition(TestCase):
    def test_single_numbers(self):
        result = A.decompose_gain(20.25, 21.15, 20.55)
        self.assertAlmostEqual(result.structure_gain, 0.9)
        self.assertAlmostEqual(result.scale_cost, 0.6)
        self.assertAlmostEqual(result.net_gain, 0.3)
        self.assertAlmostEqual(result.net_gain, result.structure_gain - result.scale_cost)
        self.assertTrue(math.isnan(result.structure_gain_se))
        self.assertAlmostEqual(result.structure_share, 3.0)
        self.assertEqual(result.runs, (1, 1, 1))
        self.assertNotIn("+-", str(result))

    def test_runs(self):
        gate, matched, tuned = [20.1, 20.4, 20.3], [21.0, 21.3, 21.5], [20.6, 20.5]
        result = A.decompose_gain(gate, matched, tuned)
        mean = lambda v: sum(v) / len(v)                                           # noqa: E731
        var = lambda v: sum((x - mean(v)) ** 2 for x in v) / (len(v) - 1)          # noqa: E731
        self.assertAlmostEqual(result.structure_gain, mean(matched) - mean(gate))
        self.assertAlmostEqual(result.scale_cost, mean(matched) - mean(tuned))
        self.assertAlmostEqual(result.net_gain, mean(tuned) - mean(gate))
        self.assertAlmostEqual(result.net_gain, result.structure_gain - result.scale_cost)
        self.assertAlmostEqual(result.structure_gain_se, math.sqrt(var(matched) / 3 + var(gate) / 3))
        self.assertAlmostEqual(result.scale_cost_se, math.sqrt(var(matched) / 3 + var(tuned) / 2))
        self.assertEqual(result.runs, (3, 3, 2))
        self.assertIn("+-", str(result))
        self.assertIn("structure_share", result.as_dict())

    def test_paired_runs(self):
        gate, matched, tuned = [20.0, 21.0, 22.0], [21.0, 22.1, 22.9], [20.5, 21.4, 22.6]
        result = A.decompose_gain(gate, matched, tuned, paired=True)
        diffs = [m - g for m, g in zip(matched, gate)]
        mean = sum(diffs) / 3
        se = math.sqrt(sum((d - mean) ** 2 for d in diffs) / 2 / 3)
        self.assertAlmostEqual(result.structure_gain, mean)
        self.assertAlmostEqual(result.structure_gain_se, se)
        unpaired = A.decompose_gain(gate, matched, tuned)
        self.assertLess(result.structure_gain_se, unpaired.structure_gain_se)      # the seed effect cancels
        with self.assertRaises(ValueError):
            A.decompose_gain([1.0, 2.0], [1.0], [1.0], paired=True)
        with self.assertRaises(ValueError):
            A.decompose_gain([], 1.0, 1.0)

    def test_no_net_gain(self):
        self.assertTrue(math.isnan(A.decompose_gain(1.0, 2.0, 1.0).structure_share))

    def test_quadratic_model(self):
        room = 0.8
        self.assertAlmostEqual(A.predicted_gain(0.5, 0.5, room), 0.25 * room)
        self.assertAlmostEqual(A.gain_bound(0.5, room), 0.25 * room)
        self.assertEqual(A.gain_bound(-0.3, room), 0.0)
        self.assertEqual(A.gain_bound(0.0, room), 0.0)
        self.assertAlmostEqual(A.predicted_gain(1.0, 1.0, room), room)            # the oracle recovers the room
        for rho in (-0.5, 0.2, 0.9):
            best = max(A.predicted_gain(rho, r / 100, room) for r in range(0, 201))
            self.assertAlmostEqual(best, A.gain_bound(rho, room), places=3)
            self.assertLess(A.predicted_gain(rho, 2 * abs(rho) + 0.1, room), 0.0)  # too large an allocation loses


class TestLandscape(TestCase):
    def test_sweep(self):
        calls = []

        def evaluate(keep):
            calls.append(keep)
            return (keep - 0.7) ** 2 + 0.2

        landscape = A.keep_rate_sweep(evaluate, [0.5, 0.6, 0.7, 0.8, 0.9])
        self.assertEqual(calls, [0.5, 0.6, 0.7, 0.8, 0.9])
        self.assertEqual(landscape.best_keep, 0.7)
        self.assertAlmostEqual(landscape.best_risk, 0.2)
        self.assertAlmostEqual(landscape.risk_at(0.6), 0.21)
        self.assertAlmostEqual(landscape.risk_at(0.65), 0.205)                     # linear interpolation
        self.assertAlmostEqual(landscape.scale_cost(0.5), 0.04)
        self.assertEqual(landscape.scale_cost(0.7), 0.0)
        self.assertTrue(all(math.isnan(s) for s in landscape.stds))
        row = landscape.rows()[0]
        self.assertEqual((row["keep"], row["risk"], row["runs"]), (0.5, landscape.risks[0], 1))
        self.assertTrue(math.isnan(row["std"]))
        self.assertIn("<- best", str(landscape).splitlines()[3])
        with self.assertRaises(ValueError):
            landscape.risk_at(0.3)

    def test_runs_per_rate(self):
        landscape = A.keep_rate_sweep(lambda keep: [keep, keep + 0.2, keep + 0.1], [0.9, 0.5])
        self.assertClose(landscape.risks, [1.0, 0.6], atol=1e-12)
        self.assertClose(landscape.stds, [0.1, 0.1], atol=1e-12)
        self.assertEqual(landscape.best_keep, 0.5)
        self.assertAlmostEqual(landscape.risk_at(0.7), 0.8)                        # the rates need not be sorted
        self.assertEqual(landscape.rows()[1]["runs"], 3)

    def test_errors(self):
        with self.assertRaises(ValueError):
            A.keep_rate_sweep(lambda keep: 1.0, [])
        with self.assertRaises(ValueError):
            A.keep_rate_sweep(lambda keep: 1.0, [0.5, 0.5])
        with self.assertRaises(ValueError):
            A.keep_rate_sweep(lambda keep: [], [0.5])

    def test_with_real_models(self):
        x, y = batch(64)

        def evaluate(keep):
            torch.manual_seed(0)
            model = tr.convert(mlp(), tr.FixedGate(keep)).eval()
            with torch.no_grad():
                return float(F.cross_entropy(model(x), y))

        landscape = A.keep_rate_sweep(evaluate, [0.25, 0.5, 1.0])
        self.assertEqual(len(landscape.risks), 3)
        self.assertEqual(len(set(landscape.risks)), 3)


class TestDiagnostics(TestCase):
    def test_bernoulli_mask(self):
        layer = tr.MaskedLinear(60, 50, mask=tr.FixedGate(0.3))
        stats = A.mask_statistics(layer, samples=200)
        self.assertAlmostEqual(stats.mean, 0.3, delta=0.005)
        self.assertAlmostEqual(stats.variance, 0.21, delta=0.005)
        self.assertAlmostEqual(stats.zeros, 0.7, delta=0.005)
        self.assertAlmostEqual(stats.equivalent_keep, 0.3, delta=0.005)
        self.assertAlmostEqual(stats.reported_keep, 0.3, places=6)
        self.assertEqual(stats.samples, 200)
        self.assertIn("equivalent keep", str(stats))

    def test_inverted_scaling_has_mean_one(self):
        layer = tr.MaskedLinear(60, 50, mask=tr.DropConnect(keep=0.25, scaling="inverted"))
        stats = A.mask_statistics(layer, samples=200)
        self.assertAlmostEqual(stats.mean, 1.0, delta=0.02)
        self.assertAlmostEqual(stats.equivalent_keep, 0.25, delta=0.01)
        self.assertAlmostEqual(stats.reported_keep, 0.25, places=6)

    def test_continuous_noise(self):
        for gate in (tr.SoftDropConnect(0.5), tr.SoftDropConnect(0.4, definition="paper"),
                     tr.GaussianWeightNoise(0.5, relative=True), tr.L0Gate(granularity="connection")):
            with self.subTest(gate=type(gate).__name__):
                layer = tr.MaskedLinear(60, 50, mask=gate)
                stats = A.mask_statistics(layer, samples=300)
                self.assertAlmostEqual(stats.equivalent_keep, stats.reported_keep, delta=0.02)

    def test_variational_dropout(self):
        layer = tr.MaskedLinear(60, 50, mask=tr.VariationalDropout())
        with torch.no_grad():
            layer.mask.log_sigma2.copy_(torch.log(0.5 * layer.weight.pow(2)))       # alpha = 0.5
        stats = A.mask_statistics(layer, samples=300)
        self.assertAlmostEqual(stats.reported_keep, 1 / 1.5, places=4)
        self.assertAlmostEqual(stats.equivalent_keep, 1 / 1.5, delta=0.02)

    def test_unit_level_gates(self):
        layer = tr.MaskedLinear(400, 5, mask=tr.Dropout(0.3))
        stats = A.mask_statistics(layer, samples=300)
        self.assertAlmostEqual(stats.equivalent_keep, 0.7, delta=0.02)
        self.assertAlmostEqual(stats.mean, 1.0, delta=0.02)
        self.assertTrue(layer.training)
        # a deterministic per-unit factor (the strength of Guided Dropout) does not count as noise
        guided = tr.MaskedLinear(10, 5, mask=tr.GuidedDropout(p=0.3, variant="top-k"))
        stats = A.mask_statistics(guided, samples=20)
        self.assertAlmostEqual(stats.equivalent_keep, 0.7, places=6)
        self.assertAlmostEqual(stats.reported_keep, 0.7, places=6)
        conv = tr.MaskedConv2d(200, 4, 3, mask=tr.SpatialDropout(0.5))
        self.assertAlmostEqual(A.mask_statistics(conv, samples=300).equivalent_keep, 0.5, delta=0.02)

    def test_mode_is_restored_and_errors(self):
        layer = tr.MaskedLinear(6, 5, mask=tr.FixedGate(0.3)).eval()
        A.mask_statistics(layer, samples=4)
        self.assertFalse(layer.mask.training)
        with self.assertRaises(TypeError):
            A.mask_statistics(nn.Linear(3, 3))
        with self.assertRaises(TypeError):
            A.mask_statistics(tr.MaskedLinear(6, 5, mask=tr.Standout()))
        with self.assertRaises(ValueError):
            A.mask_statistics(layer, samples=0)

    def test_effective_rank(self):
        self.assertAlmostEqual(A.effective_rank(torch.eye(5)), 5.0, places=6)
        self.assertAlmostEqual(A.effective_rank(torch.ones(4, 6)), 1.0, places=6)
        self.assertEqual(A.effective_rank(torch.zeros(3, 3)), 0.0)
        self.assertAlmostEqual(A.effective_rank(torch.diag(torch.tensor([1.0, 1.0, 0.0]))), 2.0, places=6)
        value = A.effective_rank(torch.randn(8, 3, 3, 3))                           # kernels are flattened
        self.assertTrue(1.0 < value <= 8.0)
        ranks = A.layer_effective_ranks(tr.convert(mlp(), tr.FreeGate()))
        self.assertEqual(list(ranks), ["0", "2"])
        self.assertTrue(1.0 <= ranks["2"] <= 3.0 + 1e-9)

    def test_overhead(self):
        model = tr.convert(mlp(), tr.FreeGate())
        report = A.overhead(model)
        self.assertEqual(report["network_parameters"], 48 + 8 + 24 + 3)
        self.assertEqual(report["gate_parameters"], 72)
        self.assertEqual(report["gated_weights"], 72)
        self.assertAlmostEqual(report["ratio"], 72 / 83)
        self.assertEqual(A.overhead(tr.fold(model))["gate_parameters"], 0)

    def test_time_forward_and_gap(self):
        model = tr.convert(mlp(), tr.FreeGate()).train()
        seconds = A.time_forward(model, torch.randn(4, 6), repeats=3, warmup=1, train=False)
        self.assertGreater(seconds, 0.0)
        self.assertTrue(model.training)
        self.assertAlmostEqual(A.generalization_gap(0.10, 0.25), 0.15)


class TestPipeline(TestCase):
    """The whole scale-matched protocol on a toy problem (synthetic data; the numbers mean nothing)."""

    def train(self, model, x, y, steps=40):
        optimizer = torch.optim.SGD(tr.param_groups(model, gate_lr=0.05), lr=0.1)
        model.train()
        for _ in range(steps):
            optimizer.zero_grad()
            (F.cross_entropy(model(x), y) + tr.penalty(model)).backward()
            optimizer.step()
        return model.eval()

    def risk(self, model, x, y):
        with torch.no_grad():
            return float(F.cross_entropy(model(x), y))

    def test_protocol(self):
        x, y = batch(128)
        x_test, y_test = batch(128)
        init = mlp().state_dict()

        def fresh():
            model = mlp()
            model.load_state_dict(init)
            return model

        # 1. the tuned uniform baseline, by a sweep
        def uniform(keep):
            return self.risk(self.train(tr.convert(fresh(), tr.FixedGate(keep)), x, y), x_test, y_test)

        landscape = A.keep_rate_sweep(uniform, [0.5, 0.7, 0.9])
        # 2. the gate at the budget-matched operating point
        gated, scales = {}, {}
        for gamma in (0.25, 0.5, 0.75):
            gated[gamma] = self.train(tr.convert(fresh(), tr.TargetedDropout(gamma, 0.5)), x, y)
            scales[gamma] = A.mean_keep(gated[gamma])
        gamma = A.budget_matched(scales, landscape.best_keep, tolerance=1.0)
        model = gated[gamma]
        # 3. its scale-matched control
        control = A.ScaleMatchedControl.from_model(model)
        matched = self.train(control.build(fresh()), x, y)
        self.assertAlmostEqual(A.mean_keep(matched), A.mean_keep(model), places=5)
        # 4. the decomposition
        result = A.decompose_gain(self.risk(model, x_test, y_test), self.risk(matched, x_test, y_test),
                                  landscape.best_risk)
        self.assertAlmostEqual(result.net_gain, result.structure_gain - result.scale_cost)
        # 5. room on the tuned baseline, alignment on the gated network
        baseline = self.train(tr.convert(fresh(), tr.FixedGate(landscape.best_keep)), x, y)
        room = A.estimate_room(baseline, (x_test, y_test))
        self.assertGreaterEqual(room.plug_in, room.feasible - 1e-12)
        alignment = A.estimate_alignment(model, (x_test, y_test))
        self.assertTrue(alignment.defined)
        self.assertTrue(-1.0 <= alignment.rho <= 1.0)
        self.assertLessEqual(alignment.predicted_gain, alignment.bound + 1e-12)
        # 6. deployment
        folded = tr.fold(model)
        self.assertClose(folded(x_test), model(x_test).detach(), atol=1e-5)


if __name__ == "__main__":
    unittest.main()
