"""Core: rate helpers, mask generators, masked layers, convert / fold / fixed_gate, registry."""
from __future__ import annotations

import copy
import io
import pickle
import unittest
import warnings

import torch.nn.functional as F

from _helpers import TestCase, batch, mean_output, mlp, nn, torch, tr
from torchregularizer.core import (InputGate, MaskGenerator, NoDrop, as_mask_generator, check_probability,
                                   equivalent_keep, resolve_drop_rate, straight_through)
from torchregularizer.core import registry


class TestRateHelpers(TestCase):
    def test_resolve_drop_rate(self):
        self.assertEqual(resolve_drop_rate(0.3), 0.3)
        self.assertAlmostEqual(resolve_drop_rate(keep=0.9), 0.1)
        self.assertEqual(resolve_drop_rate(default=0.25), 0.25)
        self.assertEqual(resolve_drop_rate(), 0.5)
        with self.assertRaises(ValueError):
            resolve_drop_rate(0.1, keep=0.9)
        with self.assertRaises(ValueError):
            resolve_drop_rate(1.5)
        with self.assertRaises(ValueError):
            resolve_drop_rate(keep=-0.1)

    def test_check_probability(self):
        self.assertEqual(check_probability(1), 1.0)
        with self.assertRaises(ValueError):
            check_probability(1.0, allow_one=False)
        with self.assertRaises(ValueError):
            check_probability(float("nan"))

    def test_equivalent_keep(self):
        k = torch.tensor(0.3)
        # Bernoulli mask, unscaled: E[M] = k, E[M^2] = k
        self.assertClose(equivalent_keep(k, k), 0.3)
        # the same mask divided by k: E[M] = 1, E[M^2] = 1 / k
        self.assertClose(equivalent_keep(torch.tensor(1.0), 1.0 / k), 0.3)
        # Gaussian noise N(1, alpha): 1 / (1 + alpha)
        alpha = torch.tensor(0.25)
        self.assertClose(equivalent_keep(torch.tensor(1.0), 1.0 + alpha), 0.8)

    def test_straight_through(self):
        keep = torch.tensor([0.2, 0.9, 0.5, 0.0, 1.0], requires_grad=True)
        mask = straight_through(keep)
        self.assertTrue(bool(((mask == 0) | (mask == 1)).all()))
        self.assertEqual(mask[3].item(), 0.0)
        self.assertEqual(mask[4].item(), 1.0)
        (mask * torch.arange(1.0, 6.0)).sum().backward()
        self.assertClose(keep.grad, torch.arange(1.0, 6.0))


class TestFixedGate(TestCase):
    def test_statistics_expectation(self):
        gate = tr.FixedGate(0.7)
        weight = torch.ones(200, 200)
        mask = gate.sample(weight)
        self.assertTrue(bool(((mask == 0) | (mask == 1)).all()))
        self.assertAlmostEqual(float(mask.mean()), 0.7, delta=0.02)
        self.assertClose(gate.expected(weight), 0.7)
        self.assertClose(gate.keep_probability(weight), 0.7)

    def test_statistics_inverted(self):
        gate = tr.FixedGate(0.25, scaling="inverted")
        weight = torch.ones(200, 200)
        mask = gate.sample(weight)
        self.assertTrue(bool(((mask == 0) | (mask == 4.0)).all()))
        self.assertAlmostEqual(float(mask.mean()), 1.0, delta=0.05)
        self.assertClose(gate.expected(weight), 1.0)
        self.assertClose(gate.keep_probability(weight), 0.25)

    def test_per_connection(self):
        keep = torch.tensor([[0.0, 1.0, 0.5], [1.0, 0.0, 0.5]])
        layer = tr.MaskedLinear(3, 2, mask=tr.FixedGate(keep))
        self.assertClose(layer.keep_probability(), keep)
        layer.train()
        for _ in range(5):
            mask = layer.mask.sample(layer.weight)
            self.assertEqual(float(mask[0, 0]), 0.0)
            self.assertEqual(float(mask[0, 1]), 1.0)
            self.assertEqual(float(mask[1, 0]), 1.0)
            self.assertEqual(float(mask[1, 1]), 0.0)
        layer.eval()
        x = torch.randn(4, 3)
        self.assertClose(layer(x), F.linear(x, layer.weight * keep, layer.bias))

    def test_per_connection_inverted(self):
        keep = torch.full((2, 3), 0.5)
        keep[0, 0] = 1.0
        gate = tr.FixedGate(keep, scaling="inverted")
        mask = gate.sample(torch.ones(2, 3))
        self.assertEqual(float(mask[0, 0]), 1.0)
        self.assertTrue(bool(((mask == 0) | (mask == 2.0) | (mask == 1.0)).all()))

    def test_validation(self):
        with self.assertRaises(ValueError):
            tr.FixedGate(1.2)
        with self.assertRaises(ValueError):
            tr.FixedGate(torch.tensor([0.5, -0.1]))
        with self.assertRaises(ValueError):
            tr.FixedGate(0.5, scaling="other")
        with self.assertRaises(ValueError):
            tr.MaskedLinear(3, 2, mask=tr.FixedGate(torch.full((4, 4), 0.5)))

    def test_buffer_follows_state_dict(self):
        layer = tr.MaskedLinear(3, 2, mask=tr.FixedGate(torch.rand(2, 3)))
        other = tr.MaskedLinear(3, 2, mask=tr.FixedGate(torch.zeros(2, 3)))
        other.load_state_dict(layer.state_dict())
        self.assertClose(other.mask.keep, layer.mask.keep)
        self.assertEqual(len(list(layer.mask.parameters())), 0)


class TestMaskedLayers(TestCase):
    def test_linear_is_linear(self):
        layer = tr.MaskedLinear(5, 4)
        self.assertIsInstance(layer, nn.Linear)
        self.assertIsInstance(layer.mask, NoDrop)
        x = torch.randn(3, 5)
        self.assertClose(layer(x), F.linear(x, layer.weight, layer.bias))
        self.assertEqual(sorted(layer.state_dict()), ["bias", "weight"])

    def test_conv_is_conv(self):
        layer = tr.MaskedConv2d(3, 4, 3, padding=1)
        self.assertIsInstance(layer, nn.Conv2d)
        x = torch.randn(2, 3, 6, 6)
        self.assertClose(layer(x), F.conv2d(x, layer.weight, layer.bias, padding=1))
        self.assertEqual(sorted(layer.state_dict()), ["bias", "weight"])

    def test_training_mean_matches_inference(self):
        for scaling in ("expectation", "inverted"):
            layer = tr.MaskedLinear(6, 4, mask=tr.FixedGate(0.7, scaling=scaling))
            x = torch.randn(5, 6)
            layer.train()
            average = mean_output(layer, x, 4000)
            layer.eval()
            self.assertClose(average, layer(x), atol=0.12, msg=scaling)

    def test_conv_training_mean_matches_inference(self):
        layer = tr.MaskedConv2d(2, 3, 3, mask=tr.DropConnect(0.4))
        x = torch.randn(2, 2, 5, 5)
        layer.train()
        average = mean_output(layer, x, 3000)
        layer.eval()
        self.assertClose(average, layer(x), atol=0.15)
        self.assertClose(layer(x), F.conv2d(x, 0.6 * layer.weight, layer.bias), atol=1e-6)

    def test_bias_is_not_masked(self):
        layer = tr.MaskedLinear(4, 3, mask=tr.FixedGate(0.5))
        layer.train()
        self.assertClose(layer(torch.zeros(2, 4)), layer.bias.detach().expand(2, 3))

    def test_helpers_of_the_layer(self):
        layer = tr.MaskedLinear(4, 3, mask=tr.FixedGate(0.5))
        self.assertEqual(tuple(layer.keep_probability().shape), (3, 4))
        self.assertClose(layer.expected_mask(), torch.full((3, 4), 0.5))
        self.assertClose(layer.effective_weight(), 0.5 * layer.weight.detach())
        self.assertIsNone(layer.penalty())
        self.assertClose(layer.reference_scale(0.3), 0.3)
        inverted = tr.MaskedLinear(4, 3, mask=tr.FixedGate(0.5, scaling="inverted"))
        self.assertClose(inverted.reference_scale(0.3), 1.0)

    def test_one_generator_per_layer(self):
        gate = tr.FixedGate(0.5)
        tr.MaskedLinear(4, 3, mask=gate)
        with self.assertRaises(ValueError):
            tr.MaskedLinear(4, 3, mask=gate)

    def test_activation_inside_the_layer(self):
        layer = tr.MaskedLinear(4, 3, mask=tr.FixedGate(0.5), activation=nn.ReLU())
        layer.eval()
        x = torch.randn(5, 4)
        self.assertClose(layer(x), F.relu(F.linear(x, 0.5 * layer.weight, layer.bias)))

    def test_grouped_conv_and_unit_gate(self):
        with self.assertRaises(NotImplementedError):
            tr.MaskedConv2d(4, 4, 3, groups=2, mask=tr.Dropout(0.5))
        # connection-level gates are fine on grouped convolutions
        layer = tr.MaskedConv2d(4, 4, 3, groups=2, mask=tr.FixedGate(0.5))
        self.assertEqual(tuple(layer(torch.randn(1, 4, 5, 5)).shape), (1, 4, 3, 3))

    def test_as_mask_generator(self):
        self.assertIsInstance(as_mask_generator(None), NoDrop)
        gate = tr.FixedGate(0.5)
        self.assertIs(as_mask_generator(gate), gate)
        self.assertIsInstance(as_mask_generator(nn.Dropout(0.1)), InputGate)
        with self.assertRaises(TypeError):
            as_mask_generator(0.5)
        with self.assertRaises(ValueError):
            MaskGenerator("sideways")


class TestInputGate(TestCase):
    def test_dropout_in_front_of_a_layer(self):
        layer = tr.MaskedLinear(6, 4, mask=tr.Dropout(0.25))
        self.assertEqual(layer.mask.granularity, "unit")
        self.assertEqual(layer.mask.scaling, "inverted")
        self.assertClose(layer.keep_probability(), torch.full((4, 6), 0.75))
        x = torch.randn(3, 6)
        layer.eval()
        self.assertClose(layer(x), F.linear(x, layer.weight, layer.bias))
        torch.manual_seed(5)
        layer.train()
        got = layer(x)
        torch.manual_seed(5)
        want = F.linear(F.dropout(x, 0.25, True), layer.weight, layer.bias)
        self.assertClose(got, want)

    def test_torch_dropout_module(self):
        layer = tr.MaskedLinear(6, 4, mask=nn.Dropout(0.2))
        self.assertClose(layer.keep_probability(), torch.full((4, 6), 0.8))
        self.assertClose(layer.expected_mask(), torch.ones(4, 6))

    def test_expectation_scaling_is_reported(self):
        layer = tr.MaskedLinear(6, 4, mask=tr.Dropout(0.25, scaling="expectation"))
        self.assertEqual(layer.mask.scaling, "expectation")
        self.assertClose(layer.expected_mask(), torch.full((4, 6), 0.75))
        x = torch.randn(3, 6)
        layer.eval()
        self.assertClose(layer(x), F.linear(x, 0.75 * layer.weight, layer.bias))
        self.assertClose(layer.reference_scale(0.5), 0.5)

    def test_no_weight_mask(self):
        layer = tr.MaskedLinear(6, 4, mask=tr.Dropout(0.25))
        with self.assertRaises(RuntimeError):
            layer.mask.sample(layer.weight)

    def test_conv_units_are_channels(self):
        layer = tr.MaskedConv2d(3, 4, 3, mask=tr.SpatialDropout(0.5))
        keep = layer.keep_probability()
        self.assertEqual(tuple(keep.shape), (4, 3, 3, 3))
        self.assertClose(keep, torch.full((4, 3, 3, 3), 0.5))

    def test_a_module_that_needs_more_than_the_input_is_refused(self):
        """Refused when it is attached, with a message that says why, not at the first forward pass."""

        class TwoInputs(nn.Module):
            def forward(self, x, other):
                return x + other

        class NoInput(nn.Module):
            def forward(self):
                return torch.zeros(1)

        class Flexible(nn.Module):
            def forward(self, *inputs, scale=1.0):
                return inputs[0] * scale

        class OptionalSecond(nn.Module):
            def forward(self, x, other=None):
                return x

        class OptsOut(nn.Module):
            usable_as_gate = False

            def forward(self, x):
                return x

        for module, reason in ((TwoInputs(), "needs 2 arguments"), (NoInput(), "needs 0 arguments"),
                               (nn.ModuleList(), "has no forward"), (OptsOut(), "does not multiply the input"),
                               (tr.ShakeShake(), "needs 2 arguments"), (tr.Swapout(), "needs 2 arguments"),
                               (tr.FastDropoutLinear(6, 4), "does not multiply the input"),
                               (tr.DropKey(0.1), "does not multiply the input")):
            with self.subTest(module=type(module).__name__):
                with self.assertRaisesRegex(TypeError, "cannot be the gate of a layer") as caught:
                    tr.MaskedLinear(6, 4, mask=module)
                self.assertIn(reason, str(caught.exception))
                with self.assertRaises(TypeError):
                    tr.convert(mlp(), module)
        x = torch.randn(3, 6)
        for module in (Flexible(), OptionalSecond(), nn.Identity(), nn.Dropout(0.0)):
            layer = tr.MaskedLinear(6, 4, mask=module)
            self.assertClose(layer(x), F.linear(x, layer.weight, layer.bias))


class TestConvert(TestCase):
    def test_shares_parameters_and_keys(self):
        model = mlp()
        weights = [model[0].weight, model[2].weight]
        keys = sorted(k for k in model.state_dict())
        out = tr.convert(model, tr.DropConnect(0.5))
        self.assertIs(out, model)
        self.assertIsInstance(model[0], tr.MaskedLinear)
        self.assertIsInstance(model[2], tr.MaskedLinear)
        self.assertIs(model[0].weight, weights[0])
        self.assertIs(model[2].weight, weights[1])
        self.assertEqual(sorted(k for k in model.state_dict()), keys)
        self.assertIsNot(model[0].mask, model[2].mask)

    def test_gate_state_is_added_to_the_state_dict(self):
        model = tr.convert(mlp(), tr.FreeGate())
        keys = set(model.state_dict())
        self.assertIn("0.mask.logit", keys)
        self.assertIn("2.mask.logit", keys)
        self.assertIn("0.weight", keys)

    def test_pretrained_checkpoint_loads(self):
        plain = mlp()
        gated = tr.convert(mlp(), tr.FreeGate())
        result = gated.load_state_dict(plain.state_dict(), strict=False)
        self.assertEqual(result.unexpected_keys, [])
        self.assertTrue(all(".mask." in key for key in result.missing_keys))
        self.assertClose(gated[0].weight, plain[0].weight)

    def test_include_exclude(self):
        model = tr.convert(mlp(), tr.DropConnect(0.5), include="0")
        self.assertIsInstance(model[0], tr.MaskedLinear)
        self.assertNotIsInstance(model[2], tr.MaskedLinear)
        model = tr.convert(mlp(), tr.DropConnect(0.5), exclude=["2"])
        self.assertIsInstance(model[0], tr.MaskedLinear)
        self.assertNotIsInstance(model[2], tr.MaskedLinear)
        model = tr.convert(mlp(), tr.DropConnect(0.5), include=lambda name, layer: layer.out_features == 3)
        self.assertNotIsInstance(model[0], tr.MaskedLinear)
        self.assertIsInstance(model[2], tr.MaskedLinear)

    def test_nested_names_and_patterns(self):
        model = nn.ModuleDict({"body": mlp(), "head": nn.Linear(3, 2)})
        tr.convert(model, tr.DropConnect(0.5), include="body.*")
        self.assertEqual([name for name, _ in tr.masked_layers(model)], ["body.0", "body.2"])

    def test_callable_spec(self):
        model = mlp()
        tr.convert(model, lambda name, layer: tr.FixedGate(0.9) if name == "0" else None)
        self.assertIsInstance(model[0], tr.MaskedLinear)
        self.assertNotIsInstance(model[2], tr.MaskedLinear)
        self.assertClose(model[0].mask.keep, 0.9)

    def test_convert_again_replaces_the_gate(self):
        model = mlp()
        weight = model[0].weight
        tr.convert(model, tr.DropConnect(0.5))
        tr.convert(model, tr.FreeGate())
        self.assertIsInstance(model[0].mask, tr.FreeGate)
        self.assertIs(model[0].weight, weight)
        tr.convert(model, None)
        self.assertIsInstance(model[0].mask, NoDrop)

    def test_bound_prototype_is_refused(self):
        gate = tr.FixedGate(0.5)
        tr.MaskedLinear(6, 8, mask=gate)
        with self.assertRaises(ValueError):
            tr.convert(mlp(), gate)
        with self.assertRaises(TypeError):
            tr.convert(mlp(), 0.5)

    def test_single_layer(self):
        plain = nn.Linear(4, 3)
        gated = tr.convert(plain, tr.DropConnect(0.5))
        self.assertIsInstance(gated, tr.MaskedLinear)
        self.assertIs(gated.weight, plain.weight)

    def test_mode_is_kept(self):
        model = mlp().eval()
        tr.convert(model, tr.DropConnect(0.5))
        self.assertFalse(model[0].training)
        self.assertFalse(model[0].mask.training)

    def test_convolutions_only_on_request(self):
        model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.Flatten(), nn.Linear(4, 2))
        tr.convert(model, tr.DropConnect(0.5))
        self.assertNotIsInstance(model[0], tr.MaskedConv2d)
        self.assertIsInstance(model[2], tr.MaskedLinear)
        tr.convert(model, tr.DropConnect(0.5), types=(nn.Linear, nn.Conv2d))
        self.assertIsInstance(model[0], tr.MaskedConv2d)
        self.assertEqual(model[0].stride, (1, 1))

    def test_attention_is_skipped_with_a_warning(self):
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = nn.MultiheadAttention(8, 2, batch_first=True)
                self.fc = nn.Linear(8, 8)

        block = Block()
        with self.assertWarns(UserWarning):
            tr.convert(block, tr.DropConnect(0.5))
        self.assertNotIsInstance(block.attn.out_proj, tr.MaskedLinear)
        self.assertIsInstance(block.fc, tr.MaskedLinear)

    def test_device_and_dtype_follow_the_layer(self):
        model = mlp().double()
        tr.convert(model, tr.FreeGate())
        self.assertEqual(model[0].mask.logit.dtype, torch.float64)
        out = model(torch.randn(3, 6, dtype=torch.float64))
        self.assertEqual(out.dtype, torch.float64)
        model.float()
        self.assertEqual(model[0].mask.logit.dtype, torch.float32)
        self.assertEqual(model(torch.randn(3, 6)).dtype, torch.float32)


class TestParameters(TestCase):
    def test_partition(self):
        model = tr.convert(mlp(), tr.FreeGate())
        gates = tr.gate_parameters(model)
        weights = tr.weight_parameters(model)
        self.assertEqual(len(gates), 2)
        self.assertEqual(len(weights), 4)
        self.assertEqual({id(p) for p in gates} & {id(p) for p in weights}, set())
        self.assertEqual(len(gates) + len(weights), len(list(model.parameters())))

    def test_standalone_regularizers_count_as_gates(self):
        model = nn.Sequential(nn.Linear(6, 8), tr.ConcreteDropout(), nn.Linear(8, 3))
        self.assertEqual(len(tr.gate_parameters(model)), 1)
        self.assertEqual(len(tr.weight_parameters(model)), 4)

    def test_param_groups(self):
        model = tr.convert(mlp(), tr.FreeGate())
        groups = tr.param_groups(model, gate_lr=1e-3)
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[1]["lr"], 1e-3)
        self.assertEqual(groups[1]["weight_decay"], 0.0)
        self.assertNotIn("lr", groups[0])
        optimizer = torch.optim.SGD(groups, lr=0.1, weight_decay=1e-4)
        self.assertEqual(optimizer.param_groups[0]["weight_decay"], 1e-4)
        self.assertEqual(optimizer.param_groups[1]["weight_decay"], 0.0)
        # no gates: a single group
        self.assertEqual(len(tr.param_groups(tr.convert(mlp(), tr.DropConnect(0.5)))), 1)
        loose = tr.param_groups(model, gate_weight_decay=None)
        self.assertNotIn("weight_decay", loose[1])

    def test_masked_layers(self):
        model = tr.convert(mlp(), tr.DropConnect(0.5))
        self.assertEqual([name for name, _ in tr.masked_layers(model)], ["0", "2"])
        self.assertEqual(list(tr.masked_layers(mlp())), [])


class TestPenalty(TestCase):
    def test_zero_without_auxiliary_loss(self):
        model = tr.convert(mlp(), tr.DropConnect(0.5))
        value = tr.penalty(model)
        self.assertEqual(float(value), 0.0)
        self.assertFalse(value.requires_grad)
        self.assertEqual(float(tr.penalty(nn.Identity())), 0.0)

    def test_sum_over_layers(self):
        model = tr.convert(mlp(), tr.VariationalDropout())
        want = sum(layer.mask.penalty(layer.weight) for _, layer in tr.masked_layers(model))
        self.assertClose(tr.penalty(model), want.detach())
        self.assertTrue(tr.penalty(model).requires_grad)

    def test_input_gate_is_counted_once(self):
        model = tr.convert(mlp(), tr.ConcreteDropout())
        want = sum(layer.penalty() for _, layer in tr.masked_layers(model))
        self.assertClose(tr.penalty(model), want.detach(), atol=1e-12)

    def test_standalone_regularizer(self):
        model = nn.Sequential(nn.Linear(6, 8), tr.ConcreteDropout(), nn.Linear(8, 3))
        model(torch.randn(2, 6))
        self.assertClose(tr.penalty(model), model[1].penalty().detach(), atol=1e-12)
        self.assertNotEqual(tr.penalty(model).item(), 0.0)


class TestFold(TestCase):
    GATES = {
        "free": lambda: tr.FreeGate(0.6),
        "dropconnect": lambda: tr.DropConnect(0.3),
        "dropconnect-inverted": lambda: tr.DropConnect(0.3, scaling="inverted"),
        "dropconnect-original": lambda: tr.DropConnect(0.3, mode="original"),
        "soft": lambda: tr.SoftDropConnect(0.5),
        "soft-paper": lambda: tr.SoftDropConnect(0.4, definition="paper"),
        "dynamic": lambda: tr.DynamicDropConnect(),
        "variational": lambda: tr.VariationalDropout(),
        "targeted-prune": lambda: tr.TargetedDropout(0.5, 0.5, inference="prune"),
        "l0": lambda: tr.L0Gate(),
        "l0-connection": lambda: tr.L0Gate(granularity="connection"),
        "weight-noise": lambda: tr.GaussianWeightNoise(0.05),
        "dropout": lambda: tr.Dropout(0.2),
        "dropout-expectation": lambda: tr.Dropout(0.2, scaling="expectation"),
        "concrete": lambda: tr.ConcreteDropout(),
        "guided": lambda: tr.GuidedDropout(p=0.2),
        "torch-dropout": lambda: nn.Dropout(0.2),
        "none": lambda: None,
    }

    def test_folded_network_equals_inference(self):
        x = torch.randn(7, 6)
        for name, make in self.GATES.items():
            with self.subTest(gate=name):
                model = tr.convert(mlp(), make()).eval()
                want = model(x)
                folded = tr.fold(model)
                self.assertIs(type(folded[0]), nn.Linear)
                self.assertIs(type(folded[2]), nn.Linear)
                self.assertClose(folded(x), want, atol=1e-6)
                self.assertIsInstance(model[0], tr.MaskedLinear)
                self.assertEqual(len(tr.gate_parameters(folded)), 0)

    def test_conv(self):
        model = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(4 * 16, 2))
        tr.convert(model, tr.FreeGate(0.6), types=(nn.Linear, nn.Conv2d))
        model.eval()
        x = torch.randn(2, 3, 4, 4)
        folded = tr.fold(model)
        self.assertIs(type(folded[0]), nn.Conv2d)
        self.assertClose(folded(x), model(x), atol=1e-6)

    def test_inplace(self):
        model = tr.convert(mlp(), tr.DropConnect(0.3)).eval()
        out = tr.fold(model, inplace=True)
        self.assertIs(out, model)
        self.assertIs(type(model[0]), nn.Linear)

    def test_single_layer_and_mode(self):
        layer = tr.MaskedLinear(4, 3, mask=tr.DropConnect(0.5))
        layer.train()
        plain = tr.fold(layer)
        self.assertIs(type(plain), nn.Linear)
        self.assertTrue(plain.training)
        self.assertTrue(layer.training)
        self.assertClose(plain.weight, 0.5 * layer.weight.detach())

    def test_module_activation_is_kept(self):
        layer = tr.MaskedLinear(4, 3, mask=tr.DropConnect(0.5), activation=nn.Tanh()).eval()
        folded = tr.fold(layer)
        x = torch.randn(5, 4)
        self.assertClose(folded(x), layer(x), atol=1e-6)

    def test_what_cannot_be_folded(self):
        with self.assertRaises(ValueError):       # input-dependent
            tr.fold(tr.MaskedLinear(4, 3, mask=tr.Standout()))
        with self.assertRaises(ValueError):       # functional activation
            tr.fold(tr.MaskedLinear(4, 3, mask=tr.DropConnect(0.5), activation=torch.relu))
        with self.assertRaises(ValueError):       # random inference
            tr.fold(tr.MaskedLinear(4, 3, mask=tr.SoftDropConnect(0.5, sample_at_inference=True)))
        with self.assertRaises(ValueError):       # inference by sampling
            tr.fold(tr.MaskedLinear(4, 3, mask=tr.DropConnect(0.5, mode="original"), activation=nn.ReLU()))
        # the mean inference of the original form can be folded
        layer = tr.MaskedLinear(4, 3, mask=tr.DropConnect(0.5, mode="original", samples=0),
                                activation=nn.ReLU()).eval()
        x = torch.randn(5, 4)
        self.assertClose(tr.fold(layer)(x), layer(x), atol=1e-6)


class TestFixedGateContext(TestCase):
    def test_scalar(self):
        model = tr.convert(mlp(), tr.FreeGate()).train()
        x = torch.randn(4, 6)
        with tr.fixed_gate(model, 0.6):
            one, two = model(x), model(x)
            want = F.linear(F.relu(F.linear(x, 0.6 * model[0].weight, model[0].bias)),
                            0.6 * model[2].weight, model[2].bias)
        self.assertClose(one, two)
        self.assertClose(one, want)
        self.assertIsNone(model[0]._fixed)
        self.assertFalse(torch.equal(model(x), model(x)))

    def test_mapping_and_restore_on_error(self):
        model = tr.convert(mlp(), tr.DropConnect(0.5)).eval()
        x = torch.randn(4, 6)
        gate = torch.rand(8, 6)
        try:
            with tr.fixed_gate(model, {"0": gate}):
                got = model(x)
                self.assertIsNone(model[2]._fixed)
                raise RuntimeError("stop")
        except RuntimeError:
            pass
        self.assertIsNone(model[0]._fixed)
        want = F.linear(F.relu(F.linear(x, gate * model[0].weight, model[0].bias)),
                        0.5 * model[2].weight, model[2].bias)
        self.assertClose(got, want)

    def test_unknown_layer(self):
        model = tr.convert(mlp(), tr.DropConnect(0.5))
        with self.assertRaises(KeyError):
            with tr.fixed_gate(model, {"7": 0.5}):
                pass

    def test_nested(self):
        model = tr.convert(mlp(), tr.DropConnect(0.5)).eval()
        with tr.fixed_gate(model, 0.9):
            with tr.fixed_gate(model, 0.1):
                self.assertEqual(model[0]._fixed, 0.1)
            self.assertEqual(model[0]._fixed, 0.9)
        self.assertIsNone(model[0]._fixed)

    def test_original_dropconnect_scales_the_bias(self):
        layer = tr.MaskedLinear(4, 3, mask=tr.DropConnect(0.25, mode="original")).eval()
        x = torch.randn(5, 4)
        with tr.fixed_gate(layer, 0.75):
            fixed = layer(x)
        self.assertClose(fixed, layer(x), atol=1e-6)
        self.assertClose(fixed, 0.75 * F.linear(x, layer.weight, layer.bias), atol=1e-6)


class TestSerialisation(TestCase):
    def test_deepcopy_pickle_and_state_dict(self):
        x = torch.randn(4, 6)
        for name, make in TestFold.GATES.items():
            with self.subTest(gate=name):
                model = tr.convert(mlp(), make())
                model.train()
                model(x)                                    # input-dependent state, hooks
                model.eval()
                want = model(x)
                self.assertClose(copy.deepcopy(model)(x), want, atol=1e-6)
                self.assertClose(pickle.loads(pickle.dumps(model))(x), want, atol=1e-6)
                buffer = io.BytesIO()
                torch.save(model.state_dict(), buffer)
                buffer.seek(0)
                fresh = tr.convert(mlp(), make()).eval()
                fresh.load_state_dict(torch.load(buffer))
                self.assertClose(fresh(x), want, atol=1e-6)


class TestRegistry(TestCase):
    def test_names(self):
        names = tr.available()
        self.assertEqual(names, sorted(names))
        for name in ("free_gate", "dropconnect", "dropout", "concrete_dropout", "variational_dropout", "rdrop"):
            self.assertIn(name, names)
        self.assertIn("free_gate", tr.available("adaptive"))
        self.assertNotIn("free_gate", tr.available("stochastic"))

    def test_get_and_create(self):
        self.assertIs(tr.get("free_gate"), tr.FreeGate)
        self.assertIs(tr.get("Drop-Path"), tr.DropPath)
        self.assertIs(tr.get("soft dropconnect"), tr.SoftDropConnect)
        gate = tr.create("free_gate", init_keep=0.7)
        self.assertEqual(gate.init_keep, 0.7)
        with self.assertRaises(KeyError):
            tr.get("no-such-method")

    def test_cards(self):
        cards = tr.method_table()
        self.assertEqual(len(cards), len(tr.available()))
        families = [card.family for card in cards]
        order = list(tr.core.FAMILY_ORDER)
        self.assertEqual(order, ["stochastic", "adaptive", "structured", "transformer", "recurrent", "graph", "data",
                                 "schedule", "penalty", "loss", "optimization"])
        ranks = [order.index(f) for f in families]
        self.assertEqual(ranks, sorted(ranks))
        for card in cards:
            self.assertIn(card.status, tr.STATUS)
            self.assertTrue(card.source)
            self.assertTrue(card.title)
            self.assertEqual(card.name, card.name.lower())
            self.assertIs(tr.info(card.name), card)
            self.assertEqual(set(card.as_dict()), {"name", "title", "family", "distribution", "granularity",
                                                   "scaling", "source", "status", "notes"})

    def test_no_method_claims_to_be_reproduced(self):
        for card in tr.method_table():
            text = (card.notes + " " + card.scaling + " " + card.status).lower()
            self.assertNotIn("reproduced", text)
            self.assertNotIn("verified", text)

    def test_register_rules(self):
        with self.assertRaises(TypeError):
            registry.register(type("NoCard", (), {}))

        class Clash(MaskGenerator):
            info = tr.MethodInfo(name="free_gate", title="x", family="adaptive", distribution="bernoulli",
                                 granularity="connection", scaling="-", source="-", status="generic")

        with self.assertRaises(ValueError):
            registry.register(Clash)
        with self.assertRaises(ValueError):
            tr.MethodInfo(name="x", title="x", family="adaptive", distribution="bernoulli",
                          granularity="connection", scaling="-", source="-", status="reproduced")

    def test_custom_generator(self):
        class Checkerboard(MaskGenerator):
            def keep_probability(self, weight):
                index = torch.arange(weight.numel(), device=weight.device).reshape(weight.shape)
                return (index % 2).to(weight.dtype)

            def sample(self, weight):
                return self.keep_probability(weight)

        layer = tr.MaskedLinear(4, 2, mask=Checkerboard())
        x = torch.randn(3, 4)
        mask = torch.tensor([[0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]])
        layer.train()
        self.assertClose(layer(x), F.linear(x, layer.weight * mask, layer.bias))
        layer.eval()
        self.assertClose(layer(x), F.linear(x, layer.weight * mask, layer.bias))


class TestWarningsAreClean(TestCase):
    def test_forward_emits_no_warning(self):
        x, y = batch()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for name, make in TestFold.GATES.items():
                model = tr.convert(mlp(), make()).train()
                loss = F.cross_entropy(model(x), y) + 1e-4 * tr.penalty(model)
                loss.backward()
                model.eval()
                model(x)
                repr(model)


class TestFixedGatePrecision(TestCase):
    def test_a_number_takes_the_default_precision(self):
        gate = tr.FixedGate(0.7)
        self.assertEqual(gate.keep.dtype, torch.get_default_dtype())
        self.assertEqual(tr.FixedGate(1).keep.dtype, torch.get_default_dtype())

    def test_a_tensor_keeps_its_precision(self):
        keep = torch.full((4, 6), 0.7, dtype=torch.float64)
        gate = tr.FixedGate(keep)
        self.assertEqual(gate.keep.dtype, torch.float64)
        keep[0, 0] = 0.1                                             # the gate holds a copy
        self.assertEqual(float(gate.keep[0, 0]), 0.7)

    def test_the_layer_keeps_its_own_precision(self):
        layer = tr.MaskedLinear(6, 4, mask=tr.FixedGate(torch.full((4, 6), 0.7, dtype=torch.float64)))
        x = torch.randn(3, 6)
        for mode in (layer.train(), layer.eval()):
            self.assertEqual(mode(x).dtype, torch.float32)
        self.assertEqual(layer.keep_probability().dtype, torch.float32)
        self.assertEqual(tr.fold(nn.Sequential(layer))[0].weight.dtype, torch.float32)
        double = tr.MaskedLinear(6, 4, mask=tr.FixedGate(0.7)).double()
        self.assertEqual(double(x.double()).dtype, torch.float64)


if __name__ == "__main__":
    unittest.main()
