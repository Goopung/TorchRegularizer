"""Structured and Transformer regularizers: paths, blocks, layers, time steps, keys, heads, patches."""
from __future__ import annotations

import unittest

import torch.nn.functional as F

from _helpers import TestCase, nn, torch, tr

try:
    import torchvision
except Exception:                                   # pragma: no cover - optional dependency
    torchvision = None
try:
    import timm
except Exception:                                   # pragma: no cover - optional dependency
    timm = None


class TestDropPath(TestCase):
    def test_rows_are_dropped_whole(self):
        x = torch.ones(2000, 3, 4)
        out = tr.drop_path(x, 0.3)
        per_row = out.flatten(1)
        self.assertTrue(bool(((per_row == 0).all(1) | (per_row == 1 / 0.7).all(1)).all()))
        self.assertAlmostEqual(float((per_row[:, 0] == 0).float().mean()), 0.3, delta=0.04)

    def test_batch_mode(self):
        x = torch.ones(8, 3)
        seen = set()
        for _ in range(40):
            out = tr.drop_path(x, 0.5, mode="batch")
            self.assertTrue(bool((out == out[0, 0]).all()))
            seen.add(float(out[0, 0]))
        self.assertEqual(seen, {0.0, 2.0})

    def test_expectation_scaling_is_the_rule_of_the_paper(self):
        x = torch.ones(2000, 3)
        out = tr.drop_path(x, 0.3, scaling="expectation")
        self.assertTrue(bool(((out == 0) | (out == 1)).all()))
        self.assertClose(tr.drop_path(x, 0.3, training=False, scaling="expectation"), 0.7 * x)
        self.assertIs(tr.drop_path(x, 0.3, training=False), x)

    def test_edge_rates(self):
        x = torch.randn(4, 3)
        self.assertIs(tr.drop_path(x, 0.0), x)
        self.assertClose(tr.drop_path(x, 1.0), torch.zeros(4, 3))
        for bad in ({"p": 1.5}, {"p": 0.5, "mode": "column"}, {"p": 0.5, "scaling": "none"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tr.drop_path(x, **bad)

    @unittest.skipIf(torchvision is None, "torchvision is not installed")
    def test_same_numbers_as_torchvision(self):
        x = torch.randn(16, 5, 3)
        for mode in ("row", "batch"):
            torch.manual_seed(5)
            got = tr.drop_path(x, 0.4, mode=mode)
            torch.manual_seed(5)
            want = torchvision.ops.stochastic_depth(x, 0.4, mode, True)
            self.assertClose(got, want, msg=mode)

    @unittest.skipIf(timm is None, "timm is not installed")
    def test_same_numbers_as_timm(self):
        x = torch.randn(16, 5, 3)
        torch.manual_seed(5)
        got = tr.drop_path(x, 0.4)
        torch.manual_seed(5)
        want = timm.layers.drop_path(x, 0.4, True)
        self.assertClose(got, want)

    def test_module(self):
        self.assertIs(tr.StochasticDepth, tr.DropPath)
        layer = tr.DropPath()
        x = torch.randn(4, 3)
        self.assertIs(layer(x), x)                                  # default rate 0
        layer = tr.DropPath(keep=0.8)
        self.assertAlmostEqual(layer.p, 0.2)
        self.assertClose(layer.keep_probability(), 0.8)
        self.assertIsNone(layer.inference_scale())
        self.assertIs(layer.eval()(x), x)
        paper = tr.DropPath(0.2, scaling="expectation").eval()
        self.assertClose(paper(x), 0.8 * x)
        self.assertClose(paper.inference_scale(), 0.8)
        with self.assertRaises(ValueError):
            tr.DropPath(0.2, mode="column")
        self.assertIn("p=0.2", repr(paper))

    def test_in_a_residual_block(self):
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(4, 4)
                self.drop_path = tr.DropPath(1.0)

            def forward(self, x):
                return x + self.drop_path(self.fc(x))

        block, x = Block(), torch.randn(3, 4)
        self.assertClose(block.train()(x), x)                       # the branch is always dropped
        self.assertClose(block.eval()(x), x + block.fc(x).detach())


class TestDropBlock(TestCase):
    @unittest.skipIf(torchvision is None, "torchvision is not installed")
    def test_same_numbers_as_torchvision(self):
        x = torch.randn(4, 3, 12, 12)
        for block_size in (3, 5):
            torch.manual_seed(9)
            got = tr.drop_block2d(x, 0.2, block_size)
            torch.manual_seed(9)
            want = torchvision.ops.drop_block2d(x, 0.2, block_size)
            self.assertClose(got, want, atol=1e-6, msg=str(block_size))

    def test_zeros_form_blocks(self):
        x = torch.ones(8, 4, 12, 12)
        out = tr.drop_block2d(x, 0.2, 3)
        zero = (out == 0).float()
        self.assertGreater(float(zero.mean()), 0.02)
        whole = (F.avg_pool2d(zero, 3, stride=1) == 1).float()        # windows that are entirely zero
        covered = F.max_pool2d(F.pad(whole, [2, 2, 2, 2]), 3, stride=1)
        self.assertEqual(tuple(covered.shape), tuple(zero.shape))
        self.assertTrue(bool((zero <= covered).all()))               # every zero lies in such a window

    def test_rescaled_by_the_surviving_fraction(self):
        x = torch.ones(8, 4, 12, 12)
        out = tr.drop_block2d(x, 0.2, 3)
        survivors = out[out != 0]
        self.assertClose(survivors, survivors[0].expand_as(survivors))
        self.assertAlmostEqual(float(out.mean()), 1.0, delta=1e-4)

    def test_shared_mask(self):
        x = torch.ones(4, 6, 10, 10)
        out = tr.drop_block2d(x, 0.3, 3, shared=True)
        self.assertClose(out, out[:, :1].expand_as(out))
        separate = tr.drop_block2d(x, 0.3, 3)
        self.assertFalse(torch.equal(separate, separate[:, :1].expand_as(separate)))

    def test_identity_cases_and_errors(self):
        x = torch.randn(2, 3, 8, 8)
        self.assertIs(tr.drop_block2d(x, 0.3, 3, training=False), x)
        self.assertIs(tr.drop_block2d(x, 0.0, 3), x)
        with self.assertRaises(ValueError):
            tr.drop_block2d(x, 0.3, 4)
        with self.assertRaises(ValueError):
            tr.drop_block2d(torch.randn(2, 3, 8), 0.3, 3)
        with self.assertRaises(ValueError):
            tr.drop_block2d(x, 1.3, 3)
        # a block larger than the map is cut to the map
        self.assertEqual(tuple(tr.drop_block2d(torch.randn(2, 3, 5, 5), 0.3, 7).shape), (2, 3, 5, 5))

    def test_module(self):
        layer = tr.DropBlock2d(keep=0.9, block_size=3)
        self.assertAlmostEqual(layer.p, 0.1)
        self.assertClose(layer.keep_probability(), 0.9)
        x = torch.randn(2, 3, 8, 8)
        self.assertIs(layer.eval()(x), x)
        torch.manual_seed(1)
        got = layer.train()(x)
        torch.manual_seed(1)
        self.assertClose(got, tr.drop_block2d(x, 0.1, 3))
        with self.assertRaises(ValueError):
            tr.DropBlock2d(0.1, block_size=0)
        # the rate can be scheduled like any other
        scheduler = tr.RegularizationScheduler(layer, tr.schedulers.LinearSchedule(0.0, 0.1), 5)
        self.assertEqual(layer.p, 0.0)
        for _ in range(4):
            scheduler.step()
        self.assertAlmostEqual(layer.p, 0.1)


class TestLayerDrop(TestCase):
    def layers(self, p):
        return tr.LayerDrop([nn.Linear(3, 3) for _ in range(6)], p=p)

    def test_is_a_module_list(self):
        layers = self.layers(0.5)
        self.assertIsInstance(layers, nn.ModuleList)
        self.assertEqual(len(layers), 6)
        self.assertEqual(len(list(layers.parameters())), 12)
        self.assertIsInstance(layers[2], nn.Linear)

    def test_evaluation_uses_all_layers(self):
        layers = self.layers(0.9).eval()
        self.assertEqual(len(list(layers)), 6)

    def test_training_skips_layers(self):
        self.assertEqual(len(list(self.layers(1.0).train())), 0)
        self.assertEqual(len(list(self.layers(0.0).train())), 6)
        layers = self.layers(0.5).train()
        counts = [len(list(layers)) for _ in range(400)]
        self.assertAlmostEqual(sum(counts) / 400 / 6, 0.5, delta=0.05)
        self.assertGreater(len(set(counts)), 2)

    def test_rate_per_layer(self):
        layers = self.layers([1.0, 0.0, 1.0, 0.0, 1.0, 0.0]).train()
        kept = list(layers)
        self.assertEqual(len(kept), 3)
        self.assertIs(kept[0], layers[1])
        self.assertIs(kept[2], layers[5])
        self.assertClose(layers.keep_probability(), torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]))
        layers.p = [0.5, 0.5]
        with self.assertRaises(ValueError):
            list(layers)

    def test_in_a_forward_pass(self):
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = tr.LayerDrop([nn.Linear(3, 3) for _ in range(4)], p=1.0)

            def forward(self, x):
                for layer in self.layers:
                    x = layer(x)
                return x

        net, x = Net(), torch.randn(2, 3)
        self.assertClose(net.train()(x), x)                         # every layer skipped
        self.assertFalse(torch.allclose(net.eval()(x), x))

    def test_depth_profile(self):
        rates = tr.schedulers.depth_profile(6, 0.5)
        layers = self.layers(rates)
        self.assertEqual(layers.rates(), rates)
        self.assertEqual(layers.rates()[0], 0.0)


class TestLockedDropout(TestCase):
    def test_one_mask_per_sequence(self):
        layer = tr.LockedDropout(0.5).train()
        x = torch.ones(6, 20, 8)
        out = layer(x)
        self.assertClose(out, out[:, :1].expand_as(out))            # the same for every time step
        self.assertTrue(bool(((out == 0) | (out == 2)).all()))
        self.assertFalse(torch.equal(out[0], out[1]))
        self.assertAlmostEqual(float(layer(torch.ones(400, 2, 50)).mean()), 1.0, delta=0.03)

    def test_time_first(self):
        layer = tr.LockedDropout(0.5, batch_first=False).train()
        out = layer(torch.ones(20, 6, 8))
        self.assertClose(out, out[:1].expand_as(out))
        self.assertFalse(torch.equal(out[:, 0], out[:, 1]))

    def test_identity_cases_and_errors(self):
        x = torch.randn(2, 5, 4)
        self.assertIs(tr.LockedDropout(0.5).eval()(x), x)
        self.assertIs(tr.LockedDropout(0.0).train()(x), x)
        self.assertClose(tr.LockedDropout(1.0).train()(x), torch.zeros(2, 5, 4))
        with self.assertRaises(ValueError):
            tr.LockedDropout(0.5).train()(torch.randn(2, 4))
        self.assertClose(tr.LockedDropout(keep=0.7).keep_probability(), 0.7)


class TestDropKey(TestCase):
    def test_masked_keys_get_no_attention(self):
        logits = torch.randn(4, 2, 30, 30)
        masked = tr.drop_key(logits, 0.3)
        low = torch.finfo(logits.dtype).min
        hit = masked == low
        self.assertAlmostEqual(float(hit.float().mean()), 0.3, delta=0.03)
        self.assertClose(masked[~hit], logits[~hit])
        attention = masked.softmax(-1)
        self.assertTrue(bool(torch.isfinite(attention).all()))
        self.assertClose(attention.sum(-1), torch.ones(4, 2, 30), atol=1e-5)
        self.assertEqual(float(attention[hit].max()), 0.0)

    def test_nothing_is_rescaled(self):
        # with every key kept the attention is unchanged; with keys dropped it renormalises over the rest
        logits = torch.zeros(1, 1, 1, 4)
        masked = logits.clone()
        masked[..., 0] = torch.finfo(logits.dtype).min
        self.assertClose(masked.softmax(-1), torch.tensor([0.0, 1 / 3, 1 / 3, 1 / 3]).expand(1, 1, 1, 4), atol=1e-6)

    def test_all_keys_masked_gives_uniform_attention(self):
        attention = tr.drop_key(torch.randn(2, 3, 5), 1.0).softmax(-1)
        self.assertClose(attention, torch.full((2, 3, 5), 0.2), atol=1e-6)

    def test_half_precision_stays_finite(self):
        masked = tr.drop_key(torch.randn(4, 8, 8).half(), 0.5)
        self.assertEqual(masked.dtype, torch.float16)
        self.assertTrue(bool(torch.isfinite(masked).all()))

    def test_identity_cases_and_module(self):
        logits = torch.randn(2, 4, 4)
        self.assertIs(tr.drop_key(logits, 0.3, training=False), logits)
        self.assertIs(tr.drop_key(logits, 0.0), logits)
        with self.assertRaises(ValueError):
            tr.drop_key(logits, 1.5)
        layer = tr.DropKey(0.3)
        self.assertIs(layer.eval()(logits), logits)
        self.assertClose(layer.keep_probability(), 0.7)
        self.assertEqual(tr.DropKey().p, 0.1)
        torch.manual_seed(2)
        got = layer.train()(logits)
        torch.manual_seed(2)
        self.assertClose(got, tr.drop_key(logits, 0.3))


class TestDropHead(TestCase):
    def test_heads_are_dropped_whole_and_rescaled(self):
        x = torch.ones(64, 8, 5, 6)
        out = tr.drop_head(x, 0.5)
        per_head = out.flatten(2)
        self.assertClose(per_head, per_head[:, :, :1].expand_as(per_head))       # a head is one value
        kept = (per_head[:, :, 0] != 0).float().sum(1)
        self.assertTrue(bool((kept >= 1).all()))
        self.assertClose(per_head[:, :, 0].sum(1), torch.full((64,), 8.0), atol=1e-5)   # heads / kept each
        self.assertGreater(len(set(kept.tolist())), 2)                           # a mask per example

    def test_one_head_always_survives(self):
        out = tr.drop_head(torch.ones(200, 4, 3), 1.0)
        kept = (out[:, :, 0] != 0).float().sum(1)
        self.assertTrue(bool((kept == 1).all()))
        self.assertClose(out.sum(1), torch.full((200, 3), 4.0))

    def test_mask_per_batch(self):
        out = tr.drop_head(torch.ones(16, 8, 3), 0.5, per_sample=False)
        self.assertClose(out, out[:1].expand_as(out))

    def test_identity_cases_and_module(self):
        x = torch.randn(2, 4, 3)
        self.assertIs(tr.drop_head(x, 0.5, training=False), x)
        self.assertIs(tr.drop_head(x, 0.0), x)
        with self.assertRaises(ValueError):
            tr.drop_head(x, -0.1)
        with self.assertRaises(ValueError):
            tr.drop_head(torch.randn(4), 0.5)
        layer = tr.DropHead(0.2, per_sample=False)
        self.assertIs(layer.eval()(x), x)
        self.assertClose(layer.keep_probability(), 0.8)
        self.assertIn("per_sample=False", repr(layer))

    def test_v_shaped_schedule(self):
        layer = tr.DropHead(0.2)
        scheduler = tr.RegularizationScheduler(layer, tr.schedulers.VShapeSchedule(0.2, warmup=0.25), 9)
        rates = [layer.p]
        for _ in range(8):
            scheduler.step()
            rates.append(layer.p)
        self.assertAlmostEqual(rates[0], 0.2)
        self.assertAlmostEqual(rates[2], 0.0)
        self.assertAlmostEqual(rates[-1], 0.2)
        self.assertEqual(min(rates), rates[2])


class TestPatchDropout(TestCase):
    def test_keeps_a_subset_of_the_patches(self):
        x = torch.randn(4, 17, 8)                                   # class token + 16 patches
        out = tr.patch_dropout(x, 0.5)
        self.assertEqual(tuple(out.shape), (4, 9, 8))
        self.assertClose(out[:, 0], x[:, 0])                        # the class token stays
        for b in range(4):
            for token in out[b, 1:]:
                match = (x[b, 1:] == token).all(dim=1)
                self.assertEqual(int(match.sum()), 1)
        self.assertFalse(torch.equal(out[0, 1:], x[0, 1:9]))

    def test_number_of_kept_tokens(self):
        x = torch.randn(2, 11, 4)
        self.assertEqual(tr.patch_dropout(x, 0.75).shape[1], 1 + 2)             # int(10 * 0.25)
        self.assertEqual(tr.patch_dropout(x, 0.99).shape[1], 1 + 1)             # at least one patch
        self.assertEqual(tr.patch_dropout(x, 0.5, num_prefix_tokens=0).shape[1], 5)
        self.assertEqual(tr.patch_dropout(x, 0.5, num_prefix_tokens=3).shape[1], 3 + 4)

    def test_ordered(self):
        position = torch.arange(20.0).reshape(1, 20, 1).expand(3, 20, 1)
        out = tr.patch_dropout(position, 0.5, num_prefix_tokens=0, ordered=True)
        self.assertTrue(bool((out[:, 1:, 0] > out[:, :-1, 0]).all()))
        shuffled = tr.patch_dropout(position, 0.5, num_prefix_tokens=0)
        self.assertFalse(bool((shuffled[:, 1:, 0] > shuffled[:, :-1, 0]).all()))

    @unittest.skipIf(timm is None, "timm is not installed")
    def test_same_numbers_as_timm(self):
        x = torch.randn(4, 17, 8)
        reference = timm.layers.PatchDropout(0.5, num_prefix_tokens=1).train()
        torch.manual_seed(4)
        got = tr.patch_dropout(x, 0.5)
        torch.manual_seed(4)
        self.assertClose(got, reference(x))

    def test_identity_cases_and_module(self):
        x = torch.randn(2, 9, 4)
        self.assertIs(tr.patch_dropout(x, 0.5, training=False), x)
        self.assertIs(tr.patch_dropout(x, 0.0), x)
        with self.assertRaises(ValueError):
            tr.patch_dropout(x, 1.0)
        layer = tr.PatchDropout(keep=0.25)
        self.assertIs(layer.eval()(x), x)
        self.assertEqual(layer.train()(x).shape[1], 1 + 2)
        self.assertClose(layer.keep_probability(), 0.25)
        with self.assertRaises(ValueError):
            tr.PatchDropout(1.0)

    def test_an_input_without_tokens_is_named_in_the_error(self):
        flat = torch.randn(4, 8)
        with self.assertRaisesRegex(ValueError, r"\(batch, tokens, \.\.\.\), got \(4, 8\)"):
            tr.patch_dropout(flat, 0.5)
        self.assertIs(tr.patch_dropout(flat, 0.5, training=False), flat)       # nothing is dropped, nothing to check
        images = torch.randn(2, 10, 3, 4)                                       # more than one feature axis is fine
        self.assertEqual(tuple(tr.patch_dropout(images, 0.5, num_prefix_tokens=0).shape), (2, 5, 3, 4))


class TestSelfAttention(TestCase):
    def test_plain_attention(self):
        block = tr.transformer.SelfAttention(16, num_heads=4).eval()
        x = torch.randn(2, 5, 16)
        qkv = block.qkv(x).reshape(2, 5, 3, 4, 4).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attention = ((q @ k.transpose(-2, -1)) * 4 ** -0.5).softmax(-1)
        want = block.proj((attention @ v).transpose(1, 2).reshape(2, 5, 16))
        self.assertClose(block(x), want.detach(), atol=1e-5)
        self.assertClose(block.train()(x), want.detach(), atol=1e-5)       # all rates are zero

    def test_regularizers_act_in_training_only(self):
        block = tr.SelfAttention(16, num_heads=4, attn_drop=0.1, proj_drop=0.1, drop_key=0.2, drop_head=0.3)
        x = torch.randn(2, 5, 16)
        block.train()
        self.assertFalse(torch.allclose(block(x), block(x)))
        block.eval()
        self.assertClose(block(x), block(x))
        self.assertEqual(tuple(block(x).shape), (2, 5, 16))

    def test_projections_can_be_gated(self):
        block = tr.SelfAttention(16, num_heads=4)
        tr.convert(block, tr.FreeGate())
        self.assertEqual([name for name, _ in tr.masked_layers(block)], ["qkv", "proj"])
        block.train()
        block(torch.randn(2, 5, 16)).sum().backward()
        self.assertIsNotNone(block.qkv.mask.logit.grad)
        found = tr.schedulers.find_regularizers(block, tr.DropKey, tr.DropHead)
        self.assertEqual(len(found), 2)

    def test_validation(self):
        with self.assertRaises(ValueError):
            tr.SelfAttention(10, num_heads=4)


if __name__ == "__main__":
    unittest.main()
