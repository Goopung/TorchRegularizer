"""Data-level regularization on batches: Cutout, Hide-and-Seek, mixup, CutMix, Manifold Mixup, Cutoff."""
from __future__ import annotations

import unittest

import torch.nn.functional as F
from _helpers import TestCase, nn, torch, tr

data = tr.data


class TestCutout(TestCase):
    def test_one_square_per_image(self):
        x = torch.ones(64, 3, 20, 20)
        out = data.cutout(x, 6)
        hole = out[:, 0] == 0
        self.assertTrue(torch.equal(hole, out[:, 1] == 0))                  # the same square in every channel
        for image in hole:
            rows, cols = image.any(dim=1), image.any(dim=0)
            self.assertLessEqual(int(rows.sum()), 6)
            self.assertLessEqual(int(cols.sum()), 6)
            self.assertEqual(int(image.sum()), int(rows.sum()) * int(cols.sum()))      # a full rectangle
        self.assertTrue(any(int(image.sum()) < 36 for image in hole))       # some squares leave the image
        self.assertTrue(any(int(image.sum()) == 36 for image in hole))

    def test_inside_keeps_the_whole_square(self):
        out = data.cutout(torch.ones(32, 1, 12, 12), 5, inside=True)
        self.assertTrue(torch.equal((out == 0).flatten(1).sum(dim=1), torch.full((32,), 25)))

    def test_fill_probability_and_modes(self):
        x = torch.zeros(400, 1, 8, 8)
        out = data.cutout(x, 4, fill=2.5, p=0.5, inside=True)
        touched = (out == 2.5).flatten(1).any(dim=1).float().mean().item()
        self.assertAlmostEqual(touched, 0.5, delta=0.1)
        self.assertIs(data.cutout(x, 4, training=False), x)
        self.assertIs(data.cutout(x, 0), x)
        single = data.cutout(torch.ones(3, 10, 10), 4, inside=True)
        self.assertEqual(single.shape, (3, 10, 10))
        self.assertEqual(int((single == 0).sum()), 3 * 16)
        with self.assertRaises(ValueError):
            data.cutout(torch.ones(10, 10), 4)
        with self.assertRaises(ValueError):
            data.cutout(x, -1)

    def test_module(self):
        cut = data.Cutout(4, inside=True)
        x = torch.ones(2, 1, 8, 8)
        self.assertEqual(int((cut(x) == 0).sum()), 32)
        self.assertIs(cut.eval()(x), x)
        self.assertIn("size=4", repr(cut))


class TestHideAndSeek(TestCase):
    def test_patches_of_the_grid_are_hidden_as_units(self):
        x = torch.ones(50, 3, 16, 16)
        out = data.hide_and_seek(x, 4, 0.5)
        hidden = (out == 0).to(torch.float32)
        patches = F.avg_pool2d(hidden, 4)
        self.assertTrue(((patches == 0) | (patches == 1)).all())            # whole patches only
        self.assertTrue(torch.equal(hidden[:, 0], hidden[:, 2]))
        self.assertAlmostEqual(patches.mean().item(), 0.5, delta=0.06)

    def test_fill_per_channel_and_uneven_sizes(self):
        x = torch.ones(8, 3, 10, 7)
        fill = torch.tensor([0.1, 0.2, 0.3])
        out = data.hide_and_seek(x, 4, 1.0, fill=fill)
        self.assertEqual(out.shape, x.shape)
        self.assertClose(out, fill.view(1, 3, 1, 1).expand_as(out))
        self.assertIs(data.hide_and_seek(x, 4, 0.5, training=False), x)
        self.assertIs(data.hide_and_seek(x, 4, 0.0), x)
        self.assertEqual(data.hide_and_seek(torch.ones(3, 8, 8), 4, 0.5).shape, (3, 8, 8))
        with self.assertRaises(ValueError):
            data.hide_and_seek(x, 0)

    def test_module(self):
        hide = data.HideAndSeek(4, 1.0, fill=-1.0)
        x = torch.ones(2, 1, 8, 8)
        self.assertClose(hide(x), -torch.ones_like(x))
        self.assertIs(hide.eval()(x), x)
        self.assertClose(hide.keep_probability(), 0.0)


class TestMixing(TestCase):
    def test_mixup_formula(self):
        x = torch.randn(6, 4)
        index = torch.tensor([1, 2, 3, 4, 5, 0])
        mixed, returned, lam = data.mixup(x, index=index, lam=0.3)
        self.assertClose(mixed, 0.3 * x + 0.7 * x[index])
        self.assertTrue(torch.equal(returned, index))
        self.assertEqual(lam, 0.3)
        mixed, index, lam = data.mixup(x, 1.0)
        self.assertTrue(0.0 <= lam <= 1.0)
        self.assertEqual(sorted(index.tolist()), list(range(6)))
        self.assertClose(mixed, lam * x + (1 - lam) * x[index])
        self.assertEqual(data.sample_lambda(0.0), 1.0)
        with self.assertRaises(ValueError):
            data.mixup(x, lam=1.5)

    def test_lambda_follows_the_beta_law(self):
        draws = torch.tensor([data.sample_lambda(0.4) for _ in range(3000)])
        self.assertAlmostEqual(draws.mean().item(), 0.5, delta=0.03)
        self.assertAlmostEqual(draws.var().item(), 0.25 / (2 * 0.4 + 1), delta=0.02)     # Beta(a, a) variance

    def test_cutmix_replaces_one_box_and_reports_its_area(self):
        x = torch.zeros(4, 2, 16, 12)
        x[2:] = 1.0
        index = torch.tensor([2, 3, 0, 1])
        for _ in range(20):
            mixed, _, lam = data.cutmix(x, index=index, lam=0.6)
            changed = mixed[0, 0] != x[0, 0]
            rows, cols = changed.any(dim=1), changed.any(dim=0)
            self.assertEqual(int(changed.sum()), int(rows.sum()) * int(cols.sum()))      # a rectangle
            self.assertAlmostEqual(lam, 1.0 - int(changed.sum()) / (16 * 12), places=6)
            self.assertTrue(torch.equal(mixed[0], mixed[1]))                 # one box for the whole batch
            self.assertLessEqual(int(rows.sum()), round(16 * 0.4 ** 0.5) + 1)
            self.assertLessEqual(int(cols.sum()), round(12 * 0.4 ** 0.5) + 1)
        mixed, _, lam = data.cutmix(x, index=index, lam=1.0)
        self.assertTrue(torch.equal(mixed, x))
        self.assertEqual(lam, 1.0)
        mixed, _, lam = data.cutmix(x, index=index, lam=0.0)    # a box as large as the image, clipped at the border
        changed = mixed[0, 0] != x[0, 0]
        self.assertGreaterEqual(int(changed.sum()), (16 // 2) * (12 // 2))
        self.assertAlmostEqual(lam, 1.0 - int(changed.sum()) / (16 * 12), places=6)
        with self.assertRaises(ValueError):
            data.cutmix(torch.zeros(4, 8))

    def test_mixed_targets_and_loss_agree_for_cross_entropy(self):
        logits = torch.randn(5, 4)
        targets = torch.tensor([0, 1, 2, 3, 1])
        index = torch.tensor([4, 3, 2, 1, 0])
        soft = data.mixed_targets(targets, index, 0.3, num_classes=4)
        self.assertClose(soft.sum(dim=1), torch.ones(5))
        self.assertClose(soft[0], torch.tensor([0.3, 0.7, 0.0, 0.0]))
        direct = -(soft * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
        self.assertClose(data.mixed_loss(F.cross_entropy, logits, targets, index, 0.3), direct)
        self.assertClose(data.mixed_targets(soft, index, 1.0), soft)
        with self.assertRaises(ValueError):
            data.mixed_targets(targets, index, 0.3)

    def test_modules_do_not_mix_in_evaluation(self):
        x = torch.randn(4, 3, 8, 8)
        for mixer in (data.Mixup(0.4), data.CutMix()):
            with self.subTest(mixer=type(mixer).__name__):
                mixed, index, lam = mixer(x)
                self.assertEqual(mixed.shape, x.shape)
                self.assertEqual(sorted(index.tolist()), [0, 1, 2, 3])
                mixed, index, lam = mixer.eval()(x)
                self.assertIs(mixed, x)
                self.assertEqual(index.tolist(), [0, 1, 2, 3])
                self.assertEqual(lam, 1.0)
        with self.assertRaises(ValueError):
            data.Mixup(-1.0)


class TestManifoldMixup(TestCase):
    def make(self):
        return nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 5), nn.Tanh(), nn.Linear(5, 3))

    def test_the_chosen_layer_is_mixed(self):
        model = self.make()
        x = torch.randn(7, 6)
        mixer = data.ManifoldMixup(model, ["1", "3"], alpha=2.0)
        seen = set()
        for _ in range(60):
            out, index, lam = mixer(x)
            seen.add(mixer.last_layer)
            if mixer.last_layer == 0:
                expected = model(lam * x + (1 - lam) * x[index])
            elif mixer.last_layer == 1:
                h = model[1](model[0](x))
                expected = model[4](model[3](model[2](lam * h + (1 - lam) * h[index])))
            else:
                h = model[3](model[2](model[1](model[0](x))))
                expected = model[4](lam * h + (1 - lam) * h[index])
            self.assertClose(out, expected, atol=1e-5)
        self.assertEqual(seen, {0, 1, 2})
        self.assertEqual(len(model[1]._forward_hooks), 0)                    # the hook is removed again

    def test_without_the_input(self):
        model = self.make()
        mixer = data.ManifoldMixup(model, [model[1]], include_input=False)
        for _ in range(5):
            mixer(torch.randn(4, 6))
            self.assertEqual(mixer.last_layer, 1)
        with self.assertRaises(ValueError):
            data.ManifoldMixup(model, [], include_input=False)

    def test_gradients_and_evaluation(self):
        model = self.make()
        mixer = data.ManifoldMixup(model, ["1"])
        x, y = torch.randn(8, 6), torch.randint(0, 3, (8,))
        out, index, lam = mixer(x)
        mixer.loss(F.cross_entropy, out, y, index, lam).backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))
        mixer.eval()
        out, index, lam = mixer(x)
        self.assertClose(out, model(x))
        self.assertEqual((index.tolist(), lam, mixer.last_layer), (list(range(8)), 1.0, None))
        self.assertEqual(len(list(mixer.parameters())), len(list(model.parameters())))

    def test_a_failing_model_does_not_leave_the_hook(self):
        class Bad(nn.Module):
            def __init__(self):
                super().__init__()
                self.first = nn.Linear(3, 3)

            def forward(self, x):
                self.first(x)
                raise RuntimeError("boom")

        model = Bad()
        mixer = data.ManifoldMixup(model, ["first"], include_input=False)
        with self.assertRaises(RuntimeError):
            mixer(torch.randn(2, 3))
        self.assertEqual(len(model.first._forward_hooks), 0)


class TestCutoff(TestCase):
    def test_token_cutoff_erases_whole_tokens(self):
        embeddings = torch.randn(4, 20, 16) + 5.0
        mask = torch.ones(4, 20, dtype=torch.bool)
        mask[1, 10:] = False
        out, dropped = data.token_cutoff(embeddings, 0.15, mask=mask, return_mask=True)
        self.assertEqual(dropped.shape, (4, 20, 1))
        self.assertEqual(dropped.squeeze(-1).sum(dim=1).tolist(), [3, 1, 3, 3])          # floor(0.15 * length)
        self.assertFalse(bool(dropped[1, 10:].any()))                        # never a padding position
        self.assertTrue(torch.equal(out == 0, dropped.expand_as(out)))

    def test_span_cutoff_erases_one_contiguous_span(self):
        embeddings = torch.randn(64, 20, 4) + 5.0
        out, dropped = data.span_cutoff(embeddings, 0.2, return_mask=True)
        rows = dropped.squeeze(-1)
        self.assertTrue(torch.equal(rows.sum(dim=1), torch.full((64,), 4)))
        starts = []
        for row in rows:
            position = row.nonzero().flatten()
            self.assertEqual(int(position[-1] - position[0]), 3)
            starts.append(int(position[0]))
        self.assertGreater(len(set(starts)), 5)
        self.assertLessEqual(max(starts), 16)

    def test_feature_cutoff_erases_dimensions_for_all_tokens(self):
        embeddings = torch.randn(8, 5, 16) + 5.0
        out, dropped = data.feature_cutoff(embeddings, 0.25, return_mask=True)
        self.assertEqual(dropped.shape, (8, 1, 16))
        self.assertTrue(torch.equal(dropped.squeeze(1).sum(dim=1), torch.full((8,), 4)))
        self.assertTrue(torch.equal(out == 0, dropped.expand_as(out)))
        self.assertFalse(torch.equal(dropped[0], dropped[1]) and torch.equal(dropped[1], dropped[2]))

    def test_identity_cases_and_module(self):
        embeddings = torch.randn(3, 9, 8)
        for function in (data.token_cutoff, data.feature_cutoff, data.span_cutoff):
            self.assertTrue(torch.equal(function(embeddings, 0.3, training=False), embeddings))
            self.assertTrue(torch.equal(function(embeddings, 0.0), embeddings))
            with self.assertRaises(ValueError):
                function(torch.randn(3, 9), 0.3)
        for kind, ratio in (("token", 0.15), ("feature", 0.2), ("span", 0.1)):
            cut = data.Cutoff(kind)
            self.assertEqual(cut.ratio, ratio)
            self.assertEqual(cut(embeddings).shape, embeddings.shape)
            self.assertTrue(torch.equal(cut.eval()(embeddings), embeddings))
        out, dropped = data.Cutoff("span", 0.5)(embeddings, return_mask=True)
        self.assertEqual(int(dropped.sum()), 3 * 4)
        with self.assertRaises(ValueError):
            data.Cutoff("word")

    def test_gradient_flows_through_the_kept_entries(self):
        embeddings = torch.randn(2, 10, 4, requires_grad=True)
        out, dropped = data.token_cutoff(embeddings, 0.3, return_mask=True)
        out.sum().backward()
        self.assertClose(embeddings.grad, (~dropped).expand_as(embeddings).to(torch.float32))

    def test_cards(self):
        self.assertEqual(tr.available("data"), ["cutmix", "cutoff", "cutout", "hide_and_seek", "manifold_mixup",
                                                "mixup"])


if __name__ == "__main__":
    unittest.main()
