"""Schedules over training time, profiles over depth, and the scheduler that applies them."""
from __future__ import annotations

import math
import unittest

from _helpers import TestCase, mlp, nn, torch, tr
from torchregularizer import schedulers as S


class TestTimeSchedules(TestCase):
    def test_constant(self):
        self.assertEqual(S.ConstantSchedule(0.3).values(4), [0.3] * 4)

    def test_linear(self):
        values = S.LinearSchedule(0.0, 0.4).values(5)
        self.assertClose(values, [0.0, 0.1, 0.2, 0.3, 0.4], atol=1e-12)
        self.assertEqual(S.LinearSchedule(0.5, 0.1).values(1), [0.5])
        self.assertAlmostEqual(S.LinearSchedule(1.0, 0.0).value(99, 10), 0.0)        # clamped past the end

    def test_cosine(self):
        schedule = S.CosineSchedule(0.4, 0.0)
        values = schedule.values(5)
        self.assertAlmostEqual(values[0], 0.4)
        self.assertAlmostEqual(values[2], 0.2)
        self.assertAlmostEqual(values[4], 0.0)
        self.assertGreater(values[1], 0.3)                          # slow start of the half cosine
        self.assertTrue(all(a >= b for a, b in zip(values, values[1:])))

    def test_piecewise(self):
        # the schedule of Guided Dropout (DR) in its paper, over 200 epochs
        schedule = S.PiecewiseSchedule([0, 0.2, 0.15, 0.1], [40, 60, 50, 50])
        values = schedule.values(200)
        self.assertEqual(values, [0.0] * 40 + [0.2] * 60 + [0.15] * 50 + [0.1] * 50)
        self.assertEqual(S.PiecewiseSchedule([0.0, 0.2], [1, 1]).values(8), [0.0] * 4 + [0.2] * 4)
        for bad in (([0.1], [1, 2]), ([], []), ([0.1, 0.2], [1, 0])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                S.PiecewiseSchedule(*bad)

    def test_early(self):
        self.assertEqual(S.EarlySchedule(0.1, cutoff=0.5, shape="constant").values(8), [0.1] * 4 + [0.0] * 4)
        linear = S.EarlySchedule(0.3, cutoff=4).values(8)
        self.assertClose(linear, [0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0], atol=1e-12)
        cosine = S.EarlySchedule(0.3, cutoff=5, shape="cosine").values(8)
        self.assertAlmostEqual(cosine[0], 0.3)
        self.assertAlmostEqual(cosine[2], 0.15)
        self.assertAlmostEqual(cosine[4], 0.0)
        self.assertEqual(cosine[5:], [0.0] * 3)
        self.assertEqual(S.EarlySchedule(0.3, cutoff=0.0).values(4), [0.0] * 4)
        self.assertEqual(S.EarlySchedule(0.3, cutoff=1).values(3), [0.3, 0.0, 0.0])
        self.assertIs(S.EarlyDropoutSchedule, S.EarlySchedule)
        with self.assertRaises(ValueError):
            S.EarlySchedule(0.1, shape="step")

    def test_late(self):
        self.assertEqual(S.LateSchedule(0.1, cutoff=0.25).values(8), [0.0] * 2 + [0.1] * 6)
        self.assertEqual(S.LateSchedule(0.1, cutoff=3).values(5), [0.0] * 3 + [0.1] * 2)
        self.assertIs(S.LateDropoutSchedule, S.LateSchedule)

    def test_cutoff_units(self):
        self.assertEqual(S.EarlySchedule(0.1, cutoff=1.0, shape="constant").values(4), [0.1] * 4)   # the fraction 1.0
        self.assertEqual(S.EarlySchedule(0.1, cutoff=1, shape="constant").values(4), [0.1, 0, 0, 0])   # one step
        self.assertEqual(S.EarlySchedule(0.1, cutoff=99, shape="constant").values(4), [0.1] * 4)
        for bad in (1.5, -0.1, -1, True):
            with self.subTest(bad=bad), self.assertRaises((ValueError, TypeError)):
                S.EarlySchedule(0.1, cutoff=bad).value(0, 10)

    def test_curriculum(self):
        schedule = S.CurriculumSchedule(0.5)
        self.assertEqual(schedule.value(0, 100), 0.0)
        self.assertAlmostEqual(schedule.value(50, 100), 0.5 * (1 - math.exp(-5)))
        values = schedule.values(100)
        self.assertTrue(all(a <= b for a, b in zip(values, values[1:])))
        self.assertAlmostEqual(values[-1], 0.5, delta=1e-4)
        # in terms of the retain probability: theta(t) = (1 - theta) exp(-gamma t) + theta
        theta = 0.5
        self.assertAlmostEqual(1 - schedule.value(30, 100), (1 - theta) * math.exp(-10 * 30 / 100) + theta)
        with self.assertRaises(ValueError):
            S.CurriculumSchedule(0.5, gamma=0.0)

    def test_v_shape(self):
        values = S.VShapeSchedule(0.2, warmup=0.25).values(9)
        self.assertClose(values, [0.2, 0.1, 0.0, 0.2 / 6, 0.4 / 6, 0.6 / 6, 0.8 / 6, 1.0 / 6, 0.2], atol=1e-12)
        other = S.VShapeSchedule(0.2, end=0.4, warmup=2).values(5)
        self.assertClose(other, [0.2, 0.1, 0.0, 0.2, 0.4], atol=1e-12)
        self.assertEqual(S.VShapeSchedule(0.2, warmup=0).values(3), [0.0, 0.1, 0.2])

    def test_repr(self):
        self.assertIn("LinearSchedule(start=0.0, end=0.5)", repr(S.LinearSchedule(0, 0.5)))


class TestDepthProfiles(TestCase):
    def test_constant(self):
        self.assertEqual(S.depth_profile(3, 0.2, "constant"), [0.2, 0.2, 0.2])

    def test_increasing(self):
        self.assertClose(S.depth_profile(5, 0.4), [0.0, 0.1, 0.2, 0.3, 0.4], atol=1e-12)
        # the indexing of Huang et al.: rate * l / L for l = 1..L
        self.assertClose(S.depth_profile(4, 0.4, first_zero=False), [0.1, 0.2, 0.3, 0.4], atol=1e-12)
        self.assertClose(S.depth_profile(3, 0.4, end=0.2), [0.2, 0.3, 0.4], atol=1e-12)
        self.assertEqual(S.depth_profile(1, 0.4), [0.4])

    def test_decreasing(self):
        self.assertClose(S.depth_profile(5, 0.4, "decreasing"), [0.4, 0.3, 0.2, 0.1, 0.0], atol=1e-12)
        self.assertClose(S.depth_profile(3, 0.3, "decreasing", end=0.1), [0.3, 0.2, 0.1], atol=1e-12)
        self.assertEqual(S.depth_profile(1, 0.4, "decreasing"), [0.4])

    def test_alternating(self):
        self.assertEqual(S.depth_profile(5, 0.2, "alternating"), [0.0, 0.2, 0.0, 0.2, 0.0])

    def test_errors(self):
        with self.assertRaises(ValueError):
            S.depth_profile(0, 0.2)
        with self.assertRaises(ValueError):
            S.depth_profile(3, 0.2, "random")

    def test_front_loaded(self):
        self.assertEqual(S.front_loaded_profile(6, 0.1, 0.25), [0.25, 0.25, 0.1, 0.0, 0.0, 0.0])
        self.assertEqual(S.front_loaded_profile(4, 0.25, 0.5), [0.5, 0.5, 0.0, 0.0])
        self.assertEqual(S.front_loaded_profile(4, 0.5, 0.5), [0.5] * 4)
        self.assertEqual(S.front_loaded_profile(4, 0.0, 0.5), [0.0] * 4)
        self.assertEqual(S.front_loaded_profile(3, 0.0, 0.0), [0.0] * 3)
        self.assertEqual(S.front_loaded_profile(1, 0.2, 0.5), [0.2])

    def test_front_loaded_keeps_the_mean(self):
        for layers in (1, 2, 5, 12, 24):
            for mean, top in ((0.1, 0.5), (0.07, 0.3), (0.2, 0.2), (0.33, 0.9), (0.05, 1.0)):
                profile = S.front_loaded_profile(layers, mean, top)
                self.assertEqual(len(profile), layers)
                self.assertAlmostEqual(sum(profile) / layers, mean, places=9)
                self.assertLessEqual(max(profile), top + 1e-12)
                self.assertEqual(profile, sorted(profile, reverse=True))        # a step, largest rates first
                self.assertLessEqual(sum(1 for v in profile if 0 < v < top), 1)  # at most one boundary layer

    def test_front_loaded_errors(self):
        for bad in ((0, 0.1, 0.5), (4, 0.6, 0.5), (4, -0.1, 0.5), (4, 0.1, 1.5)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                S.front_loaded_profile(*bad)


class TestScheduler(TestCase):
    def test_drives_a_rate(self):
        layer = tr.Dropout(0.5)
        scheduler = S.RegularizationScheduler(layer, S.LinearSchedule(0.0, 0.4), total_steps=5)
        self.assertEqual(layer.p, 0.0)                              # written at construction
        seen = [layer.p]
        for _ in range(4):
            scheduler.step()
            seen.append(layer.p)
        self.assertClose(seen, [0.0, 0.1, 0.2, 0.3, 0.4], atol=1e-12)
        scheduler.step()
        self.assertAlmostEqual(layer.p, 0.4)                        # stays at the last value
        self.assertAlmostEqual(scheduler.value(), 0.4)

    def test_rate_takes_effect(self):
        layer = tr.Dropout(0.0).train()
        scheduler = S.RegularizationScheduler(layer, S.LateSchedule(1.0, cutoff=1), total_steps=2)
        x = torch.ones(4, 4)
        self.assertClose(layer(x), x)
        scheduler.step()
        self.assertClose(layer(x), torch.zeros(4, 4))

    def test_depth_profile_times_time_schedule(self):
        model = nn.Sequential(*[tr.DropPath() for _ in range(4)])
        paths = S.find_regularizers(model, tr.DropPath)
        self.assertEqual(len(paths), 4)
        self.assertIs(paths[0], model[0])
        scheduler = S.RegularizationScheduler(paths, S.EarlySchedule(1.0, cutoff=3), total_steps=6,
                                              scale=S.depth_profile(4, 0.3))
        self.assertClose([p.p for p in paths], [0.0, 0.1, 0.2, 0.3], atol=1e-12)
        self.assertClose(scheduler.current(), [0.0, 0.1, 0.2, 0.3], atol=1e-12)
        scheduler.step()
        self.assertClose([p.p for p in paths], [0.0, 0.05, 0.1, 0.15], atol=1e-12)
        scheduler.step()
        scheduler.step()
        self.assertEqual([p.p for p in paths], [0.0] * 4)

    def test_other_attributes(self):
        model = tr.convert(mlp(), tr.TargetedDropout(0.1, 0.5))
        gates = S.find_regularizers(model, tr.TargetedDropout, attribute="gamma")
        self.assertEqual(len(gates), 2)
        scheduler = S.RegularizationScheduler(gates, S.LinearSchedule(0.1, 0.9), total_steps=3, attribute="gamma")
        before = tr.analysis.mean_keep(model)
        scheduler.step()
        scheduler.step()
        self.assertEqual([g.gamma for g in gates], [0.9, 0.9])
        self.assertLess(tr.analysis.mean_keep(model), before)

    def test_dropconnect_rate(self):
        model = tr.convert(mlp(), tr.DropConnect(0.0))
        gates = S.find_regularizers(model, tr.DropConnect)
        scheduler = S.RegularizationScheduler(gates, S.CurriculumSchedule(0.5), total_steps=100)
        self.assertEqual(tr.analysis.mean_keep(model), 1.0)
        for _ in range(99):
            scheduler.step()
        self.assertAlmostEqual(tr.analysis.mean_keep(model), 0.5, delta=1e-3)

    def test_state_dict(self):
        layer = tr.Dropout(0.0)
        scheduler = S.RegularizationScheduler(layer, S.LinearSchedule(0.0, 0.4), total_steps=5)
        for _ in range(3):
            scheduler.step()
        state = scheduler.state_dict()
        other_layer = tr.Dropout(0.0)
        other = S.RegularizationScheduler(other_layer, S.LinearSchedule(0.0, 0.4), total_steps=5)
        other.load_state_dict(state)
        self.assertAlmostEqual(other_layer.p, 0.3)
        self.assertEqual(other.last_step, 3)

    def test_errors(self):
        layer = tr.Dropout(0.1)
        with self.assertRaises(ValueError):
            S.RegularizationScheduler([], S.ConstantSchedule(0.1), 5)
        with self.assertRaises(ValueError):
            S.RegularizationScheduler(layer, S.ConstantSchedule(0.1), 0)
        with self.assertRaises(AttributeError):
            S.RegularizationScheduler(layer, S.ConstantSchedule(0.1), 5, attribute="tau")
        with self.assertRaises(ValueError):
            S.RegularizationScheduler(layer, S.ConstantSchedule(0.1), 5, scale=[1.0, 2.0])
        with self.assertRaises(ValueError):
            S.find_regularizers(nn.Linear(2, 2))
        with self.assertRaises(NotImplementedError):
            S.Schedule().value(0, 1)

    def test_top_level_name(self):
        self.assertIs(tr.RegularizationScheduler, S.RegularizationScheduler)


if __name__ == "__main__":
    unittest.main()
