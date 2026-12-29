"""Tests for the robust evaluation statistics helpers."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coopcity.stats import (  # noqa: E402
    bootstrap_ci,
    bootstrap_diff_ci,
    iqm,
    performance_profile,
    prob_of_improvement,
    steps_to_threshold,
    summarize,
)


class IqmTests(unittest.TestCase):
    def test_iqm_central_half(self) -> None:
        # q25=2.25, q75=6.75, so the middle values are 3, 4, 5, 6.
        self.assertAlmostEqual(iqm(range(10)), 4.5)

    def test_iqm_robust_to_extreme_outlier(self) -> None:
        values = [1.0] * 9 + [1000.0]
        self.assertAlmostEqual(iqm(values), 1.0)
        self.assertGreater(np.mean(values), 100.0)

    def test_iqm_constant_values_and_small_samples(self) -> None:
        self.assertAlmostEqual(iqm([2.5] * 10), 2.5)
        self.assertTrue(math.isnan(iqm([1.0, 2.0, 3.0])))
        self.assertTrue(math.isnan(iqm([])))

    def test_iqm_ignores_non_finite_values(self) -> None:
        self.assertAlmostEqual(
            iqm([1.0, 2.0, 3.0, 4.0, float("nan"), float("inf")]), 2.5
        )


class BootstrapTests(unittest.TestCase):
    def test_bootstrap_ci_is_deterministic_and_ordered(self) -> None:
        values = [12.1, 12.4, 12.6, 12.9, 13.2, 14.1]
        first = bootstrap_ci(values, stat="mean", n_boot=2000, seed=7)
        second = bootstrap_ci(values, stat="mean", n_boot=2000, seed=7)
        self.assertEqual(first, second)
        self.assertLessEqual(first[0], first[1])
        lo, hi = first
        # The percentile bootstrap interval should bracket the sample mean
        # for a roughly symmetric sample like this one.
        self.assertLessEqual(lo, np.mean(values))
        self.assertGreaterEqual(hi, np.mean(values))

    def test_bootstrap_ci_iqm_and_constant_values(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        lo, hi = bootstrap_ci(values, stat="iqm", n_boot=1000, seed=3)
        self.assertLessEqual(lo, iqm(values))
        self.assertGreaterEqual(hi, iqm(values))
        self.assertEqual(bootstrap_ci([5.0] * 6, "mean", n_boot=200), (5.0, 5.0))

    def test_bootstrap_ci_validation(self) -> None:
        with self.assertRaises(ValueError):
            bootstrap_ci([1.0, 2.0], stat="median")
        with self.assertRaises(ValueError):
            bootstrap_ci([1.0, 2.0], confidence=1.0)
        with self.assertRaises(ValueError):
            bootstrap_ci([1.0, 2.0], n_boot=0)
        lo, hi = bootstrap_ci([], n_boot=10)
        self.assertTrue(math.isnan(lo) and math.isnan(hi))

    def test_bootstrap_diff_ci(self) -> None:
        a = [12.0, 12.2, 12.4, 12.6, 12.8, 13.0]
        b = [11.0, 11.2, 11.4, 11.6, 11.8, 12.0]
        diff, lo, hi = bootstrap_diff_ci(a, b, stat="mean", n_boot=2000, seed=0)
        self.assertAlmostEqual(diff, 1.0)
        self.assertLessEqual(lo, diff)
        self.assertGreaterEqual(hi, diff)
        self.assertGreater(lo, 0.0)

        iqm_diff, iqm_lo, iqm_hi = bootstrap_diff_ci(
            a, b, stat="iqm", n_boot=1000, seed=0
        )
        self.assertLessEqual(iqm_lo, iqm_diff)
        self.assertGreaterEqual(iqm_hi, iqm_diff)

        nan = bootstrap_diff_ci([], b, n_boot=10)
        self.assertTrue(all(math.isnan(v) for v in nan))
        with self.assertRaises(ValueError):
            bootstrap_diff_ci(a, b, stat="median", n_boot=10)

    def test_prob_of_improvement(self) -> None:
        self.assertAlmostEqual(prob_of_improvement([1, 2, 3], [1, 2, 3]), 0.5)
        self.assertAlmostEqual(prob_of_improvement([4, 5, 6], [1, 2, 3]), 1.0)
        self.assertAlmostEqual(prob_of_improvement([1, 2, 3], [4, 5, 6]), 0.0)
        a = [10, 11, 12, 15]
        b = [9, 12, 13, 14]
        self.assertAlmostEqual(
            prob_of_improvement(a, b) + prob_of_improvement(b, a), 1.0
        )
        self.assertTrue(math.isnan(prob_of_improvement([], b)))


class ProfileAndSummaryTests(unittest.TestCase):
    def test_performance_profile(self) -> None:
        profile = performance_profile([1.0, 2.0, 3.0, 4.0], [0.0, 2.0, 4.0, 5.0])
        np.testing.assert_allclose(profile, [1.0, 0.75, 0.25, 0.0])
        empty = performance_profile([], [0.0, 1.0])
        self.assertTrue(np.all(np.isnan(empty)))

    def test_steps_to_threshold(self) -> None:
        history = [
            {"update": 100, "return_mean": 1.0, "success_mean": 0.0},
            {"update": 200, "return_mean": 5.0, "success_mean": 0.4},
            {"update": 300, "return_mean": 9.0, "success_mean": 1.0},
        ]
        self.assertEqual(steps_to_threshold(history, 5.0), 200)
        self.assertEqual(steps_to_threshold(history, 9.0), 300)
        self.assertIsNone(steps_to_threshold(history, 9.5))
        self.assertEqual(steps_to_threshold(history, 0.9, key="success_mean"), 300)
        self.assertIsNone(steps_to_threshold([], 1.0))

    def test_summarize(self) -> None:
        values = [1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 20.0]
        summary = summarize(values, n_boot=1000, seed=0)
        self.assertEqual(summary["n"], 10)
        self.assertAlmostEqual(summary["mean"], float(np.mean(values)))
        self.assertAlmostEqual(summary["std"], float(np.std(values)))
        self.assertAlmostEqual(summary["median"], 4.5)
        self.assertAlmostEqual(summary["q25"], float(np.quantile(values, 0.25)))
        self.assertAlmostEqual(summary["q75"], float(np.quantile(values, 0.75)))
        self.assertAlmostEqual(summary["iqr"], summary["q75"] - summary["q25"])
        self.assertAlmostEqual(summary["iqm"], iqm(values))
        self.assertEqual(summary["min"], 1.0)
        self.assertEqual(summary["max"], 20.0)
        for key in ("mean_ci95_lo", "mean_ci95_hi", "iqm_ci95_lo", "iqm_ci95_hi"):
            self.assertTrue(math.isfinite(summary[key]))
        self.assertLessEqual(summary["mean_ci95_lo"], summary["mean"])
        self.assertGreaterEqual(summary["mean_ci95_hi"], summary["mean"])
        self.assertEqual(summary, summarize(values, n_boot=1000, seed=0))

    def test_summarize_single_value_and_empty(self) -> None:
        summary = summarize([3.0], n_boot=100, seed=0)
        self.assertEqual(summary["mean"], 3.0)
        self.assertEqual(summary["std"], 0.0)
        self.assertEqual(summary["iqm_ci95_lo"], 3.0)
        with self.assertRaises(ValueError):
            summarize([], n_boot=100)


class EpisodeRecordTests(unittest.TestCase):
    def test_evaluate_policy_episodes_matches_aggregate(self) -> None:
        from coopcity import CityConfig, CoopCityEnv, greedy_action
        from coopcity.train import (
            _aggregate,
            evaluate_policy,
            evaluate_policy_episodes,
        )

        env = CoopCityEnv(CityConfig(seed=1000))
        records = evaluate_policy_episodes(greedy_action, env, 3, seed_base=1000)
        self.assertEqual(len(records), 3)
        self.assertIn("return", records[0])
        self.assertIn("delivery_imbalance", records[0])
        aggregate = _aggregate(records)
        direct = evaluate_policy(greedy_action, env, 3, seed_base=1000)
        for key, value in aggregate.items():
            self.assertAlmostEqual(direct[key], value)


if __name__ == "__main__":
    unittest.main()
