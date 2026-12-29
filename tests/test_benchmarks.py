"""Tests for benchmark reporting helpers in ``scripts/run_benchmarks.py``."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_benchmarks import (  # noqa: E402
    _aggregate_runs,
    _build_compute,
    _build_reliability,
    _optimizer_steps_per_seed,
    _write_markdown,
)


def _synthetic_inputs() -> tuple[dict, dict, dict]:
    rng = np.random.default_rng(1)
    seeds = list(range(10))
    baselines = {}
    for key, centre in (
        ("random", -4.6),
        ("greedy", 10.5),
        ("reservation_greedy", 14.0),
    ):
        episodes = [float(centre + v) for v in rng.normal(0.0, 0.5, 20)]
        baselines[key] = {
            "return_mean": float(np.mean(episodes)),
            "return_std": float(np.std(episodes)),
            "delivered_fraction_mean": 1.0,
            "delivered_fraction_std": 0.0,
            "success_mean": 1.0,
            "success_std": 0.0,
            "steps_mean": 50.0,
            "steps_std": 1.0,
            "blocked_moves_mean": 0.0,
            "blocked_moves_std": 0.0,
            "invalid_actions_mean": 0.0,
            "invalid_actions_std": 0.0,
            "redundant_shop_visits_mean": 0.0,
            "redundant_shop_visits_std": 0.0,
            "delivery_imbalance_mean": 0.0,
            "delivery_imbalance_std": 0.0,
            "episode_returns": episodes,
        }

    algorithms = {}
    for idx, algo in enumerate(("mappo", "ippo", "qmix", "vdn")):
        runs = []
        for seed in seeds:
            final = 12.0 + 0.25 * idx + 0.05 * seed
            history = [
                {
                    "update": update,
                    "return_mean": min(final, 1.0 + final * update / 1500.0),
                    "delivered_fraction_mean": 1.0,
                    "steps_mean": 50.0,
                }
                for update in range(100, 1501, 100)
            ]
            runs.append(
                {
                    "seed": seed,
                    "eval": {
                        "return_mean": final,
                        "return_std": 0.1,
                        "delivered_fraction_mean": 1.0,
                        "delivered_fraction_std": 0.0,
                        "success_mean": 1.0,
                        "success_std": 0.0,
                        "steps_mean": 50.0,
                        "steps_std": 1.0,
                        "blocked_moves_mean": 1.0,
                        "blocked_moves_std": 0.0,
                        "invalid_actions_mean": 0.0,
                        "invalid_actions_std": 0.0,
                        "redundant_shop_visits_mean": 0.0,
                        "redundant_shop_visits_std": 0.0,
                        "delivery_imbalance_mean": 1.0,
                        "delivery_imbalance_std": 0.0,
                    },
                    "checkpoint": "unused.pt",
                    "config": {
                        "rollout_steps": 256,
                        "ppo_epochs": 4,
                        "minibatch_size": 256,
                        "num_agents": 3,
                        "share_actor": False,
                        "centralized_critic": algo == "mappo",
                    },
                    "wall_time_sec": 300.0 + 10.0 * idx,
                    "grad_steps": 95_500 if algo in ("qmix", "vdn") else None,
                    "episode_returns": [1.0, 2.0],
                    "eval_history": history,
                }
            )
        algorithms[algo] = {"runs": runs, "aggregate": _aggregate_runs(runs)}

    protocol = {
        "updates": 1500,
        "rollout_steps": 256,
        "env_steps": 384_000,
        "seeds": seeds,
        "eval_episodes": 20,
        "eval_seed_base": 1000,
        "train_eval_every": 100,
        "train_eval_episodes": 20,
        "hidden": 128,
        "device": "cpu",
        "algorithms": list(algorithms),
        "confidence": 0.95,
        "ci_method": "two-sided Student-t",
        "bootstrap": {"n_boot": 200, "confidence": 0.95, "rng_seed": 0},
    }
    return baselines, algorithms, protocol


class OptimizerStepTests(unittest.TestCase):
    def test_derived_ppo_optimizer_steps(self) -> None:
        mappo = {
            "rollout_steps": 256,
            "ppo_epochs": 4,
            "minibatch_size": 256,
            "num_agents": 3,
            "share_actor": False,
            "centralized_critic": True,
        }
        ippo = dict(mappo, centralized_critic=False)
        # MAPPO: 12 actor steps + 4 critic steps per update -> 16 * 1500.
        self.assertEqual(_optimizer_steps_per_seed(mappo, 1500), 24_000)
        # IPPO: 12 actor steps + 12 critic steps per update -> 24 * 1500.
        self.assertEqual(_optimizer_steps_per_seed(ippo, 1500), 36_000)
        shared = dict(mappo, share_actor=True, minibatch_size=768)
        # Actor batches the 768 agent-observations together: 4 steps/update.
        self.assertEqual(_optimizer_steps_per_seed(shared, 10), (4 + 4) * 10)
        self.assertIsNone(_optimizer_steps_per_seed({}, 1500))


class ReportingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.baselines, self.algorithms, self.protocol = _synthetic_inputs()
        self.reliability = _build_reliability(
            self.baselines, self.algorithms, n_boot=200, seed=0
        )
        self.compute = _build_compute(
            self.algorithms, self.protocol, n_boot=200, seed=0
        )
        self.results = {
            "protocol": self.protocol,
            "baselines": self.baselines,
            "algorithms": self.algorithms,
            "reliability": self.reliability,
            "compute": self.compute,
        }

    def test_reliability_summaries_and_pairwise(self) -> None:
        summaries = self.reliability["summaries"]
        self.assertEqual(summaries["mappo"]["n"], 10)
        self.assertEqual(summaries["greedy"]["n"], 20)
        self.assertAlmostEqual(summaries["mappo"]["mean"], 12.0 + 0.05 * 4.5)
        self.assertGreater(summaries["ippo"]["iqm"], summaries["mappo"]["iqm"])
        self.assertGreater(summaries["qmix"]["iqm"], summaries["ippo"]["iqm"])
        matrix = self.reliability["pairwise_learned"]["prob_improvement"]
        for algo in self.algorithms:
            self.assertAlmostEqual(matrix[algo][algo], 0.5)
        for a in self.algorithms:
            for b in self.algorithms:
                self.assertAlmostEqual(matrix[a][b] + matrix[b][a], 1.0)
        contrasts = self.reliability["pairwise_learned"]["contrasts"]
        self.assertEqual(len(contrasts), 6)
        for contrast in contrasts:
            self.assertEqual(len(contrast["mean_diff_ci95"]), 2)
            self.assertLessEqual(
                contrast["mean_diff_ci95"][0], contrast["mean_diff_ci95"][1]
            )

    def test_compute_block(self) -> None:
        mappo = self.compute["learned"]["mappo"]
        self.assertEqual(mappo["env_steps_per_seed"], 384_000)
        self.assertEqual(mappo["total_env_steps"], 3_840_000)
        self.assertEqual(mappo["optimizer_steps_per_seed"]["value"], 24_000)
        self.assertAlmostEqual(mappo["wall_time_sec"]["mean"], 300.0)
        self.assertAlmostEqual(mappo["env_steps_per_sec"]["mean"], 1280.0)
        qmix = self.compute["learned"]["qmix"]
        self.assertEqual(qmix["optimizer_steps_per_seed"]["value"], 95_500)
        rows = {r["threshold"]: r for r in mappo["thresholds"]}
        self.assertEqual(set(rows), {10.0, 11.0, 12.0})
        row = rows[10.0]
        self.assertEqual(row["reached_seeds"], 10)
        self.assertEqual(row["total_seeds"], 10)
        # With final returns 12.0..12.45 and a linear ramp, threshold 10 is
        # first reached at update 1200 for 6 of 10 seeds and 1100 for 4 seeds.
        self.assertEqual(row["median_update"], 1200.0)
        self.assertEqual(row["median_env_steps"], 1200 * 256.0)
        self.assertAlmostEqual(row["median_est_wall_sec"], 300.0 * 1200 / 1500)

    def test_markdown_contains_reliability_and_compute_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "RESULTS.md"
            _write_markdown(self.results, path)
            text = path.read_text(encoding="utf-8")
        for heading in (
            "## Reliability and bootstrap statistics",
            "### Pairwise comparisons (learned policies, seed-level eval returns)",
            "## Compute-matched comparison",
            "### Sample efficiency: steps to reach an eval return threshold",
            "## Coordination metrics",
            "## Per-seed learned policy evaluation",
            "python_reliability.png",
        ):
            self.assertIn(heading, text)
        self.assertNotIn("nan", text)


if __name__ == "__main__":
    unittest.main()
