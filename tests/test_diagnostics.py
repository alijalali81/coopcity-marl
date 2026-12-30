"""Tests for coordination diagnostics 2.0 and analyze_runs helper paths."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coopcity import (  # noqa: E402
    CityConfig,
    CoopCityEnv,
    greedy_action,
    reservation_greedy_action,
)
from coopcity.diagnostics import (  # noqa: E402
    EPISODE_METRIC_KEYS,
    evaluate_diagnostics,
    gini,
    rollout_episode,
)
from scripts.analyze_runs import (  # noqa: E402
    _plot_diagnostics,
    _write_diagnostics_markdown,
    collect_diagnostics,
)


class TestDiagnosticsRollout(unittest.TestCase):
    def make_env(self) -> CoopCityEnv:
        return CoopCityEnv(CityConfig(seed=1000))

    def test_gini(self) -> None:
        self.assertEqual(gini([]), 0.0)
        self.assertEqual(gini([0, 0, 0]), 0.0)
        self.assertAlmostEqual(gini([5, 5]), 0.0)
        self.assertAlmostEqual(gini([10, 0]), 0.5)
        self.assertAlmostEqual(gini([1, 2, 3]), 2.0 / 9.0)
        # Gini is scale invariant and order invariant.
        self.assertAlmostEqual(gini([2, 4, 6]), gini([1, 2, 3]))
        self.assertAlmostEqual(gini([3, 1, 2]), gini([1, 2, 3]))

    def test_idle_policy_flags_stall_frozen_and_deadlock(self) -> None:
        env = self.make_env()
        rollout = rollout_episode(
            env, lambda obs, state: np.zeros(env.num_agents, dtype=np.int64),
            seed=1000, deadlock_window=5,
        )
        summary = rollout["summary"]
        self.assertFalse(summary["success"])
        self.assertEqual(summary["steps"], env.cfg.max_steps)
        self.assertEqual(summary["delivered"], 0)
        self.assertEqual(summary["end_cargo"], 0)
        self.assertTrue(summary["stalled"])
        self.assertTrue(summary["frozen"])
        self.assertTrue(summary["state_cycle"])
        self.assertTrue(summary["deadlock"])
        self.assertGreaterEqual(summary["max_frozen_streak"], 5)
        self.assertEqual(summary["max_delivery_gap"], env.cfg.max_steps)
        self.assertEqual(len(rollout["steps"]), env.cfg.max_steps)
        self.assertEqual(rollout["occupancy"].shape, (env.rows, env.cols))
        self.assertEqual(int(rollout["occupancy"].sum()), env.cfg.max_steps * env.num_agents)
        self.assertEqual(int(rollout["blocked_attempts"].sum()), 0)
        self.assertFalse(summary["hoarding"])

    def test_reservation_greedy_service_times_and_heatmaps(self) -> None:
        env = self.make_env()
        rollout = rollout_episode(
            env, lambda obs, state: reservation_greedy_action(env), seed=1002,
            deadlock_window=20,
        )
        summary = rollout["summary"]
        self.assertTrue(summary["success"])
        self.assertEqual(summary["delivered"], summary["initial_demand"])
        self.assertAlmostEqual(summary["delivered_fraction"], 1.0)
        self.assertEqual(len(summary["shop_service_steps"]), len(env.shops))
        for j, service_step in enumerate(summary["shop_service_steps"]):
            self.assertIsNotNone(service_step, msg=f"shop {j}")
            self.assertLessEqual(service_step, summary["steps"])
        self.assertEqual(sum(summary["shop_delivered"]), summary["delivered"])
        self.assertEqual(sum(summary["delivered_by_agent"]), summary["delivered"])
        # Cargo conservation: every picked-up crate is delivered or left aboard.
        self.assertEqual(
            summary["pickups"], summary["delivered"] + summary["end_cargo"]
        )
        self.assertEqual(summary["hoarding"], summary["end_cargo"] > 0)
        self.assertFalse(summary["frozen"])
        self.assertFalse(summary["stalled"])
        self.assertEqual(int(rollout["occupancy"].sum()), summary["steps"] * env.num_agents)
        self.assertEqual(int(rollout["blocked_attempts"].sum()), summary["blocked_moves"])

    def test_hoarding_policy_leaves_cargo_in_trucks(self) -> None:
        env = self.make_env()

        def policy(obs, state):
            actions = np.zeros(env.num_agents, dtype=np.int64)
            if env.cargo[0] == 0:
                r, c = env.agent_pos[0]
                tr, tc = env.factories[0]
                if r < tr:
                    actions[0] = 2
                elif r > tr:
                    actions[0] = 1
                elif c < tc:
                    actions[0] = 4
                elif c > tc:
                    actions[0] = 3
                else:
                    actions[0] = 5
            return actions

        rollout = rollout_episode(env, policy, seed=1000, deadlock_window=20)
        summary = rollout["summary"]
        self.assertFalse(summary["success"])
        self.assertGreater(summary["end_cargo"], 0)
        self.assertTrue(summary["hoarding"])
        self.assertEqual(summary["hoarded_crates"], summary["end_cargo"])
        self.assertEqual(summary["delivered"], 0)
        self.assertGreater(summary["cargo_steps"], 0)
        self.assertGreater(summary["pickups"], 0)
        self.assertEqual(summary["pickup_utilization"], 0.0)

    def test_evaluate_diagnostics_aggregates(self) -> None:
        env = self.make_env()
        diag = evaluate_diagnostics(
            env,
            lambda obs, state: reservation_greedy_action(env),
            episodes=3,
            seed_base=1000,
            deadlock_window=20,
        )
        self.assertEqual(diag["episodes"], 3)
        for key in EPISODE_METRIC_KEYS:
            self.assertIn(key, diag["metrics"])
            self.assertIn("mean", diag["metrics"][key])
            self.assertIn("std", diag["metrics"][key])
        self.assertAlmostEqual(diag["metrics"]["success"]["mean"], 1.0)
        self.assertEqual(len(diag["per_episode"]), 3)
        self.assertEqual(len(diag["shop_service"]), len(env.shops))
        for shop in diag["shop_service"]:
            self.assertEqual(shop["fulfilled_episodes"], 3)
            self.assertIsNotNone(shop["mean_service_step"])
        self.assertEqual(len(diag["delivered_by_agent_mean"]), env.num_agents)
        self.assertAlmostEqual(
            sum(diag["delivered_by_agent_mean"]),
            diag["metrics"]["delivered"]["mean"],
        )
        heat = diag["heatmaps"]
        self.assertEqual(
            np.asarray(heat["occupancy"]).shape, (env.rows, env.cols)
        )
        self.assertEqual(
            heat["total_blocked_attempts"], diag["metrics"]["blocked_moves"]["mean"] * 3
        )
        self.assertEqual(len(diag["sample_steps"]), diag["per_episode"][0]["steps"])
        for episode in diag["per_episode"]:
            self.assertEqual(len(episode["delivered_by_agent"]), env.num_agents)
        step0 = diag["sample_steps"][0]
        for key in ("step", "actions", "positions", "cargo", "demand", "reward"):
            self.assertIn(key, step0)


class TestAnalyzeRuns(unittest.TestCase):
    def test_collect_diagnostics_baselines_markdown_and_plot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            telemetry_dir = root / "telemetry"
            results = collect_diagnostics(
                algos=[],
                seeds=[],
                run_root=root / "runs",
                eval_episodes=2,
                eval_seed_base=1000,
                deadlock_window=20,
                include_baselines=True,
                telemetry_dir=telemetry_dir,
                telemetry_episodes=1,
            )
            self.assertEqual(
                set(results["policies"]),
                {"reservation_greedy", "greedy", "random"},
            )
            self.assertEqual(results["protocol"]["eval_episodes"], 2)
            reservation = results["policies"]["reservation_greedy"]
            self.assertEqual(reservation["flags"]["episodes"], 2)
            self.assertEqual(reservation["flags"]["rates"]["deadlock"], 0.0)
            self.assertEqual(len(reservation["shop_service"]), 4)
            self.assertEqual(reservation["metrics"]["success"]["mean"], 1.0)
            self.assertEqual(len(reservation["episodes"]["return"]), 2)
            self.assertTrue(len(reservation["sample_telemetry"]["steps"]) > 0)

            telemetry_files = sorted(p.name for p in telemetry_dir.iterdir())
            self.assertEqual(
                telemetry_files,
                [
                    "greedy_ep1000.json",
                    "random_ep1000.json",
                    "reservation_greedy_ep1000.json",
                ],
            )
            payload = json.loads(
                (telemetry_dir / "reservation_greedy_ep1000.json").read_text()
            )
            self.assertEqual(payload["policy"], "reservation_greedy")
            self.assertEqual(
                len(payload["steps"]), payload["summary"]["steps"]
            )
            self.assertTrue(payload["summary"]["success"])

            md_path = root / "DIAGNOSTICS.md"
            _write_diagnostics_markdown(results, md_path)
            text = md_path.read_text(encoding="utf-8")
            for heading in (
                "# CoopCity coordination diagnostics 2.0",
                "## Deadlock, coordination and inequality summary",
                "## Hoarding and delivery balance",
                "## Per-shop service time",
                "## Congestion hot spots",
            ):
                self.assertIn(heading, text)
            self.assertNotIn("nan", text.lower())
            png_path = root / "python_diagnostics.png"
            _plot_diagnostics(results, png_path)
            if png_path.exists():
                self.assertGreater(png_path.stat().st_size, 0)

    def test_utility_functions_and_greedy_metrics(self) -> None:
        env = CoopCityEnv(CityConfig(seed=1000))
        diag = evaluate_diagnostics(
            env,
            lambda obs, state: greedy_action(env),
            episodes=2,
            seed_base=1000,
            deadlock_window=20,
        )
        self.assertEqual(diag["episodes"], 2)
        self.assertEqual(len(diag["per_episode"]), 2)
        self.assertEqual(len(diag["sample_steps"]), diag["per_episode"][0]["steps"])
        for episode in diag["per_episode"]:
            self.assertEqual(len(episode["delivered_by_agent"]), env.num_agents)
        self.assertEqual(diag["heatmaps"]["total_blocked_attempts"],
                         int(np.asarray(diag["heatmaps"]["blocked_attempts"]).sum()))
        self.assertAlmostEqual(
            diag["metrics"]["blocked_moves"]["mean"],
            np.mean([e["blocked_moves"] for e in diag["per_episode"]]),
        )


if __name__ == "__main__":
    unittest.main()
