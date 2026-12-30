"""Tests for city presets, context-feature ablation and sweep reporting."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coopcity import (  # noqa: E402
    CITY_PRESETS,
    DEFAULT_MAP,
    CityConfig,
    CoopCityEnv,
    city_preset_kwargs,
    make_lattice_map,
    reservation_greedy_action,
)
from coopcity.train import _env_pair, parse_args  # noqa: E402
from coopcity.train import train  # noqa: E402
from scripts.run_sweeps import (  # noqa: E402
    Condition,
    _json_safe,
    _plot_sweeps,
    _summarize_episodes,
    _summarize_runs,
    _condition_table_rows,
    _write_sweep_markdown,
    build_conditions,
    conditions_for_suite,
    evaluate_sweep_condition,
)


class TestCityPresets(unittest.TestCase):
    def test_lattice_map_reproduces_default(self) -> None:
        self.assertEqual(make_lattice_map(4), DEFAULT_MAP)
        with self.assertRaises(ValueError):
            make_lattice_map(1)

    def test_presets_are_valid_and_monotone(self) -> None:
        self.assertEqual(city_preset_kwargs("default"), {})
        self.assertEqual(
            set(CITY_PRESETS), {"small", "default", "large", "xlarge"}
        )
        sizes = []
        agents = []
        for name in ("small", "default", "large", "xlarge"):
            env = CoopCityEnv(CityConfig(**city_preset_kwargs(name)))
            self.assertEqual(env.rows, env.cols)
            self.assertEqual(env.rows, 3 * CITY_PRESETS[name]["blocks"])
            self.assertEqual(env.rows, len(env.cfg.map_rows[0]))
            self.assertEqual(
                env.obs_dim,
                9
                + 2 * len(env.factories)
                + 3 * len(env.shops)
                + 3 * (env.num_agents - 1)
                + 2,
            )
            for cell in (*env.factories, *env.shops, *env.cfg.starts):
                self.assertTrue(env.is_walkable(cell), msg=f"{name}: {cell}")
            self.assertEqual(
                len(set(env.cfg.starts)), len(env.cfg.starts)
            )
            sizes.append(env.rows)
            agents.append(env.num_agents)
            # The reservation planner must complete episodes on every preset.
            for eval_seed in range(1000, 1003):
                env.reset(seed=eval_seed)
                done = False
                while not done:
                    actions = reservation_greedy_action(env)
                    _, _, _, dones, info = env.step(actions)
                    done = bool(dones[0])
                self.assertTrue(info["success"], msg=f"{name} seed {eval_seed}")
        self.assertEqual(sizes, sorted(sizes))
        self.assertEqual(agents, sorted(agents))
        self.assertEqual(len(set(sizes)), 4)

    def test_context_feature_ablation_only_zeroes_indices_3_to_8(self) -> None:
        env_on = CoopCityEnv(CityConfig(seed=0))
        env_off = CoopCityEnv(CityConfig(seed=0, context_features=False))
        self.assertEqual(env_on.obs_dim, env_off.obs_dim)
        obs_on, _ = env_on.reset(seed=7)
        obs_off, _ = env_off.reset(seed=7)
        np.testing.assert_allclose(obs_off[:, 3:9], 0.0)
        mask = np.ones(obs_on.shape[1], dtype=bool)
        mask[3:9] = False
        np.testing.assert_allclose(obs_on[:, mask], obs_off[:, mask])
        # The ablation is observation-only: dynamics and rewards are identical.
        actions = np.array([1, 2, 3])
        _, _, rewards_on, _, info_on = env_on.step(actions)
        _, _, rewards_off, _, info_off = env_off.step(actions)
        np.testing.assert_allclose(rewards_on, rewards_off)
        self.assertEqual(
            [info_on[k] for k in ("delivered", "blocked", "invalid")],
            [info_off[k] for k in ("delivered", "blocked", "invalid")],
        )


class TestSweepConditions(unittest.TestCase):
    def test_condition_counts_reuse_and_paths(self) -> None:
        conditions = build_conditions()
        by_suite = {suite: conditions_for_suite(suite) for suite in ("shaping", "capacity_demand", "scaling")}
        self.assertEqual(len(conditions), 19)
        self.assertEqual(len(by_suite["shaping"]), 6)
        self.assertEqual(len(by_suite["capacity_demand"]), 9)
        self.assertEqual(len(by_suite["scaling"]), 4)

        reuse = [c for c in conditions if c.reuse_main]
        self.assertEqual(
            {(c.suite, c.slug) for c in reuse},
            {
                ("shaping", "c0.03"),
                ("capacity_demand", "cap2_dem1-3"),
                ("scaling", "default"),
            },
        )
        run_root = Path("/tmp/runs")
        default_shaping = next(
            c for c in by_suite["shaping"] if c.reuse_main
        )
        self.assertEqual(
            default_shaping.run_path(run_root, "mappo", 2),
            run_root / "mappo_seed2",
        )
        other = next(c for c in by_suite["shaping"] if c.slug == "c0.01")
        self.assertEqual(
            other.run_path(run_root, "mappo", 2),
            run_root / "sweeps" / "shaping" / "c0.01" / "mappo_seed2",
        )
        xlarge = next(c for c in by_suite["scaling"] if c.preset == "xlarge")
        self.assertEqual(xlarge.algos, ("mappo", "ippo"))
        default = next(c for c in by_suite["scaling"] if c.preset == "default")
        self.assertEqual(default.algos, ("mappo", "ippo", "qmix"))
        self.assertEqual(len(default_shaping.seeds), 5)
        for condition in by_suite["capacity_demand"]:
            self.assertEqual(len(condition.seeds), 3)

    def test_train_cli_args_produce_condition_env(self) -> None:
        cases = [
            c.slug
            for c in build_conditions()
            if c.slug in ("c0", "noctx_c0.01", "cap1_dem1-5", "large", "xlarge")
        ]
        self.assertEqual(len(cases), 5)
        for condition in build_conditions():
            if condition.slug not in cases:
                continue
            with self.subTest(slug=condition.slug):
                cmd = condition.train_args("mappo", 3, Path("/tmp/save"))
                self.assertEqual(cmd[1:3], ["-m", "coopcity.train"])
                parsed = parse_args(cmd[3:])
                train_cfg, eval_cfg = _env_pair(parsed, seed=3)
                expected = CityConfig(**condition.city_kwargs(seed=3))
                self.assertEqual(asdict(train_cfg), asdict(expected))
                self.assertEqual(eval_cfg.seed, 1000)
                self.assertEqual(
                    asdict(eval_cfg),
                    asdict(CityConfig(**condition.city_kwargs(seed=1000))),
                )
        noctx = next(c for c in build_conditions() if c.slug == "noctx_c0.01")
        self.assertIn("--no-context-features", noctx.train_args("mappo", 0, Path("/tmp/x")))
        on = next(c for c in build_conditions() if c.slug == "c0.01")
        self.assertNotIn("--no-context-features", on.train_args("mappo", 0, Path("/tmp/x")))


def _fake_summary(mean: float, success: float = 1.0, steps: float = 50.0) -> dict:
    return {
        "n": 4,
        "mean": mean,
        "std": 0.2,
        "median": mean,
        "q25": mean - 0.1,
        "q75": mean + 0.1,
        "iqr": 0.2,
        "iqm": mean,
        "min": mean - 0.3,
        "max": mean + 0.3,
        "mean_ci95_lo": mean - 0.2,
        "mean_ci95_hi": mean + 0.2,
        "iqm_ci95_lo": mean - 0.15,
        "iqm_ci95_hi": mean + 0.15,
        "delivered_fraction_mean": 1.0,
        "success_mean": success,
        "steps_mean": steps,
        "blocked_moves_mean": 1.0,
        "invalid_actions_mean": 0.0,
        "redundant_shop_visits_mean": 0.0,
        "delivery_imbalance_mean": 1.0,
        "wall_time_sec_mean": 100.0,
        "scores": [mean] * 4,
    }


def _synthetic_results() -> dict:
    def baseline(mean: float) -> dict:
        return {
            "n": 50,
            "mean": mean,
            "std": 1.0,
            "median": mean,
            "q25": mean - 0.5,
            "q75": mean + 0.5,
            "iqr": 1.0,
            "iqm": mean,
            "min": mean - 1.0,
            "max": mean + 1.0,
            "mean_ci95_lo": mean - 0.3,
            "mean_ci95_hi": mean + 0.3,
            "iqm_ci95_lo": mean - 0.3,
            "iqm_ci95_hi": mean + 0.3,
            "delivered_fraction_mean": 1.0,
            "success_mean": 1.0,
            "steps_mean": 55.0,
            "blocked_moves_mean": 0.0,
            "invalid_actions_mean": 0.0,
            "redundant_shop_visits_mean": 0.0,
            "delivery_imbalance_mean": 0.5,
        }

    shaping = []
    for coef in (0.0, 0.03):
        for context in (True, False):
            if not context and coef == 0.0:
                continue
            shaping.append(
                {
                    "suite": "shaping",
                    "slug": f"c{coef:g}" + ("" if context else "_noctx"),
                    "label": "shaping",
                    "params": {
                        "preset": "default",
                        "shaping_coef": coef,
                        "capacity": 2,
                        "shop_demand_min": 1,
                        "shop_demand_max": 3,
                        "context_features": context,
                    },
                    "env": {"rows": 12, "cols": 12, "num_agents": 3},
                    "algorithms": {
                        "mappo": {"summary": _fake_summary(11.0 + coef)},
                        "ippo": {"summary": _fake_summary(10.5 + coef)},
                    },
                    "baselines": {
                        "random": baseline(-4.0),
                        "greedy": baseline(10.0),
                        "reservation_greedy": baseline(14.0),
                    },
                }
            )
    capacity = []
    for cap in (2, 3):
        for demand in ((1, 2), (1, 3)):
            capacity.append(
                {
                    "suite": "capacity_demand",
                    "slug": f"cap{cap}_dem{demand[0]}-{demand[1]}",
                    "label": "capacity",
                    "params": {
                        "preset": "default",
                        "shaping_coef": 0.03,
                        "capacity": cap,
                        "shop_demand_min": demand[0],
                        "shop_demand_max": demand[1],
                        "context_features": True,
                    },
                    "env": {"rows": 12, "cols": 12, "num_agents": 3},
                    "algorithms": {
                        "mappo": {"summary": _fake_summary(12.0)},
                        "ippo": {"summary": _fake_summary(11.5)},
                    },
                    "baselines": {
                        "greedy": baseline(10.0),
                        "reservation_greedy": baseline(14.0),
                    },
                }
            )
    scaling = []
    for preset, agents in (("small", 2), ("large", 4)):
        scaling.append(
            {
                "suite": "scaling",
                "slug": preset,
                "label": "scaling",
                "params": {
                    "preset": preset,
                    "shaping_coef": 0.03,
                    "capacity": 2,
                    "shop_demand_min": 1,
                    "shop_demand_max": 3,
                    "context_features": True,
                },
                "env": {"rows": 9 if agents == 2 else 15, "cols": 9 if agents == 2 else 15, "num_agents": agents},
                "algorithms": {
                    "mappo": {"summary": _fake_summary(11.0)},
                    "ippo": {"summary": _fake_summary(10.5)},
                    "qmix": {"summary": _fake_summary(12.0)},
                },
                "baselines": {
                    "greedy": baseline(5.0),
                    "reservation_greedy": baseline(12.0),
                },
            }
        )
    return {
        "protocol": {
            "updates": 1500,
            "rollout_steps": 256,
            "env_steps": 384_000,
            "eval_episodes": 50,
            "eval_seed_base": 1000,
            "confidence": 0.95,
            "bootstrap": {"n_boot": 200, "rng_seed": 0},
        },
        "suites": {
            "shaping": {"conditions": shaping},
            "capacity_demand": {"conditions": capacity},
            "scaling": {"conditions": scaling},
        },
    }


class TestSweepReporting(unittest.TestCase):
    def test_summarize_runs_and_episodes(self) -> None:
        runs = [
            {
                "eval": {
                    "return_mean": value,
                    "delivered_fraction_mean": 1.0,
                    "success_mean": value / 15.0,
                    "steps_mean": 50.0,
                    "blocked_moves_mean": 2.0,
                    "invalid_actions_mean": 0.0,
                    "redundant_shop_visits_mean": 1.0,
                    "delivery_imbalance_mean": 1.5,
                },
                "wall_time_sec": 100.0 + seed,
            }
            for seed, value in enumerate((11.0, 12.0, 13.0, 14.0))
        ]
        summary = _summarize_runs(runs, n_boot=200, seed=0)
        self.assertEqual(summary["n"], 4)
        self.assertAlmostEqual(summary["mean"], 12.5)
        self.assertAlmostEqual(summary["iqm"], 12.5)
        self.assertEqual(summary["scores"], [11.0, 12.0, 13.0, 14.0])
        self.assertAlmostEqual(summary["wall_time_sec_mean"], 101.5)
        self.assertAlmostEqual(summary["success_mean"], 12.5 / 15.0)

        # IQM is undefined for n < 4; its cell should stay blank, not show a CI.
        three = _summarize_runs(runs[:3], n_boot=200, seed=0)
        self.assertTrue(np.isnan(three["iqm"]))
        self.assertTrue(np.isnan(three["iqm_ci95_lo"]))
        self.assertTrue(np.isnan(three["iqm_ci95_hi"]))
        fake = {
            "n": 3,
            "scores": [1.0, 2.0, 3.0],
            "mean": 2.0,
            "std": 1.0,
            "mean_ci95_lo": 1.0,
            "mean_ci95_hi": 3.0,
            "iqm": three["iqm"],
            "iqm_ci95_lo": three["iqm_ci95_lo"],
            "iqm_ci95_hi": three["iqm_ci95_hi"],
            "success_mean": 1.0,
            "delivered_fraction_mean": 1.0,
            "steps_mean": 50.0,
        }
        rows = _condition_table_rows(
            {"algorithms": {"mappo": {"summary": fake}}}, "x"
        )
        self.assertEqual(len(rows), 1)
        self.assertIn("| 2.00 ± 1.00 | - | [1.00, 3.00] |", rows[0])

        records = [
            {
                "return": value,
                "delivered_fraction": 1.0,
                "success": 1.0,
                "steps": 50.0,
                "blocked_moves": 0.0,
                "invalid_actions": 0.0,
                "redundant_shop_visits": 0.0,
                "delivery_imbalance": 1.0,
            }
            for value in (10.0, 11.0, 12.0, 13.0)
        ]
        episode_summary = _summarize_episodes(records, n_boot=200, seed=0)
        self.assertEqual(episode_summary["n"], 4)
        self.assertAlmostEqual(episode_summary["mean"], 11.5)

    def test_json_safe_replaces_non_finite_and_numpy_scalars(self) -> None:
        payload = {
            "nan": float("nan"),
            "inf": np.float64("inf"),
            "ok": np.float64(1.5),
            "count": np.int64(3),
            "flag": np.bool_(True),
            "nested": [float("-inf"), {"x": np.float32(0.25)}],
            "label": "x",
        }
        safe = _json_safe(payload)
        self.assertIsNone(safe["nan"])
        self.assertIsNone(safe["inf"])
        self.assertEqual(safe["ok"], 1.5)
        self.assertEqual(safe["count"], 3)
        self.assertIs(safe["flag"], True)
        self.assertEqual(safe["nested"], [None, {"x": 0.25}])
        encoded = json.dumps(safe, allow_nan=False)
        self.assertNotIn("NaN", encoded)
        self.assertIn('"nan": null', encoded)

    def test_markdown_and_plot_handle_synthetic_results(self) -> None:
        results = _synthetic_results()
        with tempfile.TemporaryDirectory() as tmp:
            md_path = Path(tmp) / "SWEEPS.md"
            _write_sweep_markdown(results, md_path)
            text = md_path.read_text(encoding="utf-8")
            for heading in (
                "# CoopCity environment sweep results",
                "## Shaping sweep",
                "## Capacity and demand sweep",
                "## Grid and agent scaling",
                "### Baselines",
            ):
                self.assertIn(heading, text)
            self.assertNotIn("nan", text)
            self.assertIn("shaping", text)
            self.assertIn("Reservation", text)
            png_path = Path(tmp) / "python_sweeps.png"
            _plot_sweeps(results, png_path)
            if png_path.exists():
                self.assertGreater(png_path.stat().st_size, 0)


class TestSweepEvaluation(unittest.TestCase):
    def test_condition_evaluation_with_real_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_dir = root / "mappo_seed0"
            args = parse_args(
                [
                    "--algo", "mappo",
                    "--preset", "small",
                    "--updates", "2",
                    "--rollout-steps", "16",
                    "--minibatch-size", "16",
                    "--ppo-epochs", "1",
                    "--hidden", "16",
                    "--eval-every", "1",
                    "--eval-episodes", "1",
                    "--seed", "0",
                    "--save-dir", str(save_dir),
                    "--no-plot",
                ]
            )
            train(args)
            condition = Condition(
                suite="scaling",
                slug="small",
                label="small",
                preset="small",
                algos=("mappo",),
                seeds=(0,),
                reuse_main=True,
            )
            entry = evaluate_sweep_condition(
                condition,
                root,
                eval_episodes=2,
                eval_seed_base=1000,
                n_boot=50,
                seed=0,
            )
            self.assertEqual(entry["suite"], "scaling")
            self.assertEqual(entry["env"]["rows"], 9)
            self.assertEqual(entry["env"]["num_agents"], 2)
            self.assertEqual(entry["env"]["obs_dim"], 24)
            self.assertEqual(entry["env"]["state_dim"], 51)
            self.assertIn("mappo", entry["algorithms"])
            algo = entry["algorithms"]["mappo"]
            self.assertEqual(algo["summary"]["n"], 1)
            self.assertEqual(len(algo["runs"]), 1)
            self.assertEqual(algo["runs"][0]["seed"], 0)
            self.assertTrue(
                algo["runs"][0]["checkpoint"].endswith("mappo_seed0/checkpoint.pt")
            )
            for key in (
                "eval",
                "wall_time_sec",
            ):
                self.assertIn(key, algo["runs"][0])
            self.assertEqual(
                set(entry["baselines"]),
                {"random", "greedy", "reservation_greedy"},
            )
            for baseline in entry["baselines"].values():
                self.assertEqual(baseline["n"], 2)
                self.assertTrue(np.isfinite(baseline["mean"]))
            self.assertAlmostEqual(
                entry["baselines"]["reservation_greedy"]["success_mean"], 1.0
            )


if __name__ == "__main__":
    unittest.main()
