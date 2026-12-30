"""Tests for M4-lite: heterogeneous fleets and dynamic demand."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coopcity import (  # noqa: E402
    NUM_ACTIONS,
    CityConfig,
    CoopCityEnv,
    action_mask,
    greedy_action,
    reservation_greedy_action,
)
from coopcity.diagnostics import rollout_episode  # noqa: E402
from coopcity.train import (  # noqa: E402
    _env_pair,
    _parse_int_tuple,
    parse_args,
    train,
)
from scripts import run_m4_lite  # noqa: E402
from scripts.run_m4_lite import build_conditions, collect_missing_jobs  # noqa: E402


HETERO = {"agent_capacities": (1, 2, 3), "agent_speeds": (2, 1, 1)}
DYNAMIC = {
    "demand_arrival_interval": 30,
    "demand_arrival_waves": 2,
    "demand_arrival_min": 1,
    "demand_arrival_max": 2,
}


class TestHeterogeneousFleet(unittest.TestCase):
    def test_fleet_config_observation_and_validation(self) -> None:
        default = CoopCityEnv(CityConfig(seed=0))
        self.assertEqual(default.obs_dim, 35)
        self.assertEqual(default.state_dim, 110)
        self.assertFalse(default.fleet_features)
        np.testing.assert_array_equal(default.capacities, [2, 2, 2])
        np.testing.assert_array_equal(default.speeds, [1, 1, 1])

        env = CoopCityEnv(CityConfig(seed=0, **HETERO))
        self.assertTrue(env.fleet_features)
        self.assertEqual(env.obs_dim, 37)
        self.assertEqual(env.state_dim, 116)
        np.testing.assert_array_equal(env.capacities, [1, 2, 3])
        np.testing.assert_array_equal(env.speeds, [2, 1, 1])
        obs, state = env.reset(seed=1000)
        self.assertEqual(obs.shape, (3, 37))
        self.assertEqual(state.shape, (116,))
        # Appended features are own capacity / max capacity and own speed /
        # max speed.
        np.testing.assert_allclose(obs[:, -2], [1 / 3, 2 / 3, 1.0])
        np.testing.assert_allclose(obs[:, -1], [1.0, 0.5, 0.5])

        # Cargo is normalised by each truck's own capacity, both for self and
        # for teammates.
        env.cargo[:] = [1, 2, 3]
        obs = env.observations()
        np.testing.assert_allclose(obs[:, 2], [1.0, 1.0, 1.0])
        np.testing.assert_allclose(obs[0, 27 + 2], 1.0)  # agent 1 cargo 2/2
        env.cargo[:] = [0, 1, 0]
        obs = env.observations()
        self.assertAlmostEqual(float(obs[0, 27 + 2]), 0.5)  # agent 1 cargo 1/2

        for bad in (
            {"agent_capacities": (1, 2)},
            {"agent_capacities": (0, 2, 3)},
            {"agent_speeds": (1, 1)},
            {"agent_speeds": (1, 0, 1)},
        ):
            with self.assertRaises(ValueError):
                CityConfig(**bad)

    def test_per_agent_pickup_capacity(self) -> None:
        env = CoopCityEnv(CityConfig(seed=0, **HETERO))
        env.reset(seed=1000)
        factory = env.factories[0]
        env.agent_pos[0] = factory
        env.cargo[0] = 0
        _, _, _, _, info = env.step(np.array([5, 0, 0]))
        self.assertEqual(int(env.cargo[0]), 1)
        self.assertEqual(info["invalid"], 0)
        # Truck 0 has capacity 1, so a second pickup is invalid.
        _, _, _, _, info = env.step(np.array([5, 0, 0]))
        self.assertEqual(int(env.cargo[0]), 1)
        self.assertEqual(info["invalid"], 1)

        env.reset(seed=1000)
        env.agent_pos[2] = factory
        env.cargo[2] = 0
        for _ in range(3):
            _, _, _, _, info = env.step(np.array([0, 0, 5]))
        self.assertEqual(int(env.cargo[2]), 3)
        self.assertEqual(info["invalid"], 0)
        _, _, _, _, info = env.step(np.array([0, 0, 5]))
        self.assertEqual(int(env.cargo[2]), 3)
        self.assertEqual(info["invalid"], 1)
        # Masking uses the per-agent capacity as well.
        mask = action_mask(env)
        self.assertFalse(mask[2, 5])
        env.cargo[0] = 1
        env.agent_pos[0] = factory
        self.assertFalse(action_mask(env)[0, 5])

    def test_speed_moves_multiple_cells_and_stops_without_penalty(self) -> None:
        env = CoopCityEnv(CityConfig(seed=0, shaping_coef=0.0, **HETERO))
        env.reset(seed=1000)
        env.agent_pos[0] = (1, 1)
        env.agent_pos[1] = (10, 10)
        env.agent_pos[2] = (10, 1)
        env.cargo[:] = 0
        _, _, rewards, _, info = env.step(np.array([4, 0, 0]))  # agent 0 east
        self.assertEqual(tuple(env.agent_pos[0]), (1, 3))
        self.assertEqual(info["blocked"], 0)
        self.assertEqual(info["invalid"], 0)

        # A second truck on the second cell stops the fast truck after one
        # cell; partial progress is not a blocked move or penalty.
        env.reset(seed=1000)
        env.agent_pos[0] = (1, 1)
        env.agent_pos[1] = (1, 3)
        env.agent_pos[2] = (10, 1)
        env.cargo[:] = 0
        _, _, rewards, _, info = env.step(np.array([4, 0, 0]))
        self.assertEqual(tuple(env.agent_pos[0]), (1, 2))
        self.assertEqual(info["blocked"], 0)
        self.assertEqual(info["invalid"], 0)
        self.assertAlmostEqual(
            float(rewards[0]), -3 * env.cfg.step_penalty, places=6
        )

        # A wall before the first step is still a blocked move.
        env.reset(seed=1000)
        env.agent_pos[0] = (1, 10)
        env.agent_pos[1] = (10, 10)
        env.agent_pos[2] = (10, 1)
        env.cargo[:] = 0
        _, _, rewards, _, info = env.step(np.array([4, 0, 0]))  # east to border
        self.assertEqual(tuple(env.agent_pos[0]), (1, 10))
        self.assertEqual(info["blocked"], 1)
        self.assertAlmostEqual(
            float(rewards[0]),
            -env.cfg.invalid_penalty - 3 * env.cfg.step_penalty,
            places=6,
        )


class TestDynamicDemand(unittest.TestCase):
    def test_validation(self) -> None:
        for bad in (
            {"demand_arrival_waves": 1, "demand_arrival_interval": 0},
            {"demand_arrival_waves": 2, "demand_arrival_interval": 60},
            {
                "demand_arrival_waves": 1,
                "demand_arrival_interval": 10,
                "demand_arrival_min": 3,
                "demand_arrival_max": 2,
            },
            {"demand_arrival_waves": -1, "demand_arrival_interval": 10},
            {"demand_arrival_waves": 0, "demand_arrival_interval": 10},
            {
                "demand_arrival_waves": 1,
                "demand_arrival_interval": 10,
                "demand_arrival_min": 0,
                "demand_arrival_max": 0,
            },
        ):
            with self.assertRaises(ValueError, msg=str(bad)):
                CityConfig(**bad)

    def test_wave_timing_and_completion_only_after_last_wave(self) -> None:
        env = CoopCityEnv(
            CityConfig(
                seed=0,
                shop_demand_min=0,
                shop_demand_max=0,
                max_steps=10,
                demand_arrival_interval=3,
                demand_arrival_waves=1,
                demand_arrival_min=1,
                demand_arrival_max=1,
            )
        )
        self.assertEqual(env.max_demand, 1)
        obs, state = env.reset(seed=0)
        self.assertEqual(int(env.demand.sum()), 0)
        self.assertEqual(env.pending_demand, 1)
        self.assertEqual(env.initial_demand, 1)
        self.assertEqual(env.remaining_demand, 1)
        self.assertAlmostEqual(float(obs[0, -1]), 1.0)  # remaining/total
        stay = np.zeros(3, dtype=np.int64)
        for step in (1, 2):
            _, _, _, dones, info = env.step(stay)
            self.assertFalse(bool(dones[0]))
            self.assertEqual(info["step"], step)
            self.assertEqual(info["arrived"], 0)
            self.assertEqual(info["pending_demand"], 1)
        _, _, _, dones, info = env.step(stay)
        self.assertFalse(bool(dones[0]))
        self.assertEqual(info["step"], 3)
        self.assertEqual(info["arrived"], 1)
        self.assertEqual(info["pending_demand"], 0)
        self.assertEqual(int(env.demand.sum()), 1)
        self.assertEqual(env.remaining_demand, 1)

        shop_index = int(np.flatnonzero(env.demand > 0)[0])
        env.agent_pos[0] = np.asarray(env.shops[shop_index])
        env.cargo[0] = 1
        _, _, rewards, dones, info = env.step(np.array([5, 0, 0]))
        self.assertTrue(bool(dones[0]))
        self.assertTrue(info["success"])
        self.assertEqual(info["delivered"], 1)
        self.assertEqual(info["remaining_demand"], 0)
        self.assertEqual(info["initial_demand"], 1)
        self.assertEqual(int(info["delivered_by_shop"][shop_index]), 1)
        self.assertEqual(int(np.sum(info["delivered_by_shop"])), 1)
        self.assertGreater(float(rewards[0]), 2.5)

    def test_schedule_bounds_and_reservation_greedy_completion(self) -> None:
        cfg = CityConfig(seed=1000, **DYNAMIC)
        env = CoopCityEnv(cfg)
        self.assertEqual(env.max_demand, 3 + 2 * 2)
        self.assertEqual(env.obs_dim, 35)
        self.assertEqual(env.state_dim, 110)
        for seed in range(1000, 1010):
            obs, state = env.reset(seed=seed)
            self.assertGreaterEqual(env.pending_demand, 2)
            self.assertLessEqual(env.pending_demand, 4)
            self.assertEqual(
                env.initial_demand, int(env.demand.sum()) + env.pending_demand
            )
        for seed in range(1000, 1005):
            env.reset(seed=seed)
            done = False
            while not done:
                actions = reservation_greedy_action(env)
                _, _, _, dones, info = env.step(actions)
                done = bool(dones[0])
            self.assertTrue(info["success"], msg=f"seed {seed}")
            self.assertEqual(info["arrival_waves_seen"], 2)
            self.assertEqual(info["pending_demand"], 0)
            self.assertEqual(
                int(info["episode_delivered_by_agent"].sum()),
                info["initial_demand"],
            )

    def test_diagnostics_handles_arrivals(self) -> None:
        env = CoopCityEnv(CityConfig(seed=1000, **DYNAMIC))
        rollout = rollout_episode(
            env,
            lambda obs, state: reservation_greedy_action(env),
            seed=1000,
            deadlock_window=20,
        )
        summary = rollout["summary"]
        self.assertTrue(summary["success"])
        self.assertEqual(summary["delivered"], summary["initial_demand"])
        self.assertEqual(sum(summary["shop_delivered"]), summary["delivered"])
        self.assertTrue(all(v is not None for v in summary["shop_service_steps"]))
        self.assertTrue(
            any(record["arrived"] > 0 for record in rollout["steps"])
        )


class TestM4MaskingAndBaselines(unittest.TestCase):
    def test_masked_legal_actions_have_zero_penalties_with_hetero_fleet(self) -> None:
        for extra in (HETERO, {**HETERO, **DYNAMIC}):
            env = CoopCityEnv(CityConfig(seed=1000, **extra))
            rng = np.random.default_rng(13)
            for seed in range(1000, 1005):
                env.reset(seed=seed)
                done = False
                while not done:
                    mask = action_mask(env)
                    self.assertTrue(np.all(mask.sum(axis=1) >= 1))
                    actions = np.empty(env.num_agents, dtype=np.int64)
                    for i in range(env.num_agents):
                        actions[i] = int(
                            rng.choice(np.flatnonzero(mask[i]))
                        )
                    _, _, _, dones, info = env.step(actions)
                    done = bool(dones[0])
                self.assertEqual(info["blocked_moves"], 0, msg=str(extra))
                self.assertEqual(info["invalid_actions"], 0, msg=str(extra))

    def test_baselines_run_on_hetero_and_respect_capacities(self) -> None:
        env = CoopCityEnv(CityConfig(seed=1000, **HETERO))
        env.reset(seed=1000)
        done = False
        while not done:
            actions = reservation_greedy_action(env)
            self.assertEqual(actions.shape, (3,))
            self.assertTrue(np.all((actions >= 0) & (actions < NUM_ACTIONS)))
            _, _, _, dones, info = env.step(actions)
            self.assertTrue(
                bool(np.all(env.cargo <= env.capacities)),
                msg=f"cargo {env.cargo} over capacities {env.capacities}",
            )
            done = bool(dones[0])
        self.assertTrue(info["success"])
        self.assertEqual(info["blocked_moves"], 0)

        # The unchanged greedy heuristic stays valid on the new task variants.
        for extra in (HETERO, DYNAMIC):
            env = CoopCityEnv(CityConfig(seed=1000, **extra))
            env.reset(seed=1000)
            actions = greedy_action(env)
            self.assertEqual(actions.shape, (3,))
            self.assertTrue(np.all((actions >= 0) & (actions < NUM_ACTIONS)))


class TestM4CliAndStudy(unittest.TestCase):
    def test_int_tuple_parser_and_train_args_match_conditions(self) -> None:
        self.assertEqual(_parse_int_tuple("1,2,3"), (1, 2, 3))
        self.assertEqual(_parse_int_tuple(" 2 , 1 "), (2, 1))
        self.assertEqual(_parse_int_tuple(""), ())
        for bad in ("1,a", "1,,2", "0,1", "-1,2"):
            with self.assertRaises(argparse.ArgumentTypeError):
                _parse_int_tuple(bad)

        conditions = build_conditions()
        self.assertEqual(
            [c.slug for c in conditions],
            ["default", "hetero", "dynamic", "hetero_dynamic"],
        )
        self.assertTrue(conditions[0].reuse_main)
        self.assertEqual(len(conditions[0].algos), 3)
        self.assertEqual(len(conditions[0].seeds), 3)
        run_root = Path("/tmp/runs")
        self.assertEqual(
            conditions[0].run_path(run_root, "mappo", 2),
            run_root / "mappo_seed2",
        )
        self.assertEqual(
            conditions[1].run_path(run_root, "mappo", 2),
            run_root / "m4_lite" / "hetero" / "mappo_seed2",
        )
        for condition in conditions:
            with self.subTest(slug=condition.slug):
                cmd = condition.train_args("mappo", 2, Path("/tmp/save"))
                self.assertEqual(cmd[1:3], ["-m", "coopcity.train"])
                parsed = parse_args(cmd[3:])
                train_cfg, eval_cfg = _env_pair(parsed, seed=2)
                self.assertEqual(
                    asdict(train_cfg),
                    asdict(CityConfig(**condition.city_kwargs(2))),
                )
                self.assertEqual(
                    asdict(eval_cfg),
                    asdict(CityConfig(**condition.city_kwargs(1000))),
                )

    def test_collect_missing_jobs_is_resumable(self) -> None:
        conditions = build_conditions()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = collect_missing_jobs(
                conditions, root, root / "m4_lite" / "_logs"
            )
            self.assertEqual(
                len(missing), len(conditions) * len(conditions[0].algos) * 3
            )
            for condition, algo, seed, run_dir, log_path in missing:
                self.assertEqual(
                    run_dir, condition.run_path(root, algo, seed)
                )
                self.assertEqual(
                    log_path.name, f"{condition.slug}_{algo}_seed{seed}.log"
                )
            run_dir = conditions[1].run_path(root, "mappo", 0)
            run_dir.mkdir(parents=True)
            (run_dir / "checkpoint.pt").write_bytes(b"x")
            self.assertEqual(
                len(
                    collect_missing_jobs(
                        conditions, root, root / "m4_lite" / "_logs"
                    )
                ),
                len(missing) - 1,
            )

    def test_report_with_tiny_real_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_root = root / "runs"
            with mock.patch.object(run_m4_lite, "ALGOS", ("mappo",)), \
                 mock.patch.object(run_m4_lite, "SEEDS", (0,)):
                conditions = build_conditions()
                for condition in conditions:
                    save_dir = condition.run_path(run_root, "mappo", 0)
                    cmd = condition.train_args("mappo", 0, save_dir)
                    for flag, value in (
                        ("--updates", "1"),
                        ("--rollout-steps", "8"),
                        ("--eval-every", "1"),
                        ("--eval-episodes", "1"),
                    ):
                        cmd[cmd.index(flag) + 1] = value
                    cmd += [
                        "--minibatch-size",
                        "8",
                        "--ppo-epochs",
                        "1",
                        "--hidden",
                        "8",
                    ]
                    train(parse_args(cmd[3:]))
                out_dir = root / "benchmarks"
                rc = run_m4_lite.report_m4_lite(
                    run_root,
                    out_dir,
                    eval_episodes=2,
                    bootstrap_resamples=50,
                    make_plots=True,
                )
            self.assertEqual(rc, 0)
            payload = json.loads(
                (out_dir / "m4_results.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(payload["conditions"]), 4)
            by_slug = {c["slug"]: c for c in payload["conditions"]}
            self.assertEqual(by_slug["default"]["env"]["obs_dim"], 35)
            self.assertEqual(by_slug["hetero"]["env"]["obs_dim"], 37)
            self.assertEqual(by_slug["hetero"]["env"]["state_dim"], 116)
            self.assertEqual(by_slug["dynamic"]["env"]["obs_dim"], 35)
            self.assertTrue(by_slug["hetero"]["env"]["fleet_features"])
            self.assertEqual(
                by_slug["hetero_dynamic"]["env"]["capacities"], [1, 2, 3]
            )
            for entry in payload["conditions"]:
                self.assertEqual(set(entry["baselines"]), set(run_m4_lite.BASELINES))
                self.assertEqual(entry["algorithms"]["mappo"]["summary"]["n"], 1)
                for baseline in entry["baselines"].values():
                    self.assertEqual(baseline["n"], 2)
                    self.assertTrue(np.isfinite(baseline["mean"]))
            text = (out_dir / "M4_LITE.md").read_text(encoding="utf-8")
            for heading in (
                "# CoopCity M4-lite: heterogeneous fleets and dynamic demand",
                "## Protocol",
                "## Conditions",
                "## Learned policies",
                "## Baselines",
            ):
                self.assertIn(heading, text)
            self.assertNotIn("nan", text.lower())
            png_path = out_dir / "python_m4.png"
            if png_path.exists():
                self.assertGreater(png_path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
