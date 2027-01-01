"""Tests for hierarchical coordination (M6) and its study runner."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coopcity import NUM_ACTIONS, CityConfig, CoopCityEnv, action_mask  # noqa: E402
from coopcity.hierarchy import (  # noqa: E402
    DispatcherBuffer,
    HierarchicalAgent,
    HierarchyConfig,
    dispatch_observation,
    evaluate_hierarchical,
    greedy_dispatch,
    hierarchy_action_mask,
    parse_args,
    train_hierarchy,
    worker_observation,
)
from coopcity.train import parse_args as parse_flat_args  # noqa: E402
from coopcity.train import train as train_flat  # noqa: E402
from scripts import run_hierarchy  # noqa: E402
from scripts.run_m4_lite import build_conditions as build_m4_conditions  # noqa: E402


def _tiny_hierarchy_args(save_dir: str, seed: int = 0):
    return parse_args(
        [
            "--seed",
            str(seed),
            "--save-dir",
            save_dir,
            "--worker-updates",
            "1",
            "--dispatcher-updates",
            "1",
            "--rollout-steps",
            "8",
            "--eval-every",
            "1",
            "--eval-episodes",
            "1",
            "--hidden",
            "8",
            "--minibatch-size",
            "8",
            "--ppo-epochs",
            "1",
        ]
    )


class TestHierarchyHelpers(unittest.TestCase):
    def test_greedy_dispatch_valid_sticky_and_reservation_aware(self) -> None:
        env = CoopCityEnv(CityConfig(seed=0))
        env.reset(seed=1000)
        assignments = greedy_dispatch(env, None)
        self.assertEqual(assignments.shape, (env.num_agents,))
        self.assertTrue(np.all((assignments >= 0) & (assignments < len(env.shops))))
        np.testing.assert_array_equal(greedy_dispatch(env, assignments), assignments)

        # At equal positions, each truck reserves one-demand shops so all
        # three spread across distinct shops instead of chasing the nearest.
        env.demand[:] = [1, 1, 1, 1]
        env.agent_pos[:] = (1, 1)
        spread = greedy_dispatch(env, None)
        self.assertEqual(len(set(int(v) for v in spread)), env.num_agents)

        # A shop with exhausted demand is never kept as a sticky assignment.
        env.demand[:] = [0, 3, 3, 3]
        old = np.zeros(env.num_agents, dtype=np.int64)
        reassigned = greedy_dispatch(env, old)
        self.assertTrue(np.all(reassigned != 0))
        self.assertTrue(np.all((reassigned >= 0) & (reassigned < len(env.shops))))

        # With no active demand at all a valid nearest target is still returned.
        env.demand[:] = 0
        fallback = greedy_dispatch(env, old)
        self.assertEqual(fallback.shape, (env.num_agents,))
        self.assertTrue(np.all((fallback >= 0) & (fallback < len(env.shops))))

    def test_worker_observation_and_assignment_mask(self) -> None:
        env = CoopCityEnv(CityConfig(seed=0))
        env.reset(seed=1000)
        assignments = np.array([0, 1, 2], dtype=np.int64)
        obs = worker_observation(env, assignments)
        self.assertEqual(obs.shape, (env.num_agents, env.obs_dim + 4))
        np.testing.assert_allclose(obs[:, : env.obs_dim], env.observations())
        for i in range(env.num_agents):
            shop = np.asarray(env.shops[assignments[i]], dtype=np.float32)
            pos = env.agent_pos[i].astype(np.float32)
            self.assertAlmostEqual(
                float(obs[i, env.obs_dim]),
                float((shop[0] - pos[0]) / (env.rows - 1)),
                places=5,
            )
            self.assertAlmostEqual(
                float(obs[i, env.obs_dim + 1]),
                float((shop[1] - pos[1]) / (env.cols - 1)),
                places=5,
            )
            self.assertAlmostEqual(
                float(obs[i, env.obs_dim + 2]),
                float(env.demand[assignments[i]] / env.max_demand),
                places=5,
            )
            self.assertEqual(float(obs[i, env.obs_dim + 3]), 0.0)
        with self.assertRaises(ValueError):
            worker_observation(env, np.array([0, 1]))
        with self.assertRaises(ValueError):
            worker_observation(env, np.array([0, 1, 99]))

        # Truck 0 stands loaded on an unassigned shop: the base mask allows
        # unloading there, but the hierarchical option mask forbids it.
        env.reset(seed=1000)
        env.agent_pos[0] = env.shops[2]
        env.cargo[0] = 1
        env.demand[2] = max(1, int(env.demand[2]))
        base = action_mask(env)
        self.assertTrue(bool(base[0, 5]))
        h_mask = hierarchy_action_mask(env, assignments)
        self.assertFalse(bool(h_mask[0, 5]))
        self.assertTrue(np.all(h_mask <= base))
        self.assertTrue(bool(h_mask[:, 0].all()))

        # On the assigned shop with cargo and demand, unloading is allowed.
        env.agent_pos[0] = env.shops[0]
        env.demand[0] = max(1, int(env.demand[0]))
        h_mask = hierarchy_action_mask(env, assignments)
        self.assertTrue(bool(h_mask[0, 5]))

        # Factory pickup remains allowed under the base capacity rule.
        env.agent_pos[1] = env.factories[0]
        env.cargo[1] = 0
        h_mask = hierarchy_action_mask(env, assignments)
        self.assertTrue(bool(h_mask[1, 5]))

        # Dispatcher observation appends one valid one-hot block per truck.
        state = env.global_state()
        dobs = dispatch_observation(
            state, assignments, env.num_agents, len(env.shops)
        )
        self.assertEqual(
            dobs.shape, (env.state_dim + env.num_agents * len(env.shops),)
        )
        onehot = dobs[env.state_dim :].reshape(env.num_agents, len(env.shops))
        np.testing.assert_array_equal(onehot.sum(axis=1), np.ones(3))
        self.assertEqual(float(onehot[0, 0]), 1.0)

    def test_dispatcher_update_and_hierarchy_checkpoint_roundtrip(self) -> None:
        torch.manual_seed(0)
        env = CoopCityEnv(CityConfig(seed=0))
        env.reset(seed=1000)
        cfg = HierarchyConfig(
            num_agents=env.num_agents,
            obs_dim=env.obs_dim,
            state_dim=env.state_dim,
            num_shops=len(env.shops),
            hidden=16,
            rollout_steps=8,
            ppo_epochs=1,
            minibatch_size=8,
        )
        agent = HierarchicalAgent(cfg, device="cpu", with_dispatcher=True)
        buffer = DispatcherBuffer(
            8, cfg.dispatcher_obs_dim, cfg.num_agents, cfg.num_shops
        )
        assignments = greedy_dispatch(env, None)
        before = {
            k: v.detach().clone()
            for k, v in agent.dispatcher.actor.state_dict().items()
        }
        for _ in range(8):
            dobs = dispatch_observation(
                env.global_state(),
                assignments,
                cfg.num_agents,
                cfg.num_shops,
            )
            new_assign, logp, value = agent.dispatcher.act(dobs)
            buffer.add(dobs, new_assign, logp, -0.1, 0.0, value)
            assignments = new_assign
        last = dispatch_observation(
            env.global_state(), assignments, cfg.num_agents, cfg.num_shops
        )
        metrics = agent.dispatcher.update(buffer, agent.dispatcher.value(last))
        for key in ("policy_loss", "value_loss", "entropy", "approx_kl"):
            self.assertIn(key, metrics)
            self.assertTrue(np.isfinite(metrics[key]), msg=f"{key}={metrics[key]}")
        after = agent.dispatcher.actor.state_dict()
        for key, value in before.items():
            self.assertGreater(
                float((after[key].detach() - value).abs().sum()),
                0.0,
                msg=f"dispatcher parameter {key} did not change",
            )

        # Deterministic evaluation is finite and deterministic.
        stats1 = evaluate_hierarchical(
            agent, env, episodes=1, seed_base=1000, dispatch="learned"
        )
        stats2 = evaluate_hierarchical(
            agent, env, episodes=1, seed_base=1000, dispatch="greedy"
        )
        self.assertTrue(np.isfinite(stats1["return_mean"]))
        self.assertTrue(np.isfinite(stats2["return_mean"]))
        self.assertTrue(np.isfinite(stats1["success_mean"]))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            agent.save(path, stage="full")
            payload = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(payload["agent_type"], "hierarchy")
            loaded = HierarchicalAgent.from_checkpoint(path)
            stats3 = evaluate_hierarchical(
                loaded, env, episodes=1, seed_base=1000, dispatch="learned"
            )
            self.assertAlmostEqual(
                stats1["return_mean"], stats3["return_mean"], places=6
            )
            self.assertAlmostEqual(
                stats1["success_mean"], stats3["success_mean"], places=6
            )

            worker_only = HierarchicalAgent(
                cfg, device="cpu", with_dispatcher=False
            )
            worker_path = Path(tmp) / "worker.pt"
            worker_only.save(worker_path, stage="worker")
            with self.assertRaises(ValueError):
                HierarchicalAgent.from_checkpoint(
                    worker_path, require_dispatcher=True
                )
            loaded_worker = HierarchicalAgent.from_checkpoint(
                worker_path, require_dispatcher=False
            )
            with self.assertRaises(ValueError):
                evaluate_hierarchical(
                    loaded_worker, env, episodes=1, dispatch="learned"
                )
            self.assertTrue(
                np.isfinite(
                    evaluate_hierarchical(
                        loaded_worker, env, episodes=1, dispatch="greedy"
                    )["return_mean"]
                )
            )


class TestHierarchyTrainer(unittest.TestCase):
    def test_cli_parses_env_knobs(self) -> None:
        args = parse_args(
            [
                "--seed",
                "3",
                "--agent-capacities",
                "1,2,3",
                "--agent-speeds",
                "2,1,1",
                "--demand-arrival-waves",
                "2",
                "--demand-arrival-interval",
                "30",
                "--worker-updates",
                "10",
                "--dispatcher-updates",
                "20",
            ]
        )
        self.assertEqual(args.seed, 3)
        self.assertEqual(args.agent_capacities, (1, 2, 3))
        self.assertEqual(args.agent_speeds, (2, 1, 1))
        self.assertEqual(args.demand_arrival_waves, 2)
        self.assertEqual(args.worker_updates, 10)
        self.assertEqual(args.dispatcher_updates, 20)

    def test_train_smoke_and_stage_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = _tiny_hierarchy_args(tmp)
            metrics = train_hierarchy(args)
            save_dir = Path(tmp)
            final_path = save_dir / "checkpoint.pt"
            worker_path = save_dir / "worker.pt"
            self.assertTrue(final_path.exists())
            self.assertTrue(worker_path.exists())
            self.assertTrue((save_dir / "metrics.json").exists())
            self.assertTrue((save_dir / "worker_metrics.json").exists())
            self.assertEqual(metrics["algo"], "hierarchy")
            self.assertEqual(metrics["env_steps"], 2 * 8)
            self.assertEqual(len(metrics["worker_eval_history"]), 1)
            self.assertEqual(len(metrics["dispatcher_eval_history"]), 1)
            loaded = HierarchicalAgent.from_checkpoint(final_path)
            env = CoopCityEnv(CityConfig(seed=1000))
            for dispatch in ("greedy", "learned"):
                stats = evaluate_hierarchical(
                    loaded, env, episodes=1, seed_base=1000, dispatch=dispatch
                )
                self.assertTrue(np.isfinite(stats["return_mean"]))
                self.assertGreater(stats["steps_mean"], 0.0)
                self.assertLessEqual(stats["steps_mean"], 120.0)

            # If the final checkpoint is missing but the worker stage exists,
            # training resumes from the saved worker instead of retraining it.
            final_path.unlink()
            worker_mtime = worker_path.stat().st_mtime_ns
            resumed = train_hierarchy(args)
            self.assertTrue(final_path.exists())
            self.assertEqual(worker_path.stat().st_mtime_ns, worker_mtime)
            self.assertEqual(resumed["worker_updates"], 1)
            self.assertEqual(resumed["dispatcher_updates"], 1)
            self.assertTrue(np.isfinite(resumed["wall_time_sec"]))


class TestHierarchyStudy(unittest.TestCase):
    def test_conditions_paths_and_resumable_jobs(self) -> None:
        conditions = run_hierarchy.build_conditions()
        self.assertEqual([c.slug for c in conditions], ["default", "hetero_dynamic"])
        self.assertTrue(conditions[0].reuse_main)
        self.assertEqual(conditions[1].agent_capacities, (1, 2, 3))
        self.assertEqual(conditions[1].agent_speeds, (2, 1, 1))
        self.assertEqual(conditions[1].demand_arrival_waves, 2)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_root = root / "runs"
            log_dir = run_root / "m6_hierarchy" / "_logs"
            missing = run_hierarchy.collect_missing_jobs(
                conditions, run_root, log_dir
            )
            self.assertEqual(len(missing), 6)
            for condition, seed, run_dir, log_path in missing:
                self.assertEqual(
                    run_dir,
                    run_hierarchy.hierarchy_run_path(run_root, condition, seed),
                )
                self.assertEqual(
                    log_path.name, f"{condition.slug}_hier_seed{seed}.log"
                )
            one = missing[0]
            one[2].mkdir(parents=True)
            (one[2] / "checkpoint.pt").write_bytes(b"x")
            remaining = run_hierarchy.collect_missing_jobs(
                conditions, run_root, log_dir
            )
            self.assertEqual(len(remaining), 5)

        default, stress = conditions
        self.assertEqual(
            run_hierarchy.flat_run_path(Path("/tmp/runs"), default, "mappo", 1),
            Path("/tmp/runs/mappo_seed1"),
        )
        self.assertEqual(
            run_hierarchy.flat_run_path(Path("/tmp/runs"), stress, "qmix", 1),
            Path("/tmp/runs/m4_lite/hetero_dynamic/qmix_seed1"),
        )
        self.assertEqual(
            run_hierarchy.flat_run_path(Path("/tmp/runs"), stress, "happo", 1),
            Path("/tmp/runs/m5_happo/hetero_dynamic/happo_seed1"),
        )
        self.assertEqual(
            run_hierarchy.flat_run_path(
                Path("/tmp/runs"), default, "mappo_masked", 1
            ),
            Path("/tmp/runs/masking/mappo_seed1"),
        )
        self.assertIsNone(
            run_hierarchy.flat_run_path(
                Path("/tmp/runs"), stress, "mappo_masked", 1
            )
        )

        cmd = run_hierarchy.hierarchy_train_args(
            stress, 2, Path("/tmp/save")
        )
        self.assertEqual(cmd[1:3], ["-m", "coopcity.hierarchy"])
        parsed = parse_args(cmd[3:])
        self.assertEqual(parsed.seed, 2)
        self.assertEqual(parsed.worker_updates, run_hierarchy.WORKER_UPDATES)
        self.assertEqual(
            parsed.dispatcher_updates, run_hierarchy.DISPATCHER_UPDATES
        )
        self.assertEqual(parsed.agent_capacities, (1, 2, 3))
        self.assertEqual(parsed.agent_speeds, (2, 1, 1))
        self.assertEqual(parsed.demand_arrival_waves, 2)
        self.assertEqual(parsed.demand_arrival_interval, 30)

    def test_report_with_tiny_real_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_root = root / "runs"
            for condition in run_hierarchy.build_conditions():
                # Tiny hierarchy checkpoint for seed 0.
                save_dir = run_hierarchy.hierarchy_run_path(
                    run_root, condition, 0
                )
                cmd = run_hierarchy.hierarchy_train_args(
                    condition, 0, save_dir
                )
                for flag, value in (
                    ("--worker-updates", "1"),
                    ("--dispatcher-updates", "1"),
                    ("--rollout-steps", "8"),
                    ("--eval-every", "1"),
                    ("--eval-episodes", "1"),
                ):
                    cmd[cmd.index(flag) + 1] = value
                cmd += [
                    "--hidden",
                    "8",
                    "--minibatch-size",
                    "8",
                    "--ppo-epochs",
                    "1",
                ]
                train_hierarchy(parse_args(cmd[3:]))

                # Tiny flat MAPPO checkpoint for seed 0 in the same condition.
                mappo_dir = condition.run_path(run_root, "mappo", 0)
                flat_cmd = condition.train_args("mappo", 0, mappo_dir)
                for flag, value in (
                    ("--updates", "1"),
                    ("--rollout-steps", "8"),
                    ("--eval-every", "1"),
                    ("--eval-episodes", "1"),
                ):
                    flat_cmd[flat_cmd.index(flag) + 1] = value
                flat_cmd += [
                    "--hidden",
                    "8",
                    "--minibatch-size",
                    "8",
                    "--ppo-epochs",
                    "1",
                    "--no-plot",
                ]
                train_flat(parse_flat_args(flat_cmd[3:]))

            out_dir = root / "benchmarks"
            rc = run_hierarchy.report_hierarchy(
                run_root,
                out_dir,
                eval_episodes=2,
                bootstrap_resamples=50,
                make_plots=True,
                flat_algos=("mappo",),
                seeds=(0,),
            )
            self.assertEqual(rc, 0)
            payload = json.loads(
                (out_dir / "hierarchy_results.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(len(payload["conditions"]), 2)
            by_slug = {c["slug"]: c for c in payload["conditions"]}
            self.assertEqual(by_slug["default"]["env"]["worker_obs_dim"], 39)
            self.assertEqual(
                by_slug["hetero_dynamic"]["env"]["worker_obs_dim"], 41
            )
            self.assertEqual(
                by_slug["default"]["env"]["dispatcher_obs_dim"], 110 + 3 * 4
            )
            for entry in payload["conditions"]:
                self.assertEqual(
                    set(entry["algorithms"]),
                    {"hierarchy_learned", "hierarchy_greedy", "mappo"},
                )
                self.assertEqual(
                    set(entry["baselines"]), set(run_hierarchy.BASELINES)
                )
                for algo in (
                    "hierarchy_learned",
                    "hierarchy_greedy",
                    "mappo",
                ):
                    self.assertEqual(
                        entry["algorithms"][algo]["summary"]["n"], 1
                    )
                for baseline in entry["baselines"].values():
                    self.assertEqual(baseline["n"], 2)
                    self.assertTrue(np.isfinite(baseline["mean"]))

            text = (out_dir / "HIERARCHY.md").read_text(encoding="utf-8")
            for heading in (
                "# CoopCity M6: hierarchical dispatching and navigation",
                "## Protocol",
                "## Conditions",
                "## Hierarchy method",
                "## Hierarchical and flat learned policies",
                "## Baselines",
            ):
                self.assertIn(heading, text)
            self.assertNotIn("nan", text.lower())
            png_path = out_dir / "python_hierarchy.png"
            if png_path.exists():
                self.assertGreater(png_path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
