"""Tests for the compact HAPPO implementation and trainer integration."""

from __future__ import annotations

import argparse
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
from coopcity.happo import HAPPO, HAPPOConfig  # noqa: E402
from coopcity.mappo import RolloutBuffer  # noqa: E402
from coopcity.train import evaluate_agent, parse_args, train  # noqa: E402
from scripts import run_happo  # noqa: E402
from scripts.run_sweeps import _load_checkpoint_agent  # noqa: E402


def _make_agent(
    obs_dim: int = 35,
    state_dim: int = 110,
    hidden: int = 16,
    rollout_steps: int = 16,
    ppo_epochs: int = 2,
    minibatch_size: int = 16,
    mask_actions: bool = False,
) -> HAPPO:
    torch.manual_seed(0)
    cfg = HAPPOConfig(
        num_agents=3,
        obs_dim=obs_dim,
        state_dim=state_dim,
        n_actions=NUM_ACTIONS,
        hidden=hidden,
        rollout_steps=rollout_steps,
        minibatch_size=minibatch_size,
        ppo_epochs=ppo_epochs,
        mask_actions=mask_actions,
    )
    return HAPPO(cfg, device="cpu")


def _collect_buffer(
    agent: HAPPO, steps: int = 8, use_mask: bool = False
) -> tuple[RolloutBuffer, np.ndarray]:
    env = CoopCityEnv(CityConfig(seed=0))
    obs, state = env.reset(seed=0)
    buffer = RolloutBuffer(
        steps, agent.cfg.num_agents, agent.cfg.obs_dim, agent.cfg.state_dim
    )
    for _ in range(steps):
        current_mask = action_mask(env) if use_mask else None
        if use_mask:
            actions, log_probs, values = agent.act(
                obs, state, action_mask=current_mask
            )
        else:
            actions, log_probs, values = agent.act(obs, state)
        next_obs, next_state, rewards, dones, _ = env.step(actions)
        buffer.add(
            obs,
            state,
            actions,
            log_probs,
            rewards,
            dones,
            values,
            action_masks=current_mask,
        )
        obs, state = next_obs, next_state
        if dones[0]:
            obs, state = env.reset()
    if use_mask:
        _, _, last_values = agent.act(
            obs, state, action_mask=action_mask(env)
        )
    else:
        _, _, last_values = agent.act(obs, state)
    return buffer, last_values


class TestHAPPO(unittest.TestCase):
    def test_act_shapes_determinism_and_masking(self) -> None:
        env = CoopCityEnv(CityConfig(seed=0))
        obs, state = env.reset(seed=0)
        agent = _make_agent()
        actions, log_probs, values = agent.act(obs, state)
        self.assertEqual(actions.shape, (3,))
        self.assertEqual(log_probs.shape, (3,))
        self.assertEqual(values.shape, (3,))
        self.assertTrue(np.all((actions >= 0) & (actions < NUM_ACTIONS)))
        # HAPPO uses one global critic, broadcast to every agent.
        self.assertTrue(np.allclose(values, values[0]))
        det1, _, _ = agent.act(obs, state, deterministic=True)
        det2, _, _ = agent.act(obs, state, deterministic=True)
        np.testing.assert_array_equal(det1, det2)
        # Per-agent actors, never a single shared actor.
        self.assertEqual(len(agent.actors), 3)
        mask = action_mask(env)
        masked_actions, _, _ = agent.act(
            obs, state, deterministic=True, action_mask=mask
        )
        self.assertTrue(
            all(bool(mask[i, masked_actions[i]]) for i in range(3))
        )
        with self.assertRaises(ValueError):
            agent.act(obs, state, action_mask=np.zeros_like(mask))

    def test_update_is_finite_sequential_and_order_sensitive(self) -> None:
        agent = _make_agent()
        buffer, last_values = _collect_buffer(agent, steps=8)
        initial = {
            k: v.detach().clone() for k, v in agent.actors.state_dict().items()
        }
        with self.assertRaises(ValueError):
            agent.update(buffer, last_values, order=(0, 0, 1))
        with self.assertRaises(ValueError):
            agent.update(buffer, last_values, order=(0, 1, 3))

        # Forward order.
        np.random.seed(1234)
        metrics = agent.update(buffer, last_values, order=(0, 1, 2))
        for key in (
            "policy_loss",
            "value_loss",
            "entropy",
            "approx_kl",
            "joint_factor_scale",
        ):
            self.assertIn(key, metrics)
            self.assertTrue(np.isfinite(metrics[key]), msg=f"{key}={metrics[key]}")
        self.assertGreaterEqual(metrics["joint_factor_scale"], 0.0)
        after = agent.actors.state_dict()
        for key, before in initial.items():
            self.assertGreater(
                float((after[key].detach() - before).abs().sum()),
                0.0,
                msg=f"actor parameter {key} did not change",
            )

        # Reverse order gives a different sequential update from the same
        # initial parameters and data.
        torch.manual_seed(0)
        agent_fwd = _make_agent()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "init.pt"
            agent_fwd.save(path)
            agent_rev = HAPPO.from_checkpoint(path)
        np.random.seed(7)
        agent_fwd.update(buffer, last_values, order=(0, 1, 2))
        np.random.seed(7)
        agent_rev.update(buffer, last_values, order=(2, 1, 0))
        for (name, p_fwd), (_, p_rev) in zip(
            agent_fwd.actors.named_parameters(), agent_rev.actors.named_parameters()
        ):
            self.assertGreater(
                float((p_fwd.detach() - p_rev.detach()).abs().sum()),
                0.0,
                msg=f"parameter {name} unchanged by order",
            )

    def test_masked_update_and_checkpoint_roundtrip(self) -> None:
        agent = _make_agent(mask_actions=True)
        buffer, last_values = _collect_buffer(agent, steps=8, use_mask=True)
        np.random.seed(5)
        metrics = agent.update(buffer, last_values, order=(1, 0, 2))
        for key in ("policy_loss", "value_loss", "entropy", "approx_kl"):
            self.assertTrue(np.isfinite(metrics[key]))

        env = CoopCityEnv(CityConfig(seed=0))
        obs, state = env.reset(seed=0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            agent.save(path)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(payload["agent_type"], "happo")
            loaded = HAPPO.from_checkpoint(path)
            helper_loaded, helper_payload = _load_checkpoint_agent(path)
            self.assertEqual(helper_payload["agent_type"], "happo")
            self.assertIsInstance(helper_loaded, HAPPO)
        a1, lp1, v1 = agent.act(obs, state, deterministic=True)
        a2, lp2, v2 = loaded.act(obs, state, deterministic=True)
        np.testing.assert_array_equal(a1, a2)
        np.testing.assert_allclose(lp1, lp2, atol=1e-6)
        np.testing.assert_allclose(v1, v2, atol=1e-6)


class TestHAPPOTrainer(unittest.TestCase):
    def _args(
        self, save_dir: str, mask_actions: bool = False
    ) -> argparse.Namespace:
        return argparse.Namespace(
            algo="happo",
            updates=2,
            rollout_steps=32,
            ppo_epochs=2,
            minibatch_size=32,
            hidden=16,
            lr=3e-4,
            gamma=0.99,
            gae_lambda=0.95,
            clip_coef=0.2,
            ent_coef=0.01,
            share_actor=False,
            no_shaping=False,
            seed=0,
            eval_every=1,
            eval_episodes=2,
            device="cpu",
            save_dir=save_dir,
            no_plot=True,
            mask_actions=mask_actions,
        )

    def test_parse_args_accepts_happo(self) -> None:
        args = parse_args(
            [
                "--algo",
                "happo",
                "--updates",
                "3",
                "--agent-capacities",
                "1,2,3",
                "--agent-speeds",
                "2,1,1",
            ]
        )
        self.assertEqual(args.algo, "happo")
        self.assertEqual(args.agent_capacities, (1, 2, 3))
        self.assertEqual(args.agent_speeds, (2, 1, 1))

    def test_happo_trainer_smoke_and_masking(self) -> None:
        for mask in (False, True):
            with self.subTest(mask=mask), tempfile.TemporaryDirectory() as tmp:
                metrics = train(self._args(tmp, mask_actions=mask))
                checkpoint = Path(tmp) / "checkpoint.pt"
                self.assertTrue(checkpoint.exists())
                self.assertTrue((Path(tmp) / "metrics.json").exists())
                self.assertEqual(metrics["algo"], "happo")
                self.assertEqual(len(metrics["eval_history"]), 2)
                data = json.loads(
                    (Path(tmp) / "metrics.json").read_text(encoding="utf-8")
                )
                self.assertEqual(data["config"]["mask_actions"], mask)
                self.assertNotIn("centralized_critic", data["config"])
                eval_keys = {
                    "return_mean",
                    "return_std",
                    "delivered_fraction_mean",
                    "success_mean",
                    "steps_mean",
                }
                self.assertTrue(
                    eval_keys.issubset(data["final_eval"].keys())
                )
                loaded = HAPPO.from_checkpoint(checkpoint)
                env = CoopCityEnv(CityConfig(seed=1000))
                stats = evaluate_agent(loaded, env, 2, seed_base=1000)
                self.assertTrue(np.isfinite(stats["return_mean"]))


class TestHAPPOStudy(unittest.TestCase):
    def test_conditions_paths_and_resumable_jobs(self) -> None:
        conditions = run_happo.build_conditions()
        self.assertEqual(
            [c.slug for c in conditions],
            ["default", "hetero", "dynamic", "hetero_dynamic"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_dir = root / "runs" / "m5_happo" / "_logs"
            missing = run_happo.collect_missing_jobs(
                conditions, root / "runs", log_dir
            )
            self.assertEqual(len(missing), 12)
            for condition, algo, seed, run_dir, log_path in missing:
                self.assertEqual(algo, "happo")
                self.assertEqual(
                    run_dir, run_happo.happo_run_path(root / "runs", condition, seed)
                )
                self.assertEqual(
                    log_path.name, f"{condition.slug}_happo_seed{seed}.log"
                )
            one = missing[0]
            one[3].mkdir(parents=True)
            (one[3] / "checkpoint.pt").write_bytes(b"x")
            remaining = run_happo.collect_missing_jobs(
                conditions, root / "runs", log_dir
            )
            self.assertEqual(len(remaining), 11)
        # Existing M4-lite checkpoints stay the source for non-HAPPO policies.
        self.assertEqual(
            run_happo.algorithm_run_path(
                Path("/tmp/runs"), conditions[1], "mappo", 2
            ),
            Path("/tmp/runs/m4_lite/hetero/mappo_seed2"),
        )
        self.assertEqual(
            run_happo.algorithm_run_path(
                Path("/tmp/runs"), conditions[0], "qmix", 1
            ),
            Path("/tmp/runs/qmix_seed1"),
        )
        cmd = conditions[3].train_args("happo", 2, Path("/tmp/save"))
        args = parse_args(cmd[3:])
        self.assertEqual(args.algo, "happo")
        self.assertEqual(args.agent_capacities, (1, 2, 3))
        self.assertEqual(args.agent_speeds, (2, 1, 1))
        self.assertEqual(args.demand_arrival_waves, 2)

    def test_report_with_tiny_real_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_root = root / "runs"
            for condition in run_happo.build_conditions():
                for algo in ("happo", "mappo"):
                    save_dir = run_happo.algorithm_run_path(
                        run_root, condition, algo, 0
                    )
                    cmd = condition.train_args(algo, 0, save_dir)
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
            rc = run_happo.report_happo(
                run_root,
                out_dir,
                eval_episodes=2,
                bootstrap_resamples=50,
                make_plots=True,
                algos=("happo", "mappo"),
                seeds=(0,),
            )
            self.assertEqual(rc, 0)
            payload = json.loads(
                (out_dir / "happo_results.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(payload["conditions"]), 4)
            by_slug = {c["slug"]: c for c in payload["conditions"]}
            self.assertEqual(by_slug["hetero"]["env"]["obs_dim"], 37)
            self.assertEqual(by_slug["hetero_dynamic"]["env"]["state_dim"], 116)
            for entry in payload["conditions"]:
                self.assertEqual(
                    set(entry["algorithms"]), {"happo", "mappo"}
                )
                self.assertEqual(
                    set(entry["baselines"]), set(run_happo.BASELINES)
                )
                for algo in ("happo", "mappo"):
                    self.assertEqual(
                        entry["algorithms"][algo]["summary"]["n"], 1
                    )
                for baseline in entry["baselines"].values():
                    self.assertEqual(baseline["n"], 2)
                    self.assertTrue(np.isfinite(baseline["mean"]))
            text = (out_dir / "HAPPO.md").read_text(encoding="utf-8")
            for heading in (
                "# CoopCity M5: HAPPO on homogeneous and heterogeneous tasks",
                "## Protocol",
                "## Conditions",
                "## HAPPO method",
                "## Learned policies",
                "## Baselines",
            ):
                self.assertIn(heading, text)
            self.assertNotIn("nan", text.lower())
            png_path = out_dir / "python_happo.png"
            if png_path.exists():
                self.assertGreater(png_path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
