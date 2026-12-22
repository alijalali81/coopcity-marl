"""Tests for the compact QMIX / VDN implementation and trainer."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coopcity import NUM_ACTIONS, CityConfig, CoopCityEnv  # noqa: E402
from coopcity.qmix import (  # noqa: E402
    QMIX,
    QMIXConfig,
    QMIXReplayBuffer,
    QMixer,
    VDNMixer,
)
from coopcity.train import parse_args, train  # noqa: E402


class TestMixers(unittest.TestCase):
    def test_vdn_sums_agent_utilities(self) -> None:
        mixer = VDNMixer()
        qs = torch.randn(5, 3)
        np.testing.assert_allclose(
            mixer(qs, torch.zeros(5, 110)).numpy(), qs.sum(dim=1).numpy()
        )

    def test_qmix_is_monotonic_in_each_agent_q(self) -> None:
        torch.manual_seed(0)
        mixer = QMixer(num_agents=3, state_dim=110, hidden=16)
        qs = torch.randn(7, 3)
        states = torch.randn(7, 110)
        base = mixer(qs, states)
        self.assertEqual(tuple(base.shape), (7,))
        for agent in range(3):
            bumped = qs.clone()
            bumped[:, agent] += 0.5
            after = mixer(bumped, states)
            self.assertTrue(
                bool(torch.all(after >= base - 1e-6)),
                msg=f"QMIX not monotonic in agent {agent}",
            )
        self.assertTrue(bool(torch.all(torch.isfinite(base))))


class TestReplayBuffer(unittest.TestCase):
    def test_capacity_wrap_and_sample_shapes(self) -> None:
        buffer = QMIXReplayBuffer(5, 3, 35, 110)
        rng = np.random.default_rng(0)
        for step in range(7):
            buffer.add(
                obs=rng.normal(size=(3, 35)).astype(np.float32),
                state=rng.normal(size=110).astype(np.float32),
                actions=np.array([step % 6, 0, 1], dtype=np.int64),
                reward=float(step),
                next_obs=rng.normal(size=(3, 35)).astype(np.float32),
                next_state=rng.normal(size=110).astype(np.float32),
                done=float(step == 6),
            )
        self.assertEqual(len(buffer), 5)
        # The oldest two transitions were overwritten.
        self.assertTrue(np.all(buffer.rewards[:5] >= 2.0))
        batch = buffer.sample(16, rng=np.random.default_rng(1))
        self.assertEqual(batch["obs"].shape, (16, 3, 35))
        self.assertEqual(batch["state"].shape, (16, 110))
        self.assertEqual(batch["actions"].shape, (16, 3))
        self.assertEqual(batch["rewards"].shape, (16,))
        self.assertEqual(batch["next_obs"].shape, (16, 3, 35))
        self.assertEqual(batch["next_state"].shape, (16, 110))
        self.assertEqual(batch["dones"].shape, (16,))
        with self.assertRaises(ValueError):
            QMIXReplayBuffer(5, 3, 35, 110).sample(4)


class TestQMIX(unittest.TestCase):
    def make(self, vdn: bool = False) -> QMIX:
        torch.manual_seed(0)
        cfg = QMIXConfig(
            num_agents=3,
            obs_dim=35,
            state_dim=110,
            n_actions=NUM_ACTIONS,
            hidden=16,
            mixer_hidden=8,
            batch_size=8,
            buffer_capacity=100,
            target_update_interval=2,
            vdn=vdn,
        )
        return QMIX(cfg, device="cpu")

    def fill_buffer(self, env: CoopCityEnv, steps: int = 24) -> QMIXReplayBuffer:
        buffer = QMIXReplayBuffer(100, 3, env.obs_dim, env.state_dim)
        obs, state = env.reset(seed=0)
        for _ in range(steps):
            actions = np.random.randint(0, NUM_ACTIONS, size=3)
            next_obs, next_state, rewards, dones, _ = env.step(actions)
            buffer.add(
                obs, state, actions, float(rewards[0]),
                next_obs, next_state, float(dones[0]),
            )
            obs, state = next_obs, next_state
            if dones[0]:
                obs, state = env.reset()
        return buffer

    def test_act_shapes_and_greedy_determinism(self) -> None:
        env = CoopCityEnv(CityConfig(seed=0))
        obs, state = env.reset(seed=0)
        for vdn in (False, True):
            agent = self.make(vdn=vdn)
            agent.epsilon = 1.0
            actions, log_probs, values = agent.act(obs, state)
            self.assertEqual(actions.shape, (3,))
            self.assertEqual(log_probs.shape, (3,))
            self.assertEqual(values.shape, (3,))
            self.assertTrue(np.all((actions >= 0) & (actions < NUM_ACTIONS)))
            det1, _, _ = agent.act(obs, state, deterministic=True)
            det2, _, _ = agent.act(obs, state, deterministic=True)
            np.testing.assert_array_equal(det1, det2)

    def test_update_changes_parameters_and_syncs_targets(self) -> None:
        env = CoopCityEnv(CityConfig(seed=0))
        buffer = self.fill_buffer(env)
        for vdn in (False, True):
            agent = self.make(vdn=vdn)
            before = [p.detach().clone() for p in agent.agent_nets.parameters()]
            batch = buffer.sample(8, rng=np.random.default_rng(0))
            metrics = agent.update(batch)
            for key in ("td_loss", "mean_q", "epsilon"):
                self.assertIn(key, metrics)
                self.assertTrue(np.isfinite(metrics[key]))
            after = [p.detach().clone() for p in agent.agent_nets.parameters()]
            changed = sum(float((a - b).abs().sum()) for a, b in zip(after, before))
            self.assertGreater(changed, 0.0)
            # Target networks are synced every 2 gradient steps.
            agent.update(buffer.sample(8, rng=np.random.default_rng(1)))
            self.assertEqual(agent.grad_steps, 2)
            for key, value in agent.agent_nets.state_dict().items():
                torch.testing.assert_close(
                    value, agent.target_agent_nets.state_dict()[key]
                )
            for key, value in agent.mixer.state_dict().items():
                torch.testing.assert_close(
                    value, agent.target_mixer.state_dict()[key]
                )

    def test_checkpoint_roundtrip(self) -> None:
        env = CoopCityEnv(CityConfig(seed=0))
        obs, state = env.reset(seed=0)
        for vdn in (False, True):
            agent = self.make(vdn=vdn)
            agent.epsilon = 0.0
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "checkpoint.pt"
                agent.save(path)
                self.assertEqual(
                    torch.load(path, weights_only=False)["agent_type"],
                    "vdn" if vdn else "qmix",
                )
                loaded = QMIX.from_checkpoint(path)
            a1, _, _ = agent.act(obs, state, deterministic=True)
            a2, _, _ = loaded.act(obs, state, deterministic=True)
            np.testing.assert_array_equal(a1, a2)

    def test_epsilon_schedule_endpoints(self) -> None:
        agent = self.make()
        agent.cfg.epsilon_start = 1.0
        agent.cfg.epsilon_end = 0.1
        agent.cfg.epsilon_anneal_steps = 100
        self.assertAlmostEqual(agent.epsilon_at(0), 1.0)
        self.assertAlmostEqual(agent.epsilon_at(50), 0.55)
        self.assertAlmostEqual(agent.epsilon_at(100), 0.1)
        self.assertAlmostEqual(agent.epsilon_at(1000), 0.1)


class TestValueTrainerSmoke(unittest.TestCase):
    def _args(self, algo: str, save_dir: str) -> Namespace:
        return Namespace(
            algo=algo,
            updates=2,
            rollout_steps=16,
            hidden=16,
            lr=5e-4,
            gamma=0.99,
            no_shaping=False,
            shaping_coef=None,
            capacity=2,
            shop_demand_min=1,
            shop_demand_max=3,
            seed=0,
            eval_every=1,
            eval_episodes=2,
            device="cpu",
            save_dir=save_dir,
            no_plot=True,
            mixer_hidden=8,
            batch_size=8,
            buffer_capacity=100,
            warmup_steps=4,
            train_every=1,
            target_update_interval=2,
            epsilon_start=1.0,
            epsilon_end=0.05,
            epsilon_anneal_steps=20,
        )

    def test_qmix_and_vdn_smoke(self) -> None:
        for algo in ("qmix", "vdn"):
            with self.subTest(algo=algo), tempfile.TemporaryDirectory() as tmp:
                metrics = train(self._args(algo, tmp))
                checkpoint = Path(tmp) / "checkpoint.pt"
                metrics_path = Path(tmp) / "metrics.json"
                self.assertTrue(checkpoint.exists())
                self.assertTrue(metrics_path.exists())
                self.assertEqual(len(metrics["eval_history"]), 2)
                data = json.loads(metrics_path.read_text())
                self.assertEqual(data["algo"], algo)
                self.assertEqual(data["config"]["vdn"], algo == "vdn")
                self.assertGreater(data["grad_steps"], 0)
                for key in (
                    "return_mean",
                    "delivered_fraction_mean",
                    "success_mean",
                    "steps_mean",
                    "blocked_moves_mean",
                    "redundant_shop_visits_mean",
                    "delivery_imbalance_mean",
                ):
                    self.assertIn(key, data["final_eval"])
                loaded = QMIX.from_checkpoint(checkpoint)
                self.assertEqual(loaded.cfg.vdn, algo == "vdn")
                env = CoopCityEnv(CityConfig(seed=0))
                obs, state = env.reset(seed=0)
                actions, _, _ = loaded.act(obs, state, deterministic=True)
                self.assertEqual(actions.shape, (3,))

    def test_env_knobs_propagate_to_train_and_eval(self) -> None:
        args = self._args("vdn", "")
        args.updates = 1
        args.eval_every = 1
        args.eval_episodes = 1
        args.capacity = 1
        args.shop_demand_min = 2
        args.shop_demand_max = 4
        args.shaping_coef = 0.0
        with tempfile.TemporaryDirectory() as tmp:
            args.save_dir = tmp
            metrics = train(args)
            cfg = metrics["env_config"]
            self.assertEqual(cfg["capacity"], 1)
            self.assertEqual(cfg["shop_demand_min"], 2)
            self.assertEqual(cfg["shop_demand_max"], 4)
            self.assertEqual(cfg["shaping_coef"], 0.0)
            self.assertGreaterEqual(metrics["final_eval"]["steps_mean"], 1.0)
            self.assertEqual(metrics["config"]["num_agents"], 3)

    def test_parse_args_accepts_value_based_and_env_knobs(self) -> None:
        args = parse_args(
            [
                "--algo", "qmix", "--capacity", "1",
                "--shop-demand-min", "2", "--shop-demand-max", "4",
                "--shaping-coef", "0.01",
            ]
        )
        self.assertEqual(args.algo, "qmix")
        self.assertEqual(args.capacity, 1)
        self.assertEqual(args.shop_demand_min, 2)
        self.assertEqual(args.shop_demand_max, 4)
        self.assertAlmostEqual(args.shaping_coef, 0.01)
        self.assertIsNone(args.lr)


if __name__ == "__main__":
    unittest.main()
