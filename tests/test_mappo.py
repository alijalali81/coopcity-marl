"""Tests for the compact MAPPO/IPPO implementation and trainer."""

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

from coopcity import NUM_ACTIONS, CityConfig, CoopCityEnv  # noqa: E402
from coopcity.mappo import MAPPO, MAPPOConfig, RolloutBuffer  # noqa: E402
from coopcity.train import train  # noqa: E402


class TestRolloutBuffer(unittest.TestCase):
    def test_gae_matches_hand_calculation(self) -> None:
        buffer = RolloutBuffer(steps=2, num_agents=1, obs_dim=2, state_dim=3)
        buffer.add(
            obs=np.zeros((1, 2), dtype=np.float32),
            state=np.zeros(3, dtype=np.float32),
            actions=np.array([0]),
            log_probs=np.array([0.0]),
            rewards=np.array([1.0]),
            dones=np.array([0.0]),
            values=np.array([0.5]),
        )
        buffer.add(
            obs=np.zeros((1, 2), dtype=np.float32),
            state=np.zeros(3, dtype=np.float32),
            actions=np.array([0]),
            log_probs=np.array([0.0]),
            rewards=np.array([0.0]),
            dones=np.array([1.0]),
            values=np.array([0.2]),
        )
        advantages, returns = buffer.compute_gae(
            last_values=np.array([0.0]), gamma=0.9, gae_lambda=1.0
        )
        np.testing.assert_allclose(advantages[:, 0], [0.5, -0.2], atol=1e-7)
        np.testing.assert_allclose(returns[:, 0], [1.0, 0.0], atol=1e-7)


class TestMAPPO(unittest.TestCase):
    def make(self, centralized: bool = True, share: bool = False) -> MAPPO:
        torch.manual_seed(0)
        cfg = MAPPOConfig(
            num_agents=3,
            obs_dim=35,
            state_dim=110,
            n_actions=NUM_ACTIONS,
            hidden=16,
            rollout_steps=16,
            minibatch_size=16,
            ppo_epochs=2,
            centralized_critic=centralized,
            share_actor=share,
        )
        return MAPPO(cfg, device="cpu")

    def test_act_shapes_and_determinism(self) -> None:
        env = CoopCityEnv(CityConfig(seed=0))
        obs, state = env.reset(seed=0)
        agent = self.make()
        actions, log_probs, values = agent.act(obs, state)
        self.assertEqual(actions.shape, (3,))
        self.assertEqual(log_probs.shape, (3,))
        self.assertEqual(values.shape, (3,))
        self.assertTrue(np.all((actions >= 0) & (actions < NUM_ACTIONS)))
        det1, _, _ = agent.act(obs, state, deterministic=True)
        det2, _, _ = agent.act(obs, state, deterministic=True)
        np.testing.assert_array_equal(det1, det2)
        # A centralised critic returns one V(s) broadcast to each agent.
        if agent.cfg.centralized_critic:
            self.assertTrue(np.allclose(values, values[0]))

    def test_update_changes_parameters_and_reports_finite_metrics(self) -> None:
        env = CoopCityEnv(CityConfig(seed=0))
        obs, state = env.reset(seed=0)
        agent = self.make()
        buffer = RolloutBuffer(16, 3, env.obs_dim, env.state_dim)
        before = [p.detach().clone() for p in agent.actors.parameters()]
        # (detached copies; the comparison below uses after.detach() as well)
        for _ in range(16):
            actions, log_probs, values = agent.act(obs, state)
            next_obs, next_state, rewards, dones, _ = env.step(actions)
            buffer.add(obs, state, actions, log_probs, rewards, dones, values)
            obs, state = next_obs, next_state
            if dones[0]:
                obs, state = env.reset()
        _, _, last_values = agent.act(obs, state)
        metrics = agent.update(buffer, last_values)
        for key in ("policy_loss", "value_loss", "entropy", "approx_kl"):
            self.assertIn(key, metrics)
            self.assertTrue(np.isfinite(metrics[key]))
        after = [p.detach().clone() for p in agent.actors.parameters()]
        changed = sum(float((a - b).abs().sum()) for a, b in zip(after, before))
        self.assertGreater(changed, 0.0)

    def test_shared_actor_and_local_critic_configuration(self) -> None:
        agent = self.make(centralized=False, share=True)
        self.assertEqual(len(agent.actors), 1)
        self.assertIsInstance(agent.critic, torch.nn.ModuleList)
        env = CoopCityEnv(CityConfig(seed=0))
        obs, state = env.reset(seed=0)
        actions, log_probs, values = agent.act(obs, state, deterministic=True)
        self.assertEqual(actions.shape, (3,))
        self.assertEqual(values.shape, (3,))

    def test_checkpoint_roundtrip(self) -> None:
        agent = self.make()
        env = CoopCityEnv(CityConfig(seed=0))
        obs, state = env.reset(seed=0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            agent.save(path)
            loaded = MAPPO.from_checkpoint(path)
        a1, lp1, v1 = agent.act(obs, state, deterministic=True)
        a2, lp2, v2 = loaded.act(obs, state, deterministic=True)
        np.testing.assert_array_equal(a1, a2)
        np.testing.assert_allclose(lp1, lp2, atol=1e-6)
        np.testing.assert_allclose(v1, v2, atol=1e-6)


class TestTrainerSmoke(unittest.TestCase):
    def _args(self, algo: str, save_dir: str):
        from argparse import Namespace

        return Namespace(
            algo=algo,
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
        )

    def test_mappo_and_ippo_smoke(self) -> None:
        for algo in ("mappo", "ippo"):
            with self.subTest(algo=algo), tempfile.TemporaryDirectory() as tmp:
                metrics = train(self._args(algo, tmp))
                self.assertTrue((Path(tmp) / "checkpoint.pt").exists())
                self.assertTrue((Path(tmp) / "metrics.json").exists())
                self.assertEqual(len(metrics["eval_history"]), 2)
                data = json.loads((Path(tmp) / "metrics.json").read_text())
                self.assertEqual(data["algo"], algo)
                cfg = data["config"]
                self.assertEqual(cfg["centralized_critic"], algo == "mappo")
                eval_keys = {
                    "return_mean",
                    "return_std",
                    "delivered_fraction_mean",
                    "success_mean",
                    "steps_mean",
                }
                self.assertTrue(eval_keys.issubset(data["final_eval"].keys()))


if __name__ == "__main__":
    unittest.main()
