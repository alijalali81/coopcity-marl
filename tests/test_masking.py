"""Tests for the conservative action-legality mask."""

from __future__ import annotations

import copy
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

from coopcity import (  # noqa: E402
    NUM_ACTIONS,
    CityConfig,
    CoopCityEnv,
    city_preset_kwargs,
    random_action,
    reservation_greedy_action,
)
from coopcity.env import MOVE_DELTAS  # noqa: E402
from coopcity.mappo import MAPPO, MAPPOConfig, RolloutBuffer  # noqa: E402
from coopcity.masking import (  # noqa: E402
    action_mask,
    mask_diagnostics,
    masked_actions,
    masked_policy,
)
from coopcity.qmix import QMIX, QMIXConfig, QMIXReplayBuffer  # noqa: E402
from coopcity.train import (  # noqa: E402
    evaluate_agent,
    parse_args,
    train,
)


class TestActionMask(unittest.TestCase):
    def test_mask_is_exact_for_single_moving_agent(self) -> None:
        for preset in ("small", "default", "large"):
            env = CoopCityEnv(
                CityConfig(**city_preset_kwargs(preset), seed=1000)
            )
            env.reset(seed=1000)
            for _ in range(15):
                mask = action_mask(env)
                actions = reservation_greedy_action(env)
                for agent in range(env.num_agents):
                    for action in range(NUM_ACTIONS):
                        trial_env = copy.deepcopy(env)
                        proposed = np.zeros(env.num_agents, dtype=np.int64)
                        proposed[agent] = action
                        _, _, _, _, info = trial_env.step(proposed)
                        safe = info["blocked"] == 0 and info["invalid"] == 0
                        # Masked-in actions are always safe when executed alone.
                        if mask[agent, action]:
                            self.assertTrue(
                                safe,
                                msg=(
                                    f"preset={preset} agent={agent} "
                                    f"action={action} "
                                    f"pos={env.agent_pos[agent].tolist()} "
                                    f"cargo={env.cargo[agent]}"
                                ),
                            )
                        # A safe move can only be masked out by the lower-index
                        # priority rule for a contested empty cell.
                        if safe and not mask[agent, action]:
                            self.assertIn(action, (1, 2, 3, 4))
                            dr, dc = MOVE_DELTAS[action][:2]
                            target = (
                                int(env.agent_pos[agent][0]) + int(dr),
                                int(env.agent_pos[agent][1]) + int(dc),
                            )
                            claimed_by_lower = any(
                                int(np.abs(
                                    env.agent_pos[other] - np.asarray(target)
                                ).sum()) == 1
                                for other in range(agent)
                            )
                            self.assertTrue(
                                claimed_by_lower,
                                msg=(
                                    f"preset={preset} agent={agent} "
                                    f"action={action} target={target} "
                                    f"positions={env.agent_pos.tolist()}"
                                ),
                            )
                _, _, _, dones, _ = env.step(actions)
                if dones[0]:
                    env.reset(seed=1001)
                    break

    def test_random_legal_actions_never_trigger_penalties(self) -> None:
        for preset in ("small", "default", "large"):
            env = CoopCityEnv(
                CityConfig(**city_preset_kwargs(preset), seed=7)
            )
            rng = np.random.default_rng(11)

            def legal_policy(e: CoopCityEnv) -> np.ndarray:
                mask = action_mask(e)
                choices = np.empty(e.num_agents, dtype=np.int64)
                for i in range(e.num_agents):
                    legal = np.flatnonzero(mask[i])
                    choices[i] = int(rng.choice(legal))
                return choices

            env.reset(seed=1000)
            steps = 0
            done = False
            while not done:
                actions = legal_policy(env)
                _, _, _, dones, info = env.step(actions)
                steps += 1
                done = bool(dones[0])
            self.assertEqual(info["blocked_moves"], 0, msg=preset)
            self.assertEqual(info["invalid_actions"], 0, msg=preset)
            self.assertGreater(steps, 0)
            # A random unmasked policy will almost surely hit penalties.
            env.reset(seed=1000)
            unmasked_rng = np.random.default_rng(11)
            done = False
            while not done:
                _, _, _, dones, info = env.step(random_action(env, unmasked_rng))
                done = bool(dones[0])
            self.assertGreater(
                info["blocked_moves"] + info["invalid_actions"], 0, msg=preset
            )

    def test_mask_rules_at_specific_states(self) -> None:
        env = CoopCityEnv(CityConfig(seed=0))
        env.reset(seed=0)
        mask = action_mask(env)
        self.assertEqual(mask.shape, (env.num_agents, NUM_ACTIONS))
        self.assertTrue(np.all(mask[:, 0]))
        self.assertTrue(np.all(mask.sum(axis=1) >= 1))
        # At a fresh start (road intersection) interact is illegal.
        for i in range(env.num_agents):
            self.assertFalse(mask[i, 5])
        # Factory with cargo below capacity: interact is legal; with full
        # cargo it is illegal.
        env.cargo[:] = 0
        env.agent_pos[0] = np.asarray(env.factories[0])
        mask = action_mask(env)
        self.assertTrue(mask[0, 5])
        env.cargo[0] = env.cfg.capacity
        mask = action_mask(env)
        self.assertFalse(mask[0, 5])
        # At a shop: interact requires cargo > 0 and remaining demand.
        env.agent_pos[0] = np.asarray(env.shops[0])
        env.cargo[0] = 0
        self.assertFalse(action_mask(env)[0, 5])
        env.cargo[0] = 1
        env.demand[0] = 1
        self.assertTrue(action_mask(env)[0, 5])
        env.demand[0] = 0
        self.assertFalse(action_mask(env)[0, 5])
        # A move into a cell occupied by another truck, a wall or the border
        # is excluded. Put two trucks adjacent on a road row.
        env.agent_pos[0] = (1, 1)
        env.agent_pos[1] = (1, 2)
        mask = action_mask(env)
        self.assertFalse(mask[0, 4])  # east into the other truck
        self.assertFalse(mask[0, 1])  # north into the border wall (row 0)
        self.assertFalse(mask[0, 3])  # west into the border wall (col 0)
        self.assertTrue(mask[0, 2])   # south along the open road column
        self.assertFalse(mask[1, 3])  # west into the other truck

    def test_masked_actions_and_diagnostics(self) -> None:
        env = CoopCityEnv(CityConfig(seed=0))
        env.reset(seed=0)
        mask = np.zeros((3, NUM_ACTIONS), dtype=bool)
        mask[:, 0] = True
        mask[0, 2] = True
        mask[1, 3] = True
        proposed = np.array([2, 5, 4])
        safe, replaced = masked_actions(proposed, mask)
        np.testing.assert_array_equal(safe, [2, 0, 0])
        np.testing.assert_array_equal(replaced, [False, True, True])
        with self.assertRaises(ValueError):
            masked_actions(np.array([0, 0]), mask)
        with self.assertRaises(ValueError):
            masked_actions(proposed, mask, fallback=1)
        with self.assertRaises(ValueError):
            masked_actions(proposed, mask, fallback=6)

        diag = mask_diagnostics(env, reservation_greedy_action(env))
        self.assertEqual(diag["mask"].shape, (env.num_agents, NUM_ACTIONS))
        self.assertEqual(len(diag["legal_actions_per_agent"]), env.num_agents)
        self.assertAlmostEqual(
            diag["legal_fraction"], float(diag["mask"].mean())
        )
        self.assertIn("proposed_illegal_count", diag)
        self.assertEqual(
            diag["proposed_illegal_per_agent"],
            [
                not diag["mask"][i, int(a)]
                for i, a in enumerate(reservation_greedy_action(env))
            ],
        )

    def test_masked_policy_zero_penalties_for_random(self) -> None:
        env = CoopCityEnv(CityConfig(seed=1000))
        rng = np.random.default_rng(5)
        policy = masked_policy(lambda e: random_action(e, rng))
        for seed in (1000, 1001, 1002):
            env.reset(seed=seed)
            done = False
            while not done:
                _, _, _, dones, info = env.step(policy(env))
                done = bool(dones[0])
            self.assertEqual(info["blocked_moves"], 0)
            self.assertEqual(info["invalid_actions"], 0)
            self.assertGreater(info["step"], 0)


class TestMaskedAgents(unittest.TestCase):
    def test_mappo_masked_act_buffer_and_update(self) -> None:
        torch.manual_seed(0)
        cfg = MAPPOConfig(
            num_agents=3,
            obs_dim=35,
            state_dim=110,
            n_actions=NUM_ACTIONS,
            hidden=16,
            rollout_steps=8,
            minibatch_size=8,
            ppo_epochs=1,
            mask_actions=True,
        )
        agent = MAPPO(cfg, device="cpu")
        env = CoopCityEnv(CityConfig(seed=0))
        obs, state = env.reset(seed=0)
        mask = action_mask(env)
        for deterministic in (True, False):
            for _ in range(10):
                actions, log_probs, _ = agent.act(
                    obs, state, deterministic=deterministic, action_mask=mask
                )
                self.assertTrue(np.all(mask[np.arange(3), actions]))
                self.assertTrue(np.all(np.isfinite(log_probs)))
        with self.assertRaises(ValueError):
            agent.act(obs, state, action_mask=np.zeros_like(mask))
        with self.assertRaises(ValueError):
            agent.act(obs, state, action_mask=mask[:, :3])

        buffer = RolloutBuffer(8, 3, env.obs_dim, env.state_dim)
        for _ in range(8):
            step_mask = action_mask(env)
            actions, log_probs, values = agent.act(
                obs, state, action_mask=step_mask
            )
            next_obs, next_state, rewards, dones, info = env.step(actions)
            self.assertEqual(info["blocked"], 0)
            self.assertEqual(info["invalid"], 0)
            buffer.add(
                obs, state, actions, log_probs, rewards, dones, values,
                action_masks=step_mask,
            )
            if dones[0]:
                obs, state = env.reset()
            else:
                obs, state = next_obs, next_state
        self.assertEqual(buffer.action_masks.shape, (8, 3, NUM_ACTIONS))
        _, _, last_values = agent.act(
            obs, state, action_mask=action_mask(env)
        )
        metrics = agent.update(buffer, last_values)
        for key in ("policy_loss", "value_loss", "entropy", "approx_kl"):
            self.assertTrue(np.isfinite(metrics[key]))

        # Shared actor uses the same masked PPO update path.
        shared = MAPPO(
            MAPPOConfig(
                num_agents=3, obs_dim=35, state_dim=110, n_actions=NUM_ACTIONS,
                hidden=16, rollout_steps=4, minibatch_size=4, ppo_epochs=1,
                share_actor=True, mask_actions=True,
            ),
            device="cpu",
        )
        obs, state = env.reset(seed=0)
        shared_buffer = RolloutBuffer(4, 3, env.obs_dim, env.state_dim)
        for _ in range(4):
            step_mask = action_mask(env)
            actions, log_probs, values = shared.act(
                obs, state, action_mask=step_mask
            )
            next_obs, next_state, rewards, dones, _ = env.step(actions)
            shared_buffer.add(
                obs, state, actions, log_probs, rewards, dones, values,
                action_masks=step_mask,
            )
            obs, state = (env.reset() if dones[0] else (next_obs, next_state))
        _, _, last_values = shared.act(obs, state, action_mask=action_mask(env))
        metrics = shared.update(shared_buffer, last_values)
        self.assertTrue(np.isfinite(metrics["policy_loss"]))

        # Buffer validation: mixed masked/unmasked adds fail.
        small = RolloutBuffer(2, 3, env.obs_dim, env.state_dim)
        small.add(
            np.zeros((3, env.obs_dim)), np.zeros(env.state_dim),
            np.zeros(3, dtype=np.int64), np.zeros(3),
            np.zeros(3), np.zeros(3), np.zeros(3),
            action_masks=mask,
        )
        with self.assertRaises(ValueError):
            small.add(
                np.zeros((3, env.obs_dim)), np.zeros(env.state_dim),
                np.zeros(3, dtype=np.int64), np.zeros(3),
                np.zeros(3), np.zeros(3), np.zeros(3),
            )
        unmasked = RolloutBuffer(2, 3, env.obs_dim, env.state_dim)
        unmasked.add(
            np.zeros((3, env.obs_dim)), np.zeros(env.state_dim),
            np.zeros(3, dtype=np.int64), np.zeros(3),
            np.zeros(3), np.zeros(3), np.zeros(3),
        )
        with self.assertRaises(ValueError):
            unmasked.add(
                np.zeros((3, env.obs_dim)), np.zeros(env.state_dim),
                np.zeros(3, dtype=np.int64), np.zeros(3),
                np.zeros(3), np.zeros(3), np.zeros(3),
                action_masks=mask,
            )

    def test_qmix_masked_act_exploration_and_update(self) -> None:
        torch.manual_seed(0)
        cfg = QMIXConfig(
            num_agents=3,
            obs_dim=35,
            state_dim=110,
            n_actions=NUM_ACTIONS,
            hidden=16,
            mixer_hidden=8,
            batch_size=4,
            buffer_capacity=32,
            warmup_steps=4,
            train_every=1,
            target_update_interval=2,
            epsilon_start=1.0,
            epsilon_end=0.05,
            epsilon_anneal_steps=20,
            mask_actions=True,
        )
        agent = QMIX(cfg, device="cpu")
        env = CoopCityEnv(CityConfig(seed=0))
        obs, state = env.reset(seed=0)
        mask = action_mask(env)
        for epsilon in (0.0, 0.5, 1.0):
            agent.epsilon = epsilon
            for _ in range(20):
                actions, log_probs, values = agent.act(
                    obs, state, action_mask=mask
                )
                self.assertTrue(np.all(mask[np.arange(3), actions]))
                self.assertEqual(actions.shape, (3,))
        deterministic, _, _ = agent.act(
            obs, state, deterministic=True, action_mask=mask
        )
        self.assertTrue(np.all(mask[np.arange(3), deterministic]))
        with self.assertRaises(ValueError):
            agent.act(obs, state, action_mask=np.zeros_like(mask))
        with self.assertRaises(ValueError):
            agent.act(obs, state, action_mask=mask[:, :3])

        agent.epsilon = 0.05
        buffer = QMIXReplayBuffer(32, 3, env.obs_dim, env.state_dim)
        for _ in range(10):
            current_mask = action_mask(env)
            actions, _, _ = agent.act(obs, state, action_mask=current_mask)
            next_obs, next_state, rewards, dones, info = env.step(actions)
            done = bool(dones[0])
            self.assertEqual(info["blocked"], 0)
            self.assertEqual(info["invalid"], 0)
            next_mask = action_mask(env)
            buffer.add(
                obs, state, actions, float(rewards[0]), next_obs, next_state,
                float(done), next_action_mask=next_mask,
            )
            obs, state = (env.reset() if done else (next_obs, next_state))
        batch = buffer.sample(4, rng=np.random.default_rng(0))
        self.assertIn("next_action_mask", batch)
        self.assertEqual(batch["next_action_mask"].shape, (4, 3, NUM_ACTIONS))
        metrics = agent.update(batch)
        self.assertTrue(np.isfinite(metrics["td_loss"]))

        bad_batch = dict(batch)
        bad_batch["next_action_mask"] = batch["next_action_mask"][:, :, :3]
        with self.assertRaises(ValueError):
            agent.update(bad_batch)

        # Unmasked buffer keeps the original batch keys.
        plain = QMIXReplayBuffer(8, 3, env.obs_dim, env.state_dim)
        plain.add(
            obs, state, np.zeros(3, dtype=np.int64), 0.0, obs, state, 1.0
        )
        self.assertNotIn("next_action_mask", plain.sample(1))
        with self.assertRaises(ValueError):
            plain.add(
                obs, state, np.zeros(3, dtype=np.int64), 0.0, obs, state, 0.0,
                next_action_mask=mask,
            )
        masked_plain = QMIXReplayBuffer(8, 3, env.obs_dim, env.state_dim)
        masked_plain.add(
            obs, state, np.zeros(3, dtype=np.int64), 0.0, obs, state, 0.0,
            next_action_mask=mask,
        )
        with self.assertRaises(ValueError):
            masked_plain.add(
                obs, state, np.zeros(3, dtype=np.int64), 0.0, obs, state, 0.0
            )

    def test_train_masked_smoke_mappo_and_qmix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mappo_dir = Path(tmp) / "mappo"
            args = parse_args(
                [
                    "--algo", "mappo", "--updates", "2", "--rollout-steps", "16",
                    "--minibatch-size", "16", "--ppo-epochs", "1", "--hidden", "16",
                    "--eval-every", "1", "--eval-episodes", "2", "--seed", "0",
                    "--save-dir", str(mappo_dir), "--no-plot", "--mask-actions",
                ]
            )
            self.assertTrue(args.mask_actions)
            metrics = train(args)
            self.assertTrue(metrics["config"]["mask_actions"])
            self.assertEqual(metrics["final_eval"]["blocked_moves_mean"], 0.0)
            self.assertEqual(metrics["final_eval"]["invalid_actions_mean"], 0.0)
            data = json.loads((mappo_dir / "metrics.json").read_text())
            self.assertTrue(data["config"]["mask_actions"])
            loaded = MAPPO.from_checkpoint(mappo_dir / "checkpoint.pt")
            self.assertTrue(loaded.cfg.mask_actions)
            eval_env = CoopCityEnv(CityConfig(seed=1000))
            on = evaluate_agent(loaded, eval_env, 2, 1000)
            self.assertEqual(on["blocked_moves_mean"], 0.0)
            self.assertEqual(on["invalid_actions_mean"], 0.0)
            forced_on = evaluate_agent(loaded, eval_env, 2, 1000, mask_actions=True)
            self.assertEqual(forced_on["blocked_moves_mean"], 0.0)
            off = evaluate_agent(loaded, eval_env, 2, 1000, mask_actions=False)
            self.assertIn("return_mean", off)

            qmix_dir = Path(tmp) / "qmix"
            qargs = parse_args(
                [
                    "--algo", "qmix", "--updates", "2", "--rollout-steps", "16",
                    "--hidden", "16", "--mixer-hidden", "8", "--batch-size", "8",
                    "--buffer-capacity", "100", "--warmup-steps", "4",
                    "--train-every", "1", "--target-update-interval", "2",
                    "--epsilon-anneal-steps", "20", "--eval-every", "1",
                    "--eval-episodes", "2", "--seed", "0",
                    "--save-dir", str(qmix_dir), "--no-plot", "--mask-actions",
                ]
            )
            self.assertTrue(qargs.mask_actions)
            qmetrics = train(qargs)
            self.assertTrue(qmetrics["config"]["mask_actions"])
            self.assertEqual(qmetrics["final_eval"]["blocked_moves_mean"], 0.0)
            self.assertEqual(qmetrics["final_eval"]["invalid_actions_mean"], 0.0)
            qloaded = QMIX.from_checkpoint(qmix_dir / "checkpoint.pt")
            self.assertTrue(qloaded.cfg.mask_actions)
            qeval = evaluate_agent(qloaded, eval_env, 2, 1000)
            self.assertEqual(qeval["blocked_moves_mean"], 0.0)
            self.assertEqual(qeval["invalid_actions_mean"], 0.0)

            # IPPO shares the PPO trainer with local critics.
            ippo_dir = Path(tmp) / "ippo"
            iargs = parse_args(
                [
                    "--algo", "ippo", "--updates", "1", "--rollout-steps", "16",
                    "--minibatch-size", "16", "--ppo-epochs", "1", "--hidden", "16",
                    "--eval-every", "1", "--eval-episodes", "1", "--seed", "0",
                    "--save-dir", str(ippo_dir), "--no-plot", "--mask-actions",
                ]
            )
            imetrics = train(iargs)
            self.assertTrue(imetrics["config"]["mask_actions"])
            self.assertFalse(imetrics["config"]["centralized_critic"])
            self.assertEqual(imetrics["final_eval"]["blocked_moves_mean"], 0.0)
            self.assertEqual(imetrics["final_eval"]["invalid_actions_mean"], 0.0)
            iloaded = MAPPO.from_checkpoint(ippo_dir / "checkpoint.pt")
            self.assertTrue(iloaded.cfg.mask_actions)
            self.assertFalse(iloaded.cfg.centralized_critic)

        default_args = parse_args(["--algo", "mappo"])
        self.assertFalse(default_args.mask_actions)


if __name__ == "__main__":
    unittest.main()
