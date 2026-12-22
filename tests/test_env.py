"""Tests for the CoopCity reference environment and baselines."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coopcity import (  # noqa: E402
    ACTION_NAMES,
    DEFAULT_MAP,
    NUM_ACTIONS,
    CityConfig,
    CoopCityEnv,
    greedy_action,
    make_env,
    random_action,
    reservation_greedy_action,
)


class TestCityEnv(unittest.TestCase):
    def make(self, **kwargs) -> CoopCityEnv:
        return CoopCityEnv(CityConfig(seed=0, **kwargs))

    def test_reset_shapes_and_determinism(self) -> None:
        env1 = self.make()
        env2 = self.make()
        obs1, state1 = env1.reset(seed=7)
        obs2, state2 = env2.reset(seed=7)
        self.assertEqual(obs1.shape, (3, env1.obs_dim))
        self.assertEqual(state1.shape, (env1.state_dim,))
        self.assertEqual(env1.obs_dim, 35)
        self.assertEqual(env1.state_dim, 110)
        np.testing.assert_array_equal(obs1, obs2)
        np.testing.assert_array_equal(state1, state2)

        rng1 = np.random.default_rng(123)
        rng2 = np.random.default_rng(123)
        for _ in range(10):
            actions1 = rng1.integers(0, NUM_ACTIONS, size=3)
            actions2 = rng2.integers(0, NUM_ACTIONS, size=3)
            out1 = env1.step(actions1)
            out2 = env2.step(actions2)
            np.testing.assert_allclose(out1[2], out2[2])
            np.testing.assert_array_equal(out1[0], out2[0])
            np.testing.assert_array_equal(out1[1], out2[1])
            if out1[3][0]:
                break

    def test_map_entities_are_on_roads(self) -> None:
        env = self.make()
        self.assertEqual(len(DEFAULT_MAP), env.rows)
        for row in DEFAULT_MAP:
            self.assertEqual(len(row), env.cols)
        for cell in (*env.factories, *env.shops, *env.cfg.starts):
            self.assertTrue(env.is_walkable(cell))
            self.assertNotEqual(env.cfg.map_rows[cell[0]][cell[1]], "#")

    def test_move_into_building_is_blocked(self) -> None:
        env = self.make()
        env.reset(seed=0)
        env.agent_pos[0] = (1, 1)
        # North of (1, 1) is the border wall at (0, 1).
        _, _, rewards, _, info = env.step(np.array([1, 0, 0]))
        self.assertEqual(tuple(env.agent_pos[0]), (1, 1))
        self.assertEqual(info["blocked"], 1)
        self.assertLess(float(rewards[0]), 0.0)

    def test_pickup_capacity_and_delivery(self) -> None:
        env = self.make(shop_demand_min=3, shop_demand_max=3)
        env.reset(seed=1)
        factory = env.factories[0]
        shop_index = 0
        shop = env.shops[shop_index]

        env.agent_pos[0] = factory
        actions = np.array([5, 0, 0])
        _, _, rewards, _, info = env.step(actions)
        self.assertEqual(int(env.cargo[0]), 1)
        self.assertEqual(info["invalid"], 0)
        # Pickup reward minus one-step time cost for three agents.
        self.assertAlmostEqual(
            float(rewards[0]), 0.1 - 3 * 0.005, places=6
        )

        env.agent_pos[0] = factory
        env.step(actions)
        self.assertEqual(int(env.cargo[0]), 2)
        _, _, rewards, _, info = env.step(actions)
        self.assertEqual(int(env.cargo[0]), 2)
        self.assertEqual(info["invalid"], 1)
        self.assertAlmostEqual(
            float(rewards[0]),
            -0.02 - 3 * 0.005,
            places=6,
        )

        env.agent_pos[0] = shop
        initial_demand = int(env.demand[shop_index])
        _, _, rewards, _, info = env.step(actions)
        self.assertEqual(info["delivered"], 2)
        self.assertEqual(int(env.cargo[0]), 0)
        self.assertEqual(int(env.demand[shop_index]), initial_demand - 2)
        # 2 deliveries, 3-agent step cost, no target-distance change.
        self.assertAlmostEqual(
            float(rewards[0]), 2.0 - 3 * 0.005, places=6
        )

    def test_interact_on_road_is_invalid(self) -> None:
        env = self.make()
        env.reset(seed=0)
        env.agent_pos[0] = (1, 1)
        _, _, rewards, _, info = env.step(np.array([5, 0, 0]))
        self.assertEqual(info["invalid"], 1)
        self.assertAlmostEqual(float(rewards[0]), -0.02 - 0.015, places=6)

    def test_collision_blocks_one_agent(self) -> None:
        env = self.make()
        env.reset(seed=0)
        env.agent_pos[0] = (1, 1)
        env.agent_pos[1] = (1, 3)
        env.agent_pos[2] = (10, 1)
        _, _, _, _, info = env.step(np.array([4, 3, 0]))  # both want (1, 2)
        self.assertEqual(info["blocked"], 1)
        occupied = {tuple(p) for p in env.agent_pos}
        self.assertIn((1, 2), occupied)
        self.assertEqual(len(occupied), 3)

    def test_blocked_mover_cell_cannot_be_entered(self) -> None:
        """Regression: a mover that ends up blocked still occupies its cell.

        Agent 0 tries to step east into agent 1's cell while agent 1 tries to
        step north into a building and stays. They must never share a cell,
        regardless of the random movement-resolution order.
        """
        env = self.make()
        for seed in range(20):
            env.reset(seed=seed)
            env.agent_pos[0] = (1, 1)
            env.agent_pos[1] = (1, 2)
            env.agent_pos[2] = (10, 1)
            _, _, rewards, _, info = env.step(np.array([4, 1, 0]))
            cells = [tuple(int(v) for v in p) for p in env.agent_pos]
            self.assertEqual(len(set(cells)), 3, msg=f"overlap with seed {seed}: {cells}")
            self.assertEqual(cells[0], (1, 1))
            self.assertEqual(cells[1], (1, 2))
            self.assertEqual(info["blocked"], 2)
            # Both blocked moves: 2 * invalid penalty + 3-agent step cost.
            self.assertAlmostEqual(
                float(rewards[0]), -2 * 0.02 - 0.015, places=6
            )

    def test_following_move_only_when_leader_vacates_first(self) -> None:
        """A trailing mover may enter a vacated cell; no overlap is allowed."""
        env = self.make()
        for seed in range(20):
            env.reset(seed=seed)
            env.agent_pos[0] = (1, 1)
            env.agent_pos[1] = (1, 2)
            env.agent_pos[2] = (10, 1)
            _, _, _, _, info = env.step(np.array([4, 4, 0]))
            cells = [tuple(int(v) for v in p) for p in env.agent_pos]
            self.assertEqual(len(set(cells)), 3, msg=f"overlap with seed {seed}: {cells}")
            self.assertEqual(cells[1], (1, 3))
            self.assertIn(cells[0], ((1, 2), (1, 1)))
            self.assertEqual(info["blocked"], 0 if cells[0] == (1, 2) else 1)

    def test_factory_delivery_reward_scales_with_demand(self) -> None:
        env = self.make(shop_demand_min=2, shop_demand_max=2)
        env.reset(seed=3)
        env.agent_pos[0] = env.shops[0]
        env.cargo[0] = 1
        _, _, rewards, _, info = env.step(np.array([5, 0, 0]))
        self.assertEqual(info["delivered"], 1)
        self.assertGreater(float(rewards[0]), 0.9)

    def test_episode_timeout(self) -> None:
        env = self.make(max_steps=4)
        env.reset(seed=0)
        done = False
        for _ in range(4):
            _, _, _, dones, info = env.step(np.array([0, 0, 0]))
            done = bool(dones[0])
        self.assertTrue(done)
        self.assertEqual(info["step"], 4)
        self.assertFalse(info["success"])
        with self.assertRaises(RuntimeError):
            env.step(np.array([0, 0, 0]))

    def test_completion_bonus_and_reset(self) -> None:
        env = self.make(shop_demand_min=1, shop_demand_max=1)
        env.reset(seed=0)
        # Give one agent all the crates and put it at a shop; zero the rest.
        env.agent_pos[0] = env.shops[0]
        env.cargo[0] = env.cfg.capacity
        env.demand[:] = 0
        env.demand[0] = 1
        env.initial_demand = 1
        _, _, rewards, dones, info = env.step(np.array([5, 0, 0]))
        self.assertTrue(info["success"])
        self.assertTrue(bool(dones[0]))
        self.assertAlmostEqual(float(rewards[0]), 1.0 + 2.0 - 0.015, places=6)
        obs, state = env.reset()
        self.assertEqual(env.remaining_demand, env.initial_demand)
        self.assertEqual(obs.shape, (3, env.obs_dim))
        self.assertEqual(state.shape, (env.state_dim,))

    def test_render_contains_agents_and_shops(self) -> None:
        env = self.make()
        env.reset(seed=0)
        text = env.render()
        self.assertIn("T", text)
        self.assertIn("F", text)
        self.assertEqual(len(text.splitlines()), env.rows)

    def test_episode_coordination_telemetry(self) -> None:
        # Entering an already-served shop is a redundant visit.
        env = self.make(shop_demand_min=2, shop_demand_max=2)
        env.reset(seed=2)
        env.demand[0] = 0
        env.initial_demand = int(env.demand.sum())
        env.agent_pos[0] = (9, 4)
        _, _, _, dones, info = env.step(np.array([2, 0, 0]))  # south onto shop 0
        self.assertFalse(bool(dones[0]))
        self.assertEqual(info["redundant_shop_visits"], 1)
        self.assertEqual(info["episode_redundant_shop_visits"], 1)

        # Deliveries are attributed to the acting truck and accumulate.
        env = self.make(shop_demand_min=2, shop_demand_max=2)
        env.reset(seed=5)
        env.agent_pos[0] = env.shops[0]
        env.cargo[0] = 1
        env.demand[:] = 0
        env.demand[0] = 1
        env.initial_demand = 1
        _, _, _, dones, info = env.step(np.array([5, 0, 0]))
        self.assertTrue(bool(dones[0]))
        np.testing.assert_array_equal(
            info["episode_delivered_by_agent"], np.array([1, 0, 0])
        )
        np.testing.assert_array_equal(
            info["delivered_by_agent"], np.array([1, 0, 0])
        )
        self.assertEqual(info["blocked_moves"], 0)
        self.assertEqual(info["invalid_actions"], 0)

        # Counters reset for the next episode.
        env.reset(seed=6)
        _, _, _, _, info = env.step(np.array([0, 0, 0]))
        np.testing.assert_array_equal(
            info["episode_delivered_by_agent"], np.zeros(3, dtype=np.int64)
        )
        self.assertEqual(info["blocked_moves"], 0)
        self.assertEqual(info["episode_redundant_shop_visits"], 0)


class TestBaselines(unittest.TestCase):
    def test_random_action_shape(self) -> None:
        env = make_env(seed=0)
        rng = np.random.default_rng(0)
        actions = random_action(env, rng)
        self.assertEqual(actions.shape, (3,))
        self.assertTrue(np.all((actions >= 0) & (actions < NUM_ACTIONS)))

    def test_greedy_loads_and_delivers(self) -> None:
        env = make_env(seed=0)
        obs, state = env.reset(seed=0)
        total = 0.0
        delivered = 0
        for _ in range(env.cfg.max_steps):
            actions = greedy_action(env)
            self.assertEqual(actions.shape, (3,))
            obs, state, rewards, dones, info = env.step(actions)
            total += float(rewards[0])
            delivered += info["delivered"]
            if dones[0]:
                break
        self.assertGreater(delivered, 0)
        self.assertGreater(total, 0.0)
        self.assertEqual(actions.dtype, np.int64)

    def test_action_table(self) -> None:
        self.assertEqual(len(ACTION_NAMES), 6)

    def test_reservation_greedy_is_deterministic(self) -> None:
        traces = []
        for _ in range(2):
            env = make_env(seed=0)
            obs, state = env.reset(seed=1000)
            trace = []
            for _ in range(30):
                actions = reservation_greedy_action(env)
                self.assertEqual(actions.shape, (3,))
                self.assertEqual(actions.dtype, np.int64)
                trace.append(tuple(int(a) for a in actions))
                obs, state, rewards, dones, info = env.step(actions)
                if dones[0]:
                    break
            traces.append(trace)
        self.assertEqual(traces[0], traces[1])

    def test_reservation_greedy_resolves_blocked_layouts(self) -> None:
        # These reset seeds deadlock or stall the plain greedy heuristic:
        # head-on corridors and several trucks targeting the same last crate.
        env = make_env(seed=0)
        for seed in (1000, 1001, 1002, 1003, 1017):
            env.reset(seed=seed)
            blocked = 0
            delivered = 0
            while True:
                actions = reservation_greedy_action(env)
                obs, state, rewards, dones, info = env.step(actions)
                blocked += info["blocked"]
                delivered += info["delivered"]
                if dones[0]:
                    break
            self.assertTrue(info["success"], msg=f"seed {seed} did not finish")
            self.assertEqual(delivered, info["initial_demand"])
            self.assertEqual(blocked, 0, msg=f"seed {seed} had blocked moves")
            self.assertEqual(
                int(info["episode_delivered_by_agent"].sum()), info["initial_demand"]
            )
            self.assertEqual(info["blocked_moves"], blocked)


if __name__ == "__main__":
    unittest.main()
