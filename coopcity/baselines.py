"""Reference policies for CoopCity: random and nearest-target greedy."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .env import ACTION_NAMES, MOVE_DELTAS, CoopCityEnv

# Action indices (kept explicit for readability).
STAY, NORTH, SOUTH, WEST, EAST, INTERACT = range(6)


def random_action(env: CoopCityEnv, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Uniformly random actions for every agent."""
    rng = rng or np.random.default_rng()
    return rng.integers(0, len(ACTION_NAMES), size=env.num_agents)


def _greedy_action(env: CoopCityEnv, agent_index: int) -> int:
    pos = tuple(int(v) for v in env.agent_pos[agent_index])
    target = env._target(agent_index)
    if target is None:
        return STAY
    if pos == target:
        return INTERACT

    dr = target[0] - pos[0]
    dc = target[1] - pos[1]
    primary, secondary = [], []
    if abs(dr) >= abs(dc):
        if dr:
            primary.append(NORTH if dr < 0 else SOUTH)
        if dc:
            secondary.append(WEST if dc < 0 else EAST)
    else:
        if dc:
            primary.append(WEST if dc < 0 else EAST)
        if dr:
            secondary.append(NORTH if dr < 0 else SOUTH)

    for action in primary + secondary:
        delta = MOVE_DELTAS[action]
        candidate = (pos[0] + int(delta[0]), pos[1] + int(delta[1]))
        if env.is_walkable(candidate) and not env.is_occupied(candidate, agent_index):
            return action
    return STAY


def greedy_action(env: CoopCityEnv) -> np.ndarray:
    """Nearest-target heuristic: load at factories, deliver to demanding shops.

    Agents move one Manhattan step at a time and fall back to the other axis if
    the preferred cell is blocked. This is a strong, cheap baseline for the
    small city map and is also used for manual play in the Unity scene.
    """
    return np.asarray(
        [_greedy_action(env, i) for i in range(env.num_agents)], dtype=np.int64
    )
