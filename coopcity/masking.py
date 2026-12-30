"""Action-legality masks for CoopCity.

The environment accepts all six actions for every truck, but some of them
trigger penalties:

* moving north/south/west/east into an out-of-bounds cell, a wall, or a cell
  currently occupied by another truck counts as a *blocked move*
  (``invalid_penalty`` and no movement);
* interacting anywhere other than a factory with spare capacity or a shop
  that still needs cargo (with cargo aboard) counts as an *invalid action*
  (``invalid_penalty``).

:func:`action_mask` returns a conservative, product-set legality mask:
if every truck picks an action from its mask in the same step, **no truck
incurs a blocked-move or invalid-action penalty**, regardless of the random
movement-resolution order. Two rules enforce this:

1. Moves into walls, out of bounds, or a cell currently occupied by another
   truck are masked out. (A following truck might occasionally enter a cell
   the leading truck vacates, but that depends on the random resolution
   order, so it is not treated as safe.)
2. If two or more trucks could enter the same currently-empty cell, only the
   lowest-index truck keeps that move; the others have it masked out. Without
   this tie-break, two legal moves could target the same cell and one would
   be blocked.

Staying (action 0) is always safe and always legal.

The mask is a pure function of the read-only environment state; it does not
change environment dynamics, rewards, or the Unity parity contract.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .env import MOVE_DELTAS, NUM_ACTIONS, CoopCityEnv

SAFE_FALLBACK_ACTION = 0  # stay, always legal


def action_mask(env: CoopCityEnv) -> np.ndarray:
    """Boolean ``(num_agents, NUM_ACTIONS)`` conservative legality mask.

    ``mask[i, a]`` is ``True`` when truck ``i`` choosing action ``a`` in the
    current state cannot be penalised as a blocked move or invalid action.
    """
    n_agents = env.num_agents
    mask = np.zeros((n_agents, NUM_ACTIONS), dtype=bool)
    occupied = {
        (int(env.agent_pos[j][0]), int(env.agent_pos[j][1]))
        for j in range(n_agents)
    }
    # Empty walkable cells that adjacent trucks could enter; records of
    # (agent index, action) are resolved in favour of the lowest agent index.
    contested: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for i in range(n_agents):
        r, c = int(env.agent_pos[i][0]), int(env.agent_pos[i][1])
        # Stay is always accepted without penalty.
        mask[i, 0] = True
        for action in range(1, 5):
            dr, dc = MOVE_DELTAS[action]
            target = (r + int(dr), c + int(dc))
            if env.is_walkable(target) and target not in occupied:
                contested.setdefault(target, []).append((i, action))
        pos = (r, c)
        can_interact = False
        if pos in env.factories:
            can_interact = int(env.cargo[i]) < int(env.cfg.capacity)
        elif pos in env.shops:
            shop_index = env.shops.index(pos)
            can_interact = (
                int(env.cargo[i]) > 0 and int(env.demand[shop_index]) > 0
            )
        mask[i, 5] = can_interact
    for claim in contested.values():
        agent_index, action = min(claim)
        mask[agent_index, action] = True
    return mask


def masked_actions(
    actions: np.ndarray,
    mask: np.ndarray,
    fallback: int = SAFE_FALLBACK_ACTION,
) -> tuple[np.ndarray, np.ndarray]:
    """Replace illegal actions with ``fallback``.

    Returns ``(safe_actions, replaced)`` where ``replaced[i]`` is ``True`` if
    truck ``i``'s proposed action was masked out. ``fallback`` must be legal
    for every agent in ``mask`` (action 0 / stay is always legal).
    """
    proposed = np.asarray(actions, dtype=np.int64).reshape(-1)
    mask_arr = np.asarray(mask, dtype=bool)
    if mask_arr.shape != (proposed.size, NUM_ACTIONS):
        raise ValueError(
            f"mask shape {mask_arr.shape} does not match actions {proposed.shape}"
        )
    if fallback < 0 or fallback >= NUM_ACTIONS:
        raise ValueError(f"fallback {fallback} is not an action index")
    if not np.all(mask_arr[:, fallback]):
        raise ValueError(f"fallback action {fallback} is not legal for all agents")
    legal = mask_arr[np.arange(proposed.size), proposed]
    safe = np.where(legal, proposed, fallback).astype(np.int64)
    return safe, ~legal


def mask_diagnostics(
    env: CoopCityEnv, actions: np.ndarray | None = None
) -> dict:
    """Small diagnostic snapshot for a state (and optional proposed actions)."""
    mask = action_mask(env)
    legal_count = int(mask.sum())
    out = {
        "mask": mask,
        "legal_actions_per_agent": mask.sum(axis=1).tolist(),
        "illegal_actions_per_agent": (
            NUM_ACTIONS - mask.sum(axis=1)
        ).tolist(),
        "legal_fraction": float(legal_count / mask.size) if mask.size else 1.0,
    }
    if actions is not None:
        proposed = np.asarray(actions, dtype=np.int64).reshape(-1)
        if proposed.size != mask.shape[0]:
            raise ValueError(
                f"actions size {proposed.size} does not match {mask.shape[0]} agents"
            )
        illegal = ~mask[np.arange(proposed.size), proposed]
        out["proposed_illegal_per_agent"] = [
            bool(v) for v in illegal
        ]
        out["proposed_illegal_count"] = int(illegal.sum())
    return out


def masked_policy(
    policy: Callable[[CoopCityEnv], np.ndarray],
    fallback: int = SAFE_FALLBACK_ACTION,
) -> Callable[[CoopCityEnv], np.ndarray]:
    """Wrap an env-based policy ``policy(env) -> actions`` with masking."""

    def wrapped(env: CoopCityEnv) -> np.ndarray:
        actions = policy(env)
        safe, _ = masked_actions(actions, action_mask(env), fallback=fallback)
        return safe

    return wrapped
