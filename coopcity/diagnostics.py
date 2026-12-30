"""Coordination diagnostics 2.0 for CoopCity rollouts.

Read-only rollout analysis layered on top of :class:`~coopcity.env.CoopCityEnv`.
It does not change environment dynamics or rewards, and it keeps the Unity
parity contract untouched. The diagnostics cover:

* **Congestion heatmaps** -- per-cell truck occupancy counts and blocked move
  attempts aggregated over episodes.
* **Deadlock / stall detection** -- runs of steps without any delivery
  (``stalled``), runs of steps where no truck moves and nothing is delivered
  (``frozen``), and repeated ``(positions, cargo, demand)`` states
  (``state_cycle``).
* **Per-shop service time** -- first step at which each shop's demand reaches
  zero, plus delivered crates per shop and unfulfilled episodes.
* **Hoarding** -- crates still in trucks at episode end, pickups that never
  became deliveries, truck-steps carrying cargo and average holding time.
* **Delivery Gini** -- inequality of delivered crates across trucks; ``0`` when
  total deliveries are zero (matching ``delivery_imbalance``).
* **Telemetry export** -- optional per-step records (actions, positions, cargo,
  demand, rewards, pickups, blocked/invalid events).
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np

from .env import MOVE_DELTAS, CoopCityEnv

ActionFn = Callable[[np.ndarray, np.ndarray], np.ndarray]

# Numeric per-episode summary keys aggregated by evaluate_diagnostics.
EPISODE_METRIC_KEYS = (
    "return",
    "steps",
    "success",
    "delivered",
    "delivered_fraction",
    "blocked_moves",
    "invalid_actions",
    "redundant_shop_visits",
    "delivery_imbalance",
    "gini_deliveries",
    "pickups",
    "end_cargo",
    "hoarded_crates",
    "hoarding",
    "cargo_steps",
    "avg_cargo_hold_steps",
    "pickup_utilization",
    "max_no_delivery_streak",
    "max_delivery_gap",
    "max_frozen_streak",
    "stalled",
    "frozen",
    "state_cycle",
    "deadlock",
)


def gini(values: Sequence[float]) -> float:
    """Gini coefficient of non-negative values (0 = equal, 1 = concentrated).

    Returns ``0.0`` for an empty or all-zero vector, matching how
    ``delivery_imbalance`` treats episodes with no deliveries.
    """
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return 0.0
    arr = np.clip(arr, 0.0, None)
    total = float(arr.sum())
    if total <= 0.0:
        return 0.0
    sorted_arr = np.sort(arr)
    n = arr.size
    ranks = np.arange(1, n + 1, dtype=np.float64)
    return float(2.0 * (ranks * sorted_arr).sum() / (n * total) - (n + 1.0) / n)


def rollout_episode(
    env: CoopCityEnv,
    act_fn: ActionFn,
    seed: int,
    deadlock_window: int = 20,
) -> dict:
    """Run one deterministic-diagnostic episode and return full telemetry.

    ``act_fn(obs, state) -> actions`` may call a learned agent or a baseline
    policy. ``deadlock_window`` is the number of consecutive no-delivery or
    frozen steps that flags a stall.
    """
    if deadlock_window < 1:
        raise ValueError("deadlock_window must be >= 1")
    obs, state = env.reset(seed=seed)
    rows, cols = env.rows, env.cols
    occupancy = np.zeros((rows, cols), dtype=np.int64)
    blocked_attempts = np.zeros((rows, cols), dtype=np.int64)

    n_agents = env.num_agents
    n_shops = len(env.shops)
    shop_service_steps: list[Optional[int]] = [None] * n_shops
    shop_delivered = np.zeros(n_shops, dtype=np.int64)

    initial_demand = int(env.initial_demand)
    prev_positions = env.agent_pos.copy()
    prev_cargo = env.cargo.copy()
    prev_demand = env.demand.copy()

    def state_key() -> tuple:
        return (
            tuple(int(v) for v in env.agent_pos.reshape(-1)),
            tuple(int(v) for v in env.cargo),
            tuple(int(v) for v in env.demand),
            int(env.pending_demand),
            int(env.arrival_waves_seen),
        )

    seen_states = {state_key(): 0}
    state_cycle = False
    state_repeat_count = 0

    total_return = 0.0
    delivered_total = 0
    pickups_total = 0
    cargo_steps = 0
    no_delivery_streak = 0
    max_no_delivery_streak = 0
    delivery_gap = 0
    max_delivery_gap = 0
    first_delivery_seen = False
    frozen_streak = 0
    max_frozen_streak = 0
    step_records: list[dict] = []
    info: dict = {}

    done = False
    while not done:
        actions = np.asarray(act_fn(obs, state), dtype=np.int64).reshape(-1)
        if actions.shape[0] != n_agents:
            raise ValueError(
                f"act_fn returned {actions.shape[0]} actions for {n_agents} agents"
            )
        obs, state, rewards, dones, info = env.step(actions)
        reward = float(rewards[0])
        step_number = int(info["step"])
        total_return += reward

        positions_after = env.agent_pos.copy()
        cargo_after = env.cargo.copy()
        demand_after = env.demand.copy()

        delivered_step = int(info["delivered"])
        delivered_total += delivered_step
        pickups_step = int(
            np.maximum(cargo_after - prev_cargo, 0).sum()
        )
        pickups_total += pickups_step
        cargo_steps += int(cargo_after.sum())

        delivered_by_shop = np.asarray(
            info.get("delivered_by_shop", np.zeros(n_shops)),
            dtype=np.int64,
        )
        for j in range(n_shops):
            delivered_here = int(delivered_by_shop[j])
            shop_delivered[j] += delivered_here
            # A dynamic-demand arrival re-opens a previously cleared shop;
            # service time refers to the final clearing of its last wave.
            if demand_after[j] > prev_demand[j]:
                shop_service_steps[j] = None
            if delivered_here > 0 and demand_after[j] == 0:
                shop_service_steps[j] = step_number

        # Heatmaps: occupancy after every step; blocked move attempts are
        # actions 1..4 whose truck did not change cell.
        occupancy[positions_after[:, 0], positions_after[:, 1]] += 1
        for i in range(n_agents):
            action = int(actions[i])
            if 1 <= action <= 4 and np.array_equal(
                positions_after[i], prev_positions[i]
            ):
                target = prev_positions[i] + MOVE_DELTAS[action]
                if 0 <= int(target[0]) < rows and 0 <= int(target[1]) < cols:
                    blocked_attempts[int(target[0]), int(target[1])] += 1

        if delivered_step > 0:
            no_delivery_streak = 0
            delivery_gap = 0
            first_delivery_seen = True
        else:
            no_delivery_streak += 1
            max_no_delivery_streak = max(
                max_no_delivery_streak, no_delivery_streak
            )
            if first_delivery_seen:
                delivery_gap += 1
                max_delivery_gap = max(max_delivery_gap, delivery_gap)

        positions_unchanged = bool(
            np.array_equal(positions_after, prev_positions)
        )
        if positions_unchanged and delivered_step == 0:
            frozen_streak += 1
            max_frozen_streak = max(max_frozen_streak, frozen_streak)
        else:
            frozen_streak = 0

        key = state_key()
        if key in seen_states:
            state_cycle = True
            state_repeat_count += 1
        else:
            seen_states[key] = step_number

        step_records.append(
            {
                "step": step_number,
                "actions": [int(a) for a in actions],
                "positions": positions_after.tolist(),
                "cargo": [int(c) for c in cargo_after],
                "demand": [int(d) for d in demand_after],
                "remaining_demand": int(info["remaining_demand"]),
                "pending_demand": int(info.get("pending_demand", 0)),
                "arrived": int(info.get("arrived", 0)),
                "reward": reward,
                "delivered": delivered_step,
                "pickups": pickups_step,
                "blocked": int(info["blocked"]),
                "invalid": int(info["invalid"]),
                "redundant_shop_visits": int(
                    info.get("redundant_shop_visits", 0)
                ),
            }
        )

        prev_positions = positions_after
        prev_cargo = cargo_after
        prev_demand = demand_after
        done = bool(dones[0])

    steps = int(info["step"])
    # If nothing was ever delivered, the whole episode is one delivery gap.
    if not first_delivery_seen:
        max_delivery_gap = max(max_delivery_gap, max_no_delivery_streak)
    end_cargo = int(env.cargo.sum())
    delivered_by_agent = [
        int(v) for v in info.get("episode_delivered_by_agent", np.zeros(n_agents))
    ]
    stalled = max_delivery_gap >= deadlock_window
    frozen = max_frozen_streak >= deadlock_window
    summary = {
        "seed": int(seed),
        "return": total_return,
        "steps": steps,
        "success": bool(info["success"]),
        "initial_demand": initial_demand,
        "delivered": int(delivered_total),
        "delivered_fraction": float(
            delivered_total / max(initial_demand, 1)
        ),
        "delivered_by_agent": delivered_by_agent,
        "delivery_imbalance": (
            float(max(delivered_by_agent) - min(delivered_by_agent))
            if delivered_by_agent
            else 0.0
        ),
        "gini_deliveries": gini(delivered_by_agent),
        "blocked_moves": int(info["blocked_moves"]),
        "invalid_actions": int(info["invalid_actions"]),
        "redundant_shop_visits": int(info["episode_redundant_shop_visits"]),
        "pickups": int(pickups_total),
        "end_cargo": end_cargo,
        "hoarded_crates": end_cargo,
        "hoarding": bool(end_cargo > 0),
        "cargo_steps": int(cargo_steps),
        "avg_cargo_hold_steps": float(
            cargo_steps / max(pickups_total, 1)
        ),
        "pickup_utilization": float(
            delivered_total / max(pickups_total, 1)
        ),
        "shop_service_steps": shop_service_steps,
        "shop_delivered": [int(v) for v in shop_delivered],
        "max_no_delivery_streak": int(max_no_delivery_streak),
        "max_delivery_gap": int(max_delivery_gap),
        "max_frozen_streak": int(max_frozen_streak),
        "state_cycle": bool(state_cycle),
        "state_repeat_count": int(state_repeat_count),
        "stalled": bool(stalled),
        "frozen": bool(frozen),
        "deadlock": bool(stalled or frozen or state_cycle),
        "deadlock_window": int(deadlock_window),
    }
    return {
        "summary": summary,
        "steps": step_records,
        "occupancy": occupancy,
        "blocked_attempts": blocked_attempts,
    }


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    return float(arr.mean()), float(arr.std())


def evaluate_diagnostics(
    env: CoopCityEnv,
    act_fn: ActionFn,
    episodes: int,
    seed_base: int = 1000,
    deadlock_window: int = 20,
) -> dict:
    """Evaluate a policy on held-out seeds with full coordination diagnostics.

    Returns episode-level means/stds (for the numeric keys), pooled boolean
    rates, per-shop service-time statistics, summed occupancy/blocked-attempt
    heatmaps across episodes, per-episode summaries, and per-step telemetry for
    the first episode (``sample_steps``).
    """
    summaries: list[dict] = []
    occupancy = np.zeros((env.rows, env.cols), dtype=np.int64)
    blocked_attempts = np.zeros((env.rows, env.cols), dtype=np.int64)
    sample_steps: list[dict] = []
    for index in range(episodes):
        seed = seed_base + index
        rollout = rollout_episode(
            env, act_fn, seed=seed, deadlock_window=deadlock_window
        )
        summaries.append(rollout["summary"])
        occupancy += rollout["occupancy"]
        blocked_attempts += rollout["blocked_attempts"]
        if index == 0:
            sample_steps = rollout["steps"]

    metrics: dict[str, dict[str, float]] = {}
    for key in EPISODE_METRIC_KEYS:
        values = [float(s[key]) for s in summaries]
        mean, std = _mean_std(values)
        metrics[key] = {"mean": mean, "std": std}

    flags = {
        key: int(sum(1 for s in summaries if s[key]))
        for key in ("stalled", "frozen", "state_cycle", "deadlock", "hoarding")
    }

    shop_service = []
    for j, cell in enumerate(env.shops):
        values = [
            float(s["shop_service_steps"][j])
            for s in summaries
            if s["shop_service_steps"][j] is not None
        ]
        delivered = [float(s["shop_delivered"][j]) for s in summaries]
        shop_service.append(
            {
                "shop": j,
                "cell": [int(cell[0]), int(cell[1])],
                "fulfilled_episodes": len(values),
                "unfulfilled_episodes": episodes - len(values),
                "mean_service_step": float(np.mean(values)) if values else None,
                "median_service_step": (
                    float(np.median(values)) if values else None
                ),
                "mean_delivered": float(np.mean(delivered)) if delivered else 0.0,
            }
        )

    delivered_by_agent_mean = [
        float(
            np.mean([s["delivered_by_agent"][i] for s in summaries])
        )
        for i in range(env.num_agents)
    ]

    total_blocked = int(blocked_attempts.sum())
    flat_order = np.argsort(blocked_attempts.reshape(-1))[::-1]
    top_cells = []
    for flat_index in flat_order[:5]:
        count = int(blocked_attempts.reshape(-1)[flat_index])
        if count <= 0:
            break
        top_cells.append(
            {
                "cell": [
                    int(flat_index // env.cols),
                    int(flat_index % env.cols),
                ],
                "blocked_attempts": count,
                "share": float(count / total_blocked),
            }
        )
    top_cells_blocked = top_cells

    return {
        "episodes": int(episodes),
        "seed_base": int(seed_base),
        "deadlock_window": int(deadlock_window),
        "metrics": metrics,
        "flags": flags,
        "shop_service": shop_service,
        "delivered_by_agent_mean": delivered_by_agent_mean,
        "heatmaps": {
            "occupancy": occupancy.tolist(),
            "blocked_attempts": blocked_attempts.tolist(),
            "total_occupancy": int(occupancy.sum()),
            "total_blocked_attempts": total_blocked,
            "top_blocked_cells": top_cells_blocked,
        },
        "per_episode": [dict(s) for s in summaries],
        "sample_steps": sample_steps,
    }
