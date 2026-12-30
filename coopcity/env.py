"""CoopCity: a cooperative city-logistics testbed for multi-agent RL.

The city is a small road grid with three factories and four shops. A team of
trucks must pick up crates at factories and deliver them to shops before the
episode deadline. All agents receive the same team reward, so the task tests
coordination, routing, and credit assignment.

This module is the *reference* implementation. The Unity ML-Agents scene in
``unity/CoopCity`` mirrors the same observation, action, reward, and episode
semantics so policies and metrics can be compared across the two runtimes.

API (Gymnasium-like but batched over agents)::

    obs, state = env.reset(seed=0)
    obs, state, rewards, dones, info = env.step(actions)

``obs`` has shape ``(num_agents, obs_dim)``, ``state`` has shape
``(state_dim,)``, and ``rewards``/``dones`` have shape ``(num_agents,)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# Actions: stay, north (row - 1), south (row + 1), west (col - 1), east (col + 1),
# interact. Interact is context-sensitive: load at a factory, unload at a shop.
ACTION_NAMES = ("stay", "north", "south", "west", "east", "interact")
NUM_ACTIONS = len(ACTION_NAMES)
MOVE_DELTAS = np.array(
    [[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1], [0, 0]], dtype=np.int64
)

# 12x12 city. '#' is a building block, '.' is road, 'F' is a factory and 'S' is
# a shop. The road network is a full lattice, so every entity is reachable.
DEFAULT_MAP = (
    "############",
    "#..........#",
    "#.##.##.##.#",
    "#.##.##.##.#",
    "#..........#",
    "#.##.##.##.#",
    "#.##.##.##.#",
    "#..........#",
    "#.##.##.##.#",
    "#.##.##.##.#",
    "#..........#",
    "############",
)

# Fixed entity locations on road cells. Keeping the layout fixed makes the
# benchmark reproducible; demand, agent order, and collision tie-breaks are
# randomized per episode.
DEFAULT_FACTORIES = ((1, 4), (1, 7), (4, 1))
DEFAULT_SHOPS = ((10, 4), (10, 7), (7, 10), (4, 10))
DEFAULT_STARTS = ((1, 1), (1, 10), (10, 1))


def make_lattice_map(blocks: int) -> tuple[str, ...]:
    """Square lattice city map with ``blocks`` road lines per axis.

    The side length is ``3 * blocks``: border rows/columns and the 2x2
    building blocks between road lines are walls, while road lines sit at
    rows/columns ``1, 4, 7, ...``. ``blocks=4`` reproduces ``DEFAULT_MAP``
    (12x12 with 4x4 road intersections).
    """
    if blocks < 2:
        raise ValueError("blocks must be >= 2")
    size = 3 * blocks
    road_lines = set(1 + 3 * i for i in range(blocks))
    rows: list[str] = []
    for r in range(size):
        if r == 0 or r == size - 1:
            rows.append("#" * size)
        elif r in road_lines:
            rows.append("#" + "." * (size - 2) + "#")
        else:
            rows.append(
                "".join("." if c in road_lines else "#" for c in range(size))
            )
    return tuple(rows)


# Scaling presets for grid/agent scaling studies. The default preset is
# resolved to CityConfig defaults so the committed benchmark is unchanged.
CITY_PRESETS: dict[str, dict] = {
    "small": {
        "blocks": 3,
        "num_agents": 2,
        "max_steps": 100,
        "factories": ((1, 4), (4, 1)),
        "shops": ((7, 4), (4, 7)),
        "starts": ((1, 1), (7, 7)),
    },
    "default": {
        "blocks": 4,
        "num_agents": 3,
        "max_steps": 120,
        "factories": DEFAULT_FACTORIES,
        "shops": DEFAULT_SHOPS,
        "starts": DEFAULT_STARTS,
    },
    "large": {
        "blocks": 5,
        "num_agents": 4,
        "max_steps": 180,
        "factories": ((1, 4), (1, 10), (4, 1), (10, 1)),
        "shops": ((13, 4), (13, 10), (7, 13), (10, 13), (13, 13)),
        "starts": ((1, 1), (1, 13), (13, 1), (13, 13)),
    },
    "xlarge": {
        "blocks": 6,
        "num_agents": 5,
        "max_steps": 240,
        "factories": ((1, 4), (1, 10), (1, 16), (4, 1), (10, 1)),
        "shops": ((16, 4), (16, 10), (16, 16), (7, 16), (13, 16), (16, 13)),
        "starts": ((1, 1), (1, 7), (1, 16), (16, 1), (16, 16)),
    },
}


def city_preset_kwargs(name: str) -> dict:
    """Return ``CityConfig`` keyword arguments for a layout preset."""
    if name == "default":
        return {}
    if name not in CITY_PRESETS:
        raise ValueError(
            f"unknown city preset {name!r}; choose from {sorted(CITY_PRESETS)}"
        )
    preset = CITY_PRESETS[name]
    return {
        "num_agents": int(preset["num_agents"]),
        "max_steps": int(preset["max_steps"]),
        "map_rows": make_lattice_map(int(preset["blocks"])),
        "factories": tuple(preset["factories"]),
        "shops": tuple(preset["shops"]),
        "starts": tuple(preset["starts"]),
    }


@dataclass
class CityConfig:
    """Configuration shared by the Python twin and the Unity scene."""

    num_agents: int = 3
    capacity: int = 2
    max_steps: int = 120
    shop_demand_min: int = 1
    shop_demand_max: int = 3
    delivery_reward: float = 1.0
    pickup_reward: float = 0.1
    step_penalty: float = 0.005
    invalid_penalty: float = 0.02
    shaping_coef: float = 0.03
    completion_bonus: float = 2.0
    seed: int = 0
    map_rows: tuple[str, ...] = field(default=DEFAULT_MAP)
    factories: tuple[tuple[int, int], ...] = field(default=DEFAULT_FACTORIES)
    shops: tuple[tuple[int, int], ...] = field(default=DEFAULT_SHOPS)
    starts: tuple[tuple[int, int], ...] = field(default=DEFAULT_STARTS)
    # Research ablation: zero the four context flags and the two nearest-target
    # offset entries (indices 3-8), matching the information of the earlier
    # 29-float observation while keeping the network input width fixed.
    context_features: bool = True
    # M4-lite research knobs. Empty tuples mean homogeneous defaults: every
    # truck has ``capacity`` and moves one cell per step. Supplying a per-agent
    # tuple enables heterogeneous fleets and appends two fleet features to the
    # observation (own capacity / max capacity, own speed / max speed).
    agent_capacities: tuple[int, ...] = ()
    agent_speeds: tuple[int, ...] = ()
    # M4-lite dynamic demand: every ``demand_arrival_interval`` steps, for
    # ``demand_arrival_waves`` waves, add a random total in
    # [``demand_arrival_min``, ``demand_arrival_max``] crates distributed
    # uniformly at random across shops. Zero waves keeps demand static.
    demand_arrival_interval: int = 0
    demand_arrival_waves: int = 0
    demand_arrival_min: int = 1
    demand_arrival_max: int = 2

    def __post_init__(self) -> None:
        if len(self.starts) < self.num_agents:
            raise ValueError("starts must provide at least num_agents cells")
        if len(self.map_rows) != len(self.map_rows[0]):
            raise ValueError("map_rows must be square in this benchmark")
        if self.capacity < 1:
            raise ValueError("capacity must be >= 1")
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if self.agent_capacities:
            if len(self.agent_capacities) != self.num_agents:
                raise ValueError(
                    "agent_capacities must be empty or have num_agents entries"
                )
            if any(int(value) < 1 for value in self.agent_capacities):
                raise ValueError("agent_capacities entries must be >= 1")
        if self.agent_speeds:
            if len(self.agent_speeds) != self.num_agents:
                raise ValueError(
                    "agent_speeds must be empty or have num_agents entries"
                )
            if any(int(value) < 1 for value in self.agent_speeds):
                raise ValueError("agent_speeds entries must be >= 1")
        if self.demand_arrival_waves < 0:
            raise ValueError("demand_arrival_waves must be >= 0")
        if self.demand_arrival_interval < 0:
            raise ValueError("demand_arrival_interval must be >= 0")
        if (
            self.demand_arrival_min < 0
            or self.demand_arrival_max < self.demand_arrival_min
        ):
            raise ValueError(
                "demand arrivals require 0 <= min <= max"
            )
        if self.demand_arrival_waves > 0:
            if self.demand_arrival_interval < 1:
                raise ValueError(
                    "demand_arrival_interval must be >= 1 when waves > 0"
                )
            if self.demand_arrival_max < 1:
                raise ValueError(
                    "demand_arrival_max must be >= 1 when waves > 0"
                )
            if (
                self.demand_arrival_waves * self.demand_arrival_interval
                >= self.max_steps
            ):
                raise ValueError(
                    "last demand arrival must occur before max_steps"
                )
        elif self.demand_arrival_interval != 0:
            raise ValueError(
                "demand_arrival_interval requires demand_arrival_waves > 0"
            )


class CoopCityEnv:
    """Cooperative city-logistics environment with shared team rewards."""

    def __init__(self, config: Optional[CityConfig] = None, **kwargs) -> None:
        self.cfg = config or CityConfig(**kwargs)
        self.rows = len(self.cfg.map_rows)
        self.cols = len(self.cfg.map_rows[0])
        self.walkable = np.array(
            [[ch != "#" for ch in row] for row in self.cfg.map_rows], dtype=bool
        )
        self.factories = tuple(self.cfg.factories)
        self.shops = tuple(self.cfg.shops)
        self.num_agents = self.cfg.num_agents
        if self.cfg.agent_capacities:
            self.capacities = np.asarray(
                self.cfg.agent_capacities, dtype=np.int64
            )
        else:
            self.capacities = np.full(
                self.num_agents, int(self.cfg.capacity), dtype=np.int64
            )
        if self.cfg.agent_speeds:
            self.speeds = np.asarray(self.cfg.agent_speeds, dtype=np.int64)
        else:
            self.speeds = np.ones(self.num_agents, dtype=np.int64)
        # Extra observation features are enabled only when a heterogeneous
        # fleet tuple is supplied, so the default observation stays 35 floats.
        self.fleet_features = bool(
            self.cfg.agent_capacities or self.cfg.agent_speeds
        )
        self.max_capacity = int(self.capacities.max())
        self.max_speed = int(self.speeds.max())

        # Validate entities and starts.
        for cell in (*self.factories, *self.shops, *self.cfg.starts):
            if not self.is_walkable(cell):
                raise ValueError(f"entity/start cell {cell} is not walkable")

        self.obs_dim = self._observation_size()
        self.state_dim = self.num_agents * self.obs_dim + len(self.shops) + 1
        # A shop can receive every arrival crate in the worst case; normalise
        # observations by that bound so the default value is unchanged.
        self.max_demand = int(self.cfg.shop_demand_max) + (
            int(self.cfg.demand_arrival_waves)
            * max(0, int(self.cfg.demand_arrival_max))
            if self.cfg.demand_arrival_waves > 0
            else 0
        )

        self._rng = np.random.default_rng(self.cfg.seed)
        self.agent_pos = np.zeros((self.num_agents, 2), dtype=np.int64)
        self.cargo = np.zeros(self.num_agents, dtype=np.int64)
        self.demand = np.zeros(len(self.shops), dtype=np.int64)
        self.initial_demand = 0
        self._arrival_schedule = np.zeros((0, len(self.shops)), dtype=np.int64)
        self._next_arrival_wave = 0
        self._pending_demand = 0
        self.step_count = 0
        self.done = False
        self._episode = 0
        # Cumulative coordination telemetry for the current episode.
        self.delivered_by_agent = np.zeros(self.num_agents, dtype=np.int64)
        self.blocked_moves = 0
        self.invalid_actions = 0
        self.redundant_shop_visits = 0

    # ------------------------------------------------------------------ geometry
    def is_walkable(self, cell: tuple[int, int]) -> bool:
        r, c = int(cell[0]), int(cell[1])
        return 0 <= r < self.rows and 0 <= c < self.cols and bool(self.walkable[r, c])

    def is_occupied(self, cell: tuple[int, int], agent_index: int) -> bool:
        for j in range(self.num_agents):
            if j == agent_index:
                continue
            if tuple(self.agent_pos[j]) == (int(cell[0]), int(cell[1])):
                return True
        return False

    def _shop_index(self, cell: tuple[int, int]) -> int:
        try:
            return self.shops.index(cell)
        except ValueError:
            return -1

    @staticmethod
    def _manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
        return abs(int(a[0]) - int(b[0])) + abs(int(a[1]) - int(b[1]))

    # ------------------------------------------------------------------- spaces
    def _observation_size(self) -> int:
        # own row/col/cargo, four context flags, nearest-target offset,
        # factory offsets, shop offsets+demand, other-agent offsets+cargo,
        # step fraction, remaining-demand fraction, and (only for a
        # heterogeneous fleet config) own capacity/speed fractions.
        base = (
            9
            + 2 * len(self.factories)
            + 3 * len(self.shops)
            + 3 * (self.num_agents - 1)
            + 2
        )
        return base + (2 if self.fleet_features else 0)

    def observation(self, agent_index: int) -> np.ndarray:
        r, c = int(self.agent_pos[agent_index][0]), int(self.agent_pos[agent_index][1])
        pos = (r, c)
        denom_r = max(self.rows - 1, 1)
        denom_c = max(self.cols - 1, 1)
        at_factory = pos in self.factories
        shop_index = self._shop_index(pos)
        at_shop = shop_index >= 0
        can_pickup = at_factory and self.cargo[agent_index] < self.capacities[agent_index]
        can_deliver = (
            at_shop
            and self.cargo[agent_index] > 0
            and self.demand[shop_index] > 0
        )
        if self.cfg.context_features:
            target = self._target(agent_index)
            if target is None:
                target_dr, target_dc = 0.0, 0.0
            else:
                target_dr = (target[0] - r) / denom_r
                target_dc = (target[1] - c) / denom_c
            context: list[float] = [
                float(at_factory),
                float(at_shop),
                float(can_pickup),
                float(can_deliver),
                target_dr,
                target_dc,
            ]
        else:
            context = [0.0] * 6
        parts: list[float] = [
            r / denom_r,
            c / denom_c,
            self.cargo[agent_index] / self.capacities[agent_index],
            *context,
        ]
        for fr, fc in self.factories:
            parts.extend(((fr - r) / denom_r, (fc - c) / denom_c))
        for j, (sr, sc) in enumerate(self.shops):
            parts.extend(
                (
                    (sr - r) / denom_r,
                    (sc - c) / denom_c,
                    self.demand[j] / max(self.max_demand, 1),
                )
            )
        for j in range(self.num_agents):
            if j == agent_index:
                continue
            orow, ocol = self.agent_pos[j]
            parts.extend(
                (
                    (orow - r) / denom_r,
                    (ocol - c) / denom_c,
                    self.cargo[j] / self.capacities[j],
                )
            )
        parts.append(self.step_count / self.cfg.max_steps)
        parts.append(self.remaining_demand / max(self.initial_demand, 1))
        if self.fleet_features:
            parts.append(
                float(self.capacities[agent_index]) / max(self.max_capacity, 1)
            )
            parts.append(
                float(self.speeds[agent_index]) / max(self.max_speed, 1)
            )
        return np.asarray(parts, dtype=np.float32)

    def observations(self) -> np.ndarray:
        return np.stack([self.observation(i) for i in range(self.num_agents)])

    def global_state(self) -> np.ndarray:
        return np.concatenate(
            [
                self.observations().reshape(-1),
                self.demand.astype(np.float32) / max(self.max_demand, 1),
                np.asarray([self.step_count / self.cfg.max_steps], dtype=np.float32),
            ]
        ).astype(np.float32)

    @property
    def remaining_demand(self) -> int:
        """Active plus not-yet-arrived demand (equal to active by default)."""
        return int(self.demand.sum()) + int(self._pending_demand)

    @property
    def active_demand(self) -> int:
        """Demand currently visible at shops."""
        return int(self.demand.sum())

    @property
    def pending_demand(self) -> int:
        """Crates scheduled to arrive in future waves."""
        return int(self._pending_demand)

    @property
    def arrival_waves_seen(self) -> int:
        """Number of dynamic-demand waves that have arrived so far."""
        return int(self._next_arrival_wave)

    def _sample_arrival_schedule(self) -> np.ndarray:
        """Pre-sample each wave's crate counts per shop from the RNG."""
        waves = int(self.cfg.demand_arrival_waves)
        schedule = np.zeros((waves, len(self.shops)), dtype=np.int64)
        for wave in range(waves):
            total = int(
                self._rng.integers(
                    int(self.cfg.demand_arrival_min),
                    int(self.cfg.demand_arrival_max) + 1,
                )
            )
            if total > 0:
                picks = self._rng.integers(
                    0, len(self.shops), size=total, dtype=np.int64
                )
                schedule[wave] = np.bincount(
                    picks, minlength=len(self.shops)
                )
        return schedule

    # ------------------------------------------------------------------ episodes
    def reset(self, seed: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._episode += 1
        self.demand = self._rng.integers(
            self.cfg.shop_demand_min,
            self.cfg.shop_demand_max + 1,
            size=len(self.shops),
            dtype=np.int64,
        )
        if self.cfg.demand_arrival_waves > 0:
            self._arrival_schedule = self._sample_arrival_schedule()
            self._pending_demand = int(self._arrival_schedule.sum())
        else:
            self._arrival_schedule = np.zeros(
                (0, len(self.shops)), dtype=np.int64
            )
            self._pending_demand = 0
        self._next_arrival_wave = 0
        self.initial_demand = int(self.demand.sum()) + int(self._pending_demand)
        self.agent_pos = np.asarray(self.cfg.starts[: self.num_agents], dtype=np.int64)
        self.cargo = np.zeros(self.num_agents, dtype=np.int64)
        self.step_count = 0
        self.done = False
        self.delivered_by_agent = np.zeros(self.num_agents, dtype=np.int64)
        self.blocked_moves = 0
        self.invalid_actions = 0
        self.redundant_shop_visits = 0
        return self.observations(), self.global_state()

    def _target_cells(self, agent_index: int) -> list[tuple[int, int]]:
        """Cells that currently count as sensible targets for potential shaping."""
        if self.cargo[agent_index] > 0:
            return [
                self.shops[j] for j in range(len(self.shops)) if self.demand[j] > 0
            ]
        return list(self.factories)

    def _target(self, agent_index: int) -> Optional[tuple[int, int]]:
        """Nearest sensible target: a demanding shop if loaded, else a factory."""
        candidates = self._target_cells(agent_index)
        if not candidates:
            return None
        pos = tuple(self.agent_pos[agent_index])
        return min(candidates, key=lambda cell: self._manhattan(pos, cell))

    def _target_distance(
        self, agent_index: int, cells: list[tuple[int, int]]
    ) -> Optional[int]:
        if not cells:
            return None
        pos = tuple(self.agent_pos[agent_index])
        return min(self._manhattan(pos, cell) for cell in cells)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
        actions = np.asarray(actions, dtype=np.int64).reshape(-1)
        if actions.shape[0] != self.num_agents:
            raise ValueError(
                f"expected {self.num_agents} actions, got {actions.shape[0]}"
            )
        if self.done:
            raise RuntimeError("step() called on a finished episode; call reset()")

        team_reward = 0.0
        delivered = 0
        blocked = 0
        invalid = 0
        redundant_shop_visits = 0
        delivered_by_agent = np.zeros(self.num_agents, dtype=np.int64)
        delivered_by_shop = np.zeros(len(self.shops), dtype=np.int64)

        # Shaping uses the target set that was relevant *before* the action,
        # so picking up or delivering does not itself create a potential jump.
        # The distance is to the nearest cell in that set, which avoids
        # arbitrary tie-breaking between equidistant targets.
        target_sets = [self._target_cells(i) for i in range(self.num_agents)]
        old_distances = [
            self._target_distance(i, target_sets[i])
            for i in range(self.num_agents)
        ]

        # Resolve movements in a random order without ever allowing two agents
        # to share a cell. Every current position is treated as occupied; an
        # accepted mover vacates its old cell, and a blocked mover keeps its
        # cell occupied. This allows a following move only if the leading
        # agent has already moved out in this step.
        moving = [i for i, a in enumerate(actions) if 1 <= int(a) <= 4]
        occupied = {
            (int(self.agent_pos[i][0]), int(self.agent_pos[i][1]))
            for i in range(self.num_agents)
        }
        order = self._rng.permutation(len(moving)) if moving else []
        for order_index in order:
            i = moving[int(order_index)]
            delta = MOVE_DELTAS[int(actions[i])]
            old_cell = (int(self.agent_pos[i][0]), int(self.agent_pos[i][1]))
            current = old_cell
            moves_made = 0
            # A speed-s truck advances up to s cells in one straight line and
            # stops before the first wall/occupied cell. A move is penalised
            # only when no cell at all can be entered (identical to the
            # one-cell rule when speeds are all 1).
            for _ in range(int(self.speeds[i])):
                target = (
                    current[0] + int(delta[0]),
                    current[1] + int(delta[1]),
                )
                if not self.is_walkable(target) or target in occupied:
                    break
                occupied.discard(current)
                occupied.add(target)
                current = target
                moves_made += 1
                # Count entries onto a shop that no longer has any demand
                # (before interactions are resolved).
                shop_index = self._shop_index(target)
                if shop_index >= 0 and int(self.demand[shop_index]) == 0:
                    redundant_shop_visits += 1
            if moves_made > 0:
                self.agent_pos[i] = current
            else:
                blocked += 1
                team_reward -= self.cfg.invalid_penalty

        # Interact and stay actions.
        for i, action in enumerate(actions):
            action = int(action)
            pos = (int(self.agent_pos[i][0]), int(self.agent_pos[i][1]))
            if action == 5:
                if pos in self.factories:
                    if self.cargo[i] < self.capacities[i]:
                        self.cargo[i] += 1
                        team_reward += self.cfg.pickup_reward
                    else:
                        invalid += 1
                        team_reward -= self.cfg.invalid_penalty
                elif pos in self.shops:
                    shop_index = self.shops.index(pos)
                    if self.cargo[i] > 0 and self.demand[shop_index] > 0:
                        amount = int(
                            min(self.cargo[i], self.demand[shop_index])
                        )
                        self.cargo[i] -= amount
                        self.demand[shop_index] -= amount
                        delivered += amount
                        delivered_by_agent[i] += amount
                        delivered_by_shop[shop_index] += amount
                        team_reward += self.cfg.delivery_reward * amount
                    else:
                        invalid += 1
                        team_reward -= self.cfg.invalid_penalty
                else:
                    invalid += 1
                    team_reward -= self.cfg.invalid_penalty
            elif action < 0 or action >= NUM_ACTIONS:
                raise ValueError(f"invalid action {action}")

        # Dynamic demand arrivals happen after deliveries at the same step.
        next_step = self.step_count + 1
        arrived = 0
        if (
            self.cfg.demand_arrival_waves > 0
            and self._next_arrival_wave < int(self.cfg.demand_arrival_waves)
            and next_step
            == (self._next_arrival_wave + 1)
            * int(self.cfg.demand_arrival_interval)
        ):
            wave = self._arrival_schedule[self._next_arrival_wave]
            self.demand += wave
            self._pending_demand -= int(wave.sum())
            self._next_arrival_wave += 1
            arrived = int(wave.sum())

        # Distance shaping toward the pre-action target set, shared by the team.
        if self.cfg.shaping_coef:
            for i in range(self.num_agents):
                old_distance = old_distances[i]
                if old_distance is None:
                    continue
                new_distance = self._target_distance(i, target_sets[i])
                if new_distance is None:
                    continue
                team_reward += self.cfg.shaping_coef * (
                    old_distance - new_distance
                )

        # Time cost, applied once per agent per environment step.
        team_reward -= self.cfg.step_penalty * self.num_agents

        self.step_count = next_step
        self.delivered_by_agent += delivered_by_agent
        self.blocked_moves += blocked
        self.invalid_actions += invalid
        self.redundant_shop_visits += redundant_shop_visits
        if self.remaining_demand == 0:
            team_reward += self.cfg.completion_bonus
            self.done = True
        elif self.step_count >= self.cfg.max_steps:
            self.done = True

        rewards = np.full(self.num_agents, team_reward, dtype=np.float32)
        dones = np.full(self.num_agents, self.done, dtype=np.float32)
        info = {
            "step": self.step_count,
            "delivered": delivered,
            "blocked": blocked,
            "invalid": invalid,
            "redundant_shop_visits": redundant_shop_visits,
            "remaining_demand": self.remaining_demand,
            "initial_demand": self.initial_demand,
            "success": bool(self.remaining_demand == 0),
            "agent_positions": self.agent_pos.copy(),
            "cargo": self.cargo.copy(),
            "demand": self.demand.copy(),
            "delivered_by_agent": delivered_by_agent.copy(),
            "episode_delivered_by_agent": self.delivered_by_agent.copy(),
            "delivered_by_shop": delivered_by_shop.copy(),
            "active_demand": self.active_demand,
            "pending_demand": self.pending_demand,
            "arrived": arrived,
            "arrival_waves_seen": int(self._next_arrival_wave),
            "capacities": self.capacities.copy(),
            "speeds": self.speeds.copy(),
            "blocked_moves": self.blocked_moves,
            "invalid_actions": self.invalid_actions,
            "episode_redundant_shop_visits": self.redundant_shop_visits,
        }
        return self.observations(), self.global_state(), rewards, dones, info

    # ------------------------------------------------------------------- debug
    def render(self) -> str:
        """Return an ASCII view of the city (useful for debugging and tests)."""
        grid = [list(row) for row in self.cfg.map_rows]
        for j, (r, c) in enumerate(self.shops):
            grid[r][c] = str(min(self.demand[j], 9))
        for r, c in self.factories:
            grid[r][c] = "F"
        for i, (r, c) in enumerate(self.agent_pos):
            grid[r][c] = "T" if self.cargo[i] == 0 else "t"
        return "\n".join("".join(row) for row in grid)


def make_env(**kwargs) -> CoopCityEnv:
    """Convenience factory used by scripts and tests."""
    return CoopCityEnv(CityConfig(**kwargs))
