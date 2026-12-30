"""Reference policies for CoopCity: random, greedy and reservation greedy.

``greedy_action`` is the simple nearest-target heuristic and is mirrored by
``DeliveryAgent.Heuristic`` in the Unity scene. ``reservation_greedy_action``
is a stronger *centralised* hand-coded heuristic for the Python twin: trucks
reserve shop demand and factory slots, move in a fixed priority order, and
lower-priority trucks step aside when they block a higher-priority route.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .env import ACTION_NAMES, MOVE_DELTAS, CoopCityEnv

# Action indices (kept explicit for readability).
STAY, NORTH, SOUTH, WEST, EAST, INTERACT = range(6)
MOVE_ACTIONS = (NORTH, SOUTH, WEST, EAST)
_INF_DIST = 10**9


def random_action(env: CoopCityEnv, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Uniformly random actions for every agent."""
    rng = rng or np.random.default_rng()
    return rng.integers(0, len(ACTION_NAMES), size=env.num_agents)


def _manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(int(a[0]) - int(b[0])) + abs(int(a[1]) - int(b[1]))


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


def _neighbour(
    env: CoopCityEnv,
    origin: tuple[int, int],
    target: Optional[tuple[int, int]],
) -> Optional[tuple[int, int, tuple[int, int]]]:
    """Best walkable neighbour toward ``target``, ignoring other trucks.

    Returns ``(distance, action, cell)`` or ``None`` when no neighbour gets
    strictly closer to the target.
    """
    if target is None or origin == target:
        return None
    best: Optional[tuple[tuple[int, int], int, tuple[int, int]]] = None
    for action in MOVE_ACTIONS:
        delta = MOVE_DELTAS[action]
        cell = (origin[0] + int(delta[0]), origin[1] + int(delta[1]))
        if not env.is_walkable(cell):
            continue
        key = (_manhattan(cell, target), action)
        if best is None or key < best[0]:
            best = (key, action, cell)
    if best is None or best[0][0] >= _manhattan(origin, target):
        return None
    return best[0][0], best[1], best[2]


def _reservation_targets(
    env: CoopCityEnv,
    pos: list[tuple[int, int]],
    cargo: list[int],
    demand: list[int],
) -> list[Optional[tuple[int, int]]]:
    """Assign targets with reservations (loaded: shop demand, empty: factory)."""
    n = env.num_agents
    targets: list[Optional[tuple[int, int]]] = [None] * n

    # Loaded trucks claim unreserved shop demand, closest trucks first. A truck
    # already standing on a demanding shop is distance zero and therefore gets
    # the reservation before any truck still driving toward it.
    reserved_shop = [0] * len(env.shops)
    loaded = [i for i in range(n) if cargo[i] > 0]

    def shop_options(i: int) -> list[tuple[int, int]]:
        return [
            (_manhattan(pos[i], shop), j)
            for j, shop in enumerate(env.shops)
            if demand[j] - reserved_shop[j] > 0
        ]

    for i in sorted(loaded, key=lambda i: (min((d for d, _ in shop_options(i)), default=_INF_DIST), i)):
        options = shop_options(i)
        if options:
            _, j = min(options)
            targets[i] = env.shops[j]
            reserved_shop[j] += min(cargo[i], demand[j] - reserved_shop[j])

    # Empty trucks claim distinct factories where possible, closest first; a
    # truck already at a factory with room stays there to load.
    reserved_factory: set[int] = set()
    empty = [i for i in range(n) if cargo[i] == 0]

    def factory_options(i: int) -> list[tuple[int, int]]:
        options = [
            (_manhattan(pos[i], factory), f)
            for f, factory in enumerate(env.factories)
            if f not in reserved_factory
        ]
        if not options:
            options = [
                (_manhattan(pos[i], factory), f)
                for f, factory in enumerate(env.factories)
            ]
        return options

    for i in sorted(empty, key=lambda i: (min(d for d, _ in factory_options(i)), i)):
        if pos[i] in env.factories and cargo[i] < int(env.capacities[i]):
            targets[i] = pos[i]
            reserved_factory.add(env.factories.index(pos[i]))
            continue
        _, f = min(factory_options(i))
        targets[i] = env.factories[f]
        reserved_factory.add(f)

    return targets


def reservation_greedy_action(env: CoopCityEnv) -> np.ndarray:
    """Centralised reservation-aware greedy heuristic.

    Compared with :func:`greedy_action`, this baseline:

    1. reserves shop demand for loaded trucks (proximity order) so two trucks
       do not chase the same last crate, and reserves distinct factories for
       empty trucks;
    2. plans moves sequentially in priority order (loaded trucks first, then
       closer trucks, then lower agent index);
    3. never enters a cell occupied at the start of the step or already claimed
       by a higher-priority mover, so blocked moves are avoided; and
    4. makes a lower-priority truck that blocks a higher-priority mover step
       aside to a free neighbour (the yield obligation cascades down a blocked
       corridor).

    It sees global state (positions, cargo and demand of all trucks) and is
    only a classical baseline for the Python twin; the Unity scene's manual
    play heuristic implements the simpler :func:`greedy_action`.
    """
    n = env.num_agents
    pos = [tuple(int(v) for v in env.agent_pos[i]) for i in range(n)]
    cargo = [int(env.cargo[i]) for i in range(n)]
    demand = [int(d) for d in env.demand]
    targets = _reservation_targets(env, pos, cargo, demand)

    def target_dist(i: int, cell: tuple[int, int]) -> int:
        target = targets[i]
        return _manhattan(cell, target) if target is not None else _INF_DIST

    # Priority: loaded before empty, then closer to target, then lower index.
    order = sorted(
        range(n),
        key=lambda i: (0 if cargo[i] > 0 else 1, target_dist(i, pos[i]), i),
    )
    rank = {agent: r for r, agent in enumerate(order)}
    desired = {
        i: _neighbour(env, pos[i], targets[i]) for i in range(n)
    }

    actions = [STAY] * n
    final: dict[int, tuple[int, int]] = {}
    occupied_now = set(pos)
    pos_to_agent = {cell: i for i, cell in enumerate(pos)}
    claimed: set[tuple[int, int]] = set()
    must_yield: set[int] = set()

    def free_moves(
        i: int, origin: tuple[int, int]
    ) -> list[tuple[int, tuple[int, int]]]:
        """Walkable neighbours not occupied now nor claimed by planned movers."""
        moves: list[tuple[int, tuple[int, int]]] = []
        for action in MOVE_ACTIONS:
            delta = MOVE_DELTAS[action]
            cell = (origin[0] + int(delta[0]), origin[1] + int(delta[1]))
            if not env.is_walkable(cell):
                continue
            if cell in occupied_now or cell in claimed:
                continue
            moves.append((action, cell))
        moves.sort(key=lambda m: (target_dist(i, m[1]), m[0]))
        return moves

    for i in order:
        cur = pos[i]
        target = targets[i]

        if target is not None and cur == target:
            if cur in env.shops:
                shop_index = env.shops.index(cur)
                actions[i] = (
                    INTERACT if cargo[i] > 0 and demand[shop_index] > 0 else STAY
                )
            elif cur in env.factories:
                actions[i] = INTERACT if cargo[i] < int(env.capacities[i]) else STAY
            final[i] = cur
            continue

        moves = free_moves(i, cur)
        cur_dist = target_dist(i, cur)
        progress = [m for m in moves if target_dist(i, m[1]) < cur_dist]

        if target is not None and progress and i not in must_yield:
            action, cell = progress[0]
            actions[i] = action
            final[i] = cell
            claimed.add(cell)
            continue

        if i in must_yield and moves:
            # Step aside to the free neighbour farthest from our own target.
            # Idle trucks (no target) simply take the first free neighbour.
            if target is None:
                action, cell = moves[0]
            else:
                action, cell = min(moves, key=lambda m: (-target_dist(i, m[1]), m[0]))
            actions[i] = action
            final[i] = cell
            claimed.add(cell)
            continue

        # Stay put. If a lower-priority truck occupies the cell we wanted, it
        # owes us a yield; if we ourselves must yield but are boxed in, push
        # that obligation down to lower-priority neighbours too.
        actions[i] = STAY
        final[i] = cur
        wanted = desired[i]
        if wanted is not None:
            blocker = pos_to_agent.get(wanted[2])
            if blocker is not None and rank[blocker] > rank[i]:
                must_yield.add(blocker)
        if i in must_yield and not moves:
            for action in MOVE_ACTIONS:
                delta = MOVE_DELTAS[action]
                cell = (cur[0] + int(delta[0]), cur[1] + int(delta[1]))
                blocker = pos_to_agent.get(cell)
                if blocker is not None and rank[blocker] > rank[i]:
                    must_yield.add(blocker)

    return np.asarray(actions, dtype=np.int64)
