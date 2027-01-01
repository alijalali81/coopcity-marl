"""Hierarchical coordination for CoopCity: a dispatcher and navigating workers.

M6 studies a two-level controller on the discrete Python twin:

* a **dispatcher** assigns every truck a target shop at each environment step;
* a **worker** policy, conditioned on that assignment, chooses the low-level
  six CoopCity actions (navigate, pick up at a factory, deliver at the assigned
  shop, or wait).

The dispatcher action is the shop index ``0..num_shops-1`` for each truck.
Workers first load at a factory when empty and then follow the assigned shop;
their action mask additionally forbids unloading at any shop other than the
assigned one, while retaining the conservative movement mask from
:mod:`coopcity.masking`.  The dispatcher sees the global state plus the current
assignment one-hot vector.

Training is two-stage and budget-matched with the flat studies:

1. **Worker stage** -- train target-conditioned workers with MAPPO against a
   sticky greedy reservation dispatcher (``worker_updates`` PPO updates).
2. **Dispatcher stage** -- freeze the deterministic worker and train the
   dispatcher with PPO over team rewards while the environment rolls out
   (``dispatcher_updates`` PPO updates).  The dispatcher actor is warm-started
   with behaviour cloning on greedy-labelled states collected during the
   worker rollouts (``bc_steps`` / ``bc_epochs``), then fine-tuned with PPO.

With the study defaults ``750 + 750`` updates x 256 steps this is 384,000
environment steps per seed, the same budget as the flat benchmarks.  The final
checkpoint holds both components and lets evaluation compare the learned
dispatcher against the greedy dispatcher with the *same* workers.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .env import NUM_ACTIONS, CityConfig, CoopCityEnv
from .mappo import Critic, MAPPO, MAPPOConfig, RolloutBuffer, _orthogonal
from .masking import action_mask


@dataclass
class HierarchyConfig:
    """Dimensions and PPO hyper-parameters for the two-level controller."""

    num_agents: int
    obs_dim: int
    state_dim: int
    num_shops: int
    n_actions: int = NUM_ACTIONS
    hidden: int = 128
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    lr: float = 3e-4
    rollout_steps: int = 256
    ppo_epochs: int = 4
    minibatch_size: int = 256
    max_grad_norm: float = 0.5
    assigned_feature_dim: int = 4

    @property
    def worker_obs_dim(self) -> int:
        return int(self.obs_dim) + int(self.assigned_feature_dim)

    @property
    def dispatcher_obs_dim(self) -> int:
        return int(self.state_dim) + int(self.num_agents) * int(self.num_shops)


# --------------------------------------------------------------------- helpers
def _manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(int(a[0]) - int(b[0])) + abs(int(a[1]) - int(b[1]))


def greedy_dispatch(
    env: CoopCityEnv, current: Optional[np.ndarray] = None
) -> np.ndarray:
    """Sticky reservation greedy shop assignment.

    Trucks keep their current shop while it still has active demand.  Newly
    assigned (or invalidated) trucks are handled loaded-first; each claims the
    closest shop that still has unreserved demand and reserves up to its
    capacity (or loaded cargo) there so other trucks spread across shops.  If
    no active demand exists at all, trucks keep/choose a nearest shop so the
    policy always has a valid target.
    """
    n = int(env.num_agents)
    shops = len(env.shops)
    demand = np.asarray(env.demand, dtype=np.int64)
    assignments = np.full(n, -1, dtype=np.int64)
    if current is not None:
        previous = np.asarray(current, dtype=np.int64).reshape(-1)
        if previous.size == n:
            for i in range(n):
                shop = int(previous[i])
                if 0 <= shop < shops and int(demand[shop]) > 0:
                    assignments[i] = shop

    reserved = np.zeros(shops, dtype=np.int64)
    for i in range(n):
        shop = int(assignments[i])
        if shop >= 0:
            want = max(int(env.cargo[i]), 1)
            reserved[shop] += min(int(demand[shop]) - int(reserved[shop]), want)

    unassigned = [i for i in range(n) if assignments[i] < 0]
    unassigned.sort(key=lambda i: (0 if int(env.cargo[i]) > 0 else 1, i))
    for i in unassigned:
        pos = (int(env.agent_pos[i][0]), int(env.agent_pos[i][1]))
        options = [
            j
            for j in range(shops)
            if int(demand[j]) - int(reserved[j]) > 0
        ]
        if not options:
            options = [j for j in range(shops) if int(demand[j]) > 0]
        if not options:
            options = list(range(shops))
        shop = min(
            options,
            key=lambda j: (
                _manhattan(pos, env.shops[j])
                if int(demand[j]) > 0
                else 10**6 + _manhattan(pos, env.shops[j]),
                j,
            ),
        )
        assignments[i] = shop
        if int(demand[shop]) > 0:
            want = max(int(env.cargo[i]), int(env.capacities[i]))
            reserved[shop] += min(
                max(int(demand[shop]) - int(reserved[shop]), 0), want
            )
    return assignments.astype(np.int64)


def worker_observation(
    env: CoopCityEnv,
    assignments: np.ndarray,
    base_obs: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Per-agent observation augmented with the assigned shop features.

    Four features are appended to the environment observation:
    normalised row/col offset to the assigned shop, assigned shop demand
    normalised by ``max_demand``, and whether the truck is standing on the
    assigned shop.  ``base_obs`` can pass the environment observation already
    returned by ``reset``/``step`` to avoid rebuilding it.
    """
    assign = np.asarray(assignments, dtype=np.int64).reshape(-1)
    if assign.size != env.num_agents:
        raise ValueError(
            f"expected {env.num_agents} assignments, got {assign.size}"
        )
    if np.any((assign < 0) | (assign >= len(env.shops))):
        raise ValueError("assignment shop index out of range")
    if base_obs is None:
        base = env.observations().astype(np.float32)
    else:
        base = np.asarray(base_obs, dtype=np.float32)
        if base.shape != (env.num_agents, env.obs_dim):
            raise ValueError(
                f"base_obs shape {base.shape} does not match "
                f"({env.num_agents}, {env.obs_dim})"
            )
    shop_pos = np.asarray(env.shops, dtype=np.float32)[assign]
    pos = env.agent_pos.astype(np.float32)
    denom_r = max(env.rows - 1, 1)
    denom_c = max(env.cols - 1, 1)
    dr = (shop_pos[:, 0] - pos[:, 0]) / denom_r
    dc = (shop_pos[:, 1] - pos[:, 1]) / denom_c
    demand = env.demand[assign].astype(np.float32) / max(env.max_demand, 1)
    at_shop = (np.abs(shop_pos - pos).sum(axis=1) == 0).astype(np.float32)
    extra = np.stack([dr, dc, demand, at_shop], axis=1).astype(np.float32)
    return np.concatenate([base, extra], axis=1).astype(np.float32)


def hierarchy_action_mask(
    env: CoopCityEnv, assignments: np.ndarray
) -> np.ndarray:
    """Conservative legality mask further restricted to the assigned shop.

    Movement and factory pickup legality come from :func:`action_mask`.
    Unloading is only allowed when the truck stands on its assigned shop, so
    the low-level policy executes the dispatcher's option rather than choosing
    a different destination.
    """
    assign = np.asarray(assignments, dtype=np.int64).reshape(-1)
    if assign.size != env.num_agents:
        raise ValueError(
            f"expected {env.num_agents} assignments, got {assign.size}"
        )
    mask = action_mask(env).copy()
    for i in range(env.num_agents):
        pos = (int(env.agent_pos[i][0]), int(env.agent_pos[i][1]))
        if pos in env.shops:
            shop = env.shops.index(pos)
            if shop != int(assign[i]):
                mask[i, 5] = False
    return mask


def dispatch_observation(
    state: np.ndarray,
    assignments: np.ndarray,
    num_agents: int,
    num_shops: int,
) -> np.ndarray:
    """Global state plus a one-hot encoding of the current assignment."""
    assign = np.asarray(assignments, dtype=np.int64).reshape(-1)
    if assign.size != num_agents:
        raise ValueError(
            f"expected {num_agents} assignments, got {assign.size}"
        )
    onehot = np.zeros((num_agents, num_shops), dtype=np.float32)
    rows = np.arange(num_agents)
    valid = (assign >= 0) & (assign < num_shops)
    onehot[rows[valid], assign[valid]] = 1.0
    return np.concatenate(
        [np.asarray(state, dtype=np.float32).reshape(-1), onehot.reshape(-1)]
    ).astype(np.float32)


# ------------------------------------------------------------------- dispatcher
class DispatcherBuffer:
    """Per-step on-policy buffer for the high-level dispatcher."""

    def __init__(
        self, steps: int, obs_dim: int, num_agents: int, num_shops: int
    ) -> None:
        self.steps = int(steps)
        self.obs = np.zeros((steps, obs_dim), dtype=np.float32)
        self.actions = np.zeros((steps, num_agents), dtype=np.int64)
        self.log_probs = np.zeros(steps, dtype=np.float32)
        self.rewards = np.zeros(steps, dtype=np.float32)
        self.dones = np.zeros(steps, dtype=np.float32)
        self.values = np.zeros(steps, dtype=np.float32)
        self.ptr = 0

    def reset(self) -> None:
        self.ptr = 0

    def add(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        log_prob: float,
        reward: float,
        done: float,
        value: float,
    ) -> None:
        if self.ptr >= self.steps:
            raise RuntimeError("dispatcher buffer is full")
        t = self.ptr
        self.obs[t] = obs
        self.actions[t] = actions
        self.log_probs[t] = float(log_prob)
        self.rewards[t] = float(reward)
        self.dones[t] = float(done)
        self.values[t] = float(value)
        self.ptr += 1

    def compute_gae(
        self, last_value: float, gamma: float, gae_lambda: float
    ) -> tuple[np.ndarray, np.ndarray]:
        advantages = np.zeros(self.ptr, dtype=np.float32)
        last = 0.0
        for t in reversed(range(self.ptr)):
            next_value = last_value if t == self.ptr - 1 else self.values[t + 1]
            nonterminal = 1.0 - self.dones[t]
            delta = (
                self.rewards[t]
                + gamma * next_value * nonterminal
                - self.values[t]
            )
            last = delta + gamma * gae_lambda * nonterminal * last
            advantages[t] = last
        returns = advantages + self.values[: self.ptr]
        return advantages, returns


class Dispatcher:
    """Independent per-truck categorical dispatcher with a shared critic."""

    def __init__(self, cfg: HierarchyConfig, device: str = "cpu") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        out_dim = int(cfg.num_agents) * int(cfg.num_shops)
        self.actor = nn.Sequential(
            _orthogonal(nn.Linear(cfg.dispatcher_obs_dim, cfg.hidden), np.sqrt(2.0)),
            nn.Tanh(),
            _orthogonal(nn.Linear(cfg.hidden, cfg.hidden), np.sqrt(2.0)),
            nn.Tanh(),
            _orthogonal(nn.Linear(cfg.hidden, out_dim), 0.01),
        ).to(self.device)
        self.critic = Critic(cfg.dispatcher_obs_dim, cfg.hidden).to(self.device)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=cfg.lr, eps=1e-5
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=cfg.lr, eps=1e-5
        )

    def _logits(self, obs: torch.Tensor) -> torch.Tensor:
        logits = self.actor(obs)
        if logits.ndim == 1:
            return logits.view(self.cfg.num_agents, self.cfg.num_shops)
        return logits.view(-1, self.cfg.num_agents, self.cfg.num_shops)

    @torch.no_grad()
    def act(
        self, dispatch_obs: np.ndarray, deterministic: bool = False
    ) -> tuple[np.ndarray, float, float]:
        obs_t = torch.as_tensor(
            dispatch_obs, dtype=torch.float32, device=self.device
        )
        logits = self._logits(obs_t)
        dist = Categorical(logits=logits)
        if deterministic:
            actions = torch.argmax(logits, dim=-1)
        else:
            actions = dist.sample()
        log_prob = dist.log_prob(actions).sum()
        value = self.critic(obs_t)
        return (
            actions.cpu().numpy().astype(np.int64),
            float(log_prob.item()),
            float(value.item()),
        )

    @torch.no_grad()
    def value(self, dispatch_obs: np.ndarray) -> float:
        obs_t = torch.as_tensor(
            dispatch_obs, dtype=torch.float32, device=self.device
        )
        return float(self.critic(obs_t).item())

    def update(
        self, buffer: DispatcherBuffer, last_value: float
    ) -> dict[str, float]:
        cfg = self.cfg
        steps = buffer.ptr
        if steps <= 0:
            raise ValueError("cannot update from an empty dispatcher buffer")
        advantages, returns = buffer.compute_gae(
            last_value, cfg.gamma, cfg.gae_lambda
        )
        advantages = (advantages - advantages.mean()) / (
            advantages.std() + 1e-8
        )
        obs_t = torch.as_tensor(buffer.obs[:steps], device=self.device)
        actions_t = torch.as_tensor(buffer.actions[:steps], device=self.device)
        old_logp_t = torch.as_tensor(
            buffer.log_probs[:steps], dtype=torch.float32, device=self.device
        )
        adv_t = torch.as_tensor(advantages, device=self.device)
        returns_t = torch.as_tensor(returns, device=self.device)

        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        kls: list[float] = []
        for _ in range(cfg.ppo_epochs):
            indices = np.random.permutation(steps)
            for start in range(0, steps, cfg.minibatch_size):
                mb = indices[start : start + cfg.minibatch_size]
                logits = self._logits(obs_t[mb])
                dist = Categorical(logits=logits)
                logp = dist.log_prob(actions_t[mb]).sum(dim=-1)
                ratio = torch.exp(logp - old_logp_t[mb])
                surrogate = torch.min(
                    ratio * adv_t[mb],
                    torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)
                    * adv_t[mb],
                )
                entropy = dist.entropy().sum(dim=-1).mean()
                loss = -surrogate.mean() - cfg.ent_coef * entropy
                self.actor_optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.actor.parameters(), cfg.max_grad_norm
                )
                self.actor_optimizer.step()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - torch.log(ratio)).mean()
                policy_losses.append(float(loss.item()))
                entropies.append(float(entropy.item()))
                kls.append(float(approx_kl.item()))

            indices = np.random.permutation(steps)
            for start in range(0, steps, cfg.minibatch_size):
                mb = indices[start : start + cfg.minibatch_size]
                values = self.critic(obs_t[mb])
                loss = cfg.vf_coef * ((values - returns_t[mb]) ** 2).mean()
                self.critic_optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.critic.parameters(), cfg.max_grad_norm
                )
                self.critic_optimizer.step()
                value_losses.append(float(loss.item()))
        return {
            "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
            "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "approx_kl": float(np.mean(kls)) if kls else 0.0,
        }


class HierarchicalAgent:
    """Target-conditioned MAPPO workers plus an optional learned dispatcher."""

    def __init__(
        self,
        cfg: HierarchyConfig,
        device: str = "cpu",
        with_dispatcher: bool = True,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        worker_cfg = MAPPOConfig(
            num_agents=cfg.num_agents,
            obs_dim=cfg.worker_obs_dim,
            state_dim=cfg.state_dim,
            n_actions=cfg.n_actions,
            hidden=cfg.hidden,
            gamma=cfg.gamma,
            gae_lambda=cfg.gae_lambda,
            clip_coef=cfg.clip_coef,
            ent_coef=cfg.ent_coef,
            vf_coef=cfg.vf_coef,
            lr=cfg.lr,
            rollout_steps=cfg.rollout_steps,
            ppo_epochs=cfg.ppo_epochs,
            minibatch_size=cfg.minibatch_size,
            centralized_critic=True,
            share_actor=False,
            max_grad_norm=cfg.max_grad_norm,
            mask_actions=True,
        )
        self.worker = MAPPO(worker_cfg, device=device)
        self.dispatcher = (
            Dispatcher(cfg, device=device) if with_dispatcher else None
        )

    def save(self, path: str | Path, stage: str = "full") -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "agent_type": "hierarchy",
            "stage": stage,
            "config": asdict(self.cfg),
            "worker": {
                "actors": self.worker.actors.state_dict(),
                "critic": self.worker.critic.state_dict(),
            },
            "dispatcher": (
                {
                    "actor": self.dispatcher.actor.state_dict(),
                    "critic": self.dispatcher.critic.state_dict(),
                }
                if self.dispatcher is not None
                else None
            ),
        }
        torch.save(payload, path)

    def load(self, path: str | Path) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        if payload.get("agent_type") != "hierarchy":
            raise ValueError(
                f"{path} is not a hierarchy checkpoint "
                f"(agent_type={payload.get('agent_type')!r})"
            )
        self.worker.actors.load_state_dict(payload["worker"]["actors"])
        self.worker.critic.load_state_dict(payload["worker"]["critic"])
        if payload.get("dispatcher") is not None:
            if self.dispatcher is None:
                self.dispatcher = Dispatcher(self.cfg, device=str(self.device))
            self.dispatcher.actor.load_state_dict(
                payload["dispatcher"]["actor"]
            )
            self.dispatcher.critic.load_state_dict(
                payload["dispatcher"]["critic"]
            )

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        device: str = "cpu",
        require_dispatcher: bool = True,
    ) -> "HierarchicalAgent":
        payload = torch.load(path, map_location=device, weights_only=False)
        if payload.get("agent_type") != "hierarchy":
            raise ValueError(
                f"{path} is not a hierarchy checkpoint "
                f"(agent_type={payload.get('agent_type')!r})"
            )
        has_dispatcher = payload.get("dispatcher") is not None
        if require_dispatcher and not has_dispatcher:
            raise ValueError(f"{path} does not contain a trained dispatcher")
        agent = cls(
            HierarchyConfig(**payload["config"]),
            device=device,
            with_dispatcher=bool(has_dispatcher),
        )
        agent.load(path)
        return agent


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def _deterministic_worker_actions(
    agent: HierarchicalAgent, wobs: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Argmax legal worker action without computing the critic value."""
    obs_t = torch.as_tensor(
        wobs, dtype=torch.float32, device=agent.device
    )
    mask_t = torch.as_tensor(mask, dtype=torch.bool, device=agent.device)
    logits = torch.stack(
        [
            agent.worker.actors[i](obs_t[i])
            for i in range(agent.cfg.num_agents)
        ]
    ).masked_fill(~mask_t, -1e9)
    return torch.argmax(logits, dim=-1).cpu().numpy().astype(np.int64)


def _episode_record(total: float, info: dict) -> dict[str, float]:
    deliveries = np.asarray(
        info.get("episode_delivered_by_agent", []), dtype=np.float64
    )
    imbalance = (
        float(deliveries.max() - deliveries.min()) if deliveries.size else 0.0
    )
    return {
        "return": float(total),
        "delivered_fraction": 1.0
        - info["remaining_demand"] / max(info["initial_demand"], 1),
        "success": float(info["success"]),
        "steps": float(info["step"]),
        "blocked_moves": float(info.get("blocked_moves", 0)),
        "invalid_actions": float(info.get("invalid_actions", 0)),
        "redundant_shop_visits": float(
            info.get("episode_redundant_shop_visits", 0)
        ),
        "delivery_imbalance": imbalance,
    }


def _aggregate_records(records: list[dict[str, float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key in (
        "return",
        "delivered_fraction",
        "success",
        "steps",
        "blocked_moves",
        "invalid_actions",
        "redundant_shop_visits",
        "delivery_imbalance",
    ):
        values = np.asarray([r[key] for r in records], dtype=np.float64)
        out[f"{key}_mean"] = float(values.mean())
        out[f"{key}_std"] = float(values.std())
    return out


def evaluate_hierarchical(
    agent: HierarchicalAgent,
    env: CoopCityEnv,
    episodes: int,
    seed_base: int = 1000,
    dispatch: str = "learned",
) -> dict[str, float]:
    """Deterministic evaluation of a hierarchy checkpoint.

    ``dispatch="greedy"`` uses the sticky greedy reservation dispatcher with
    the checkpoint's workers.  ``dispatch="learned"`` uses the trained
    dispatcher (which must be present).
    """
    if dispatch not in ("greedy", "learned"):
        raise ValueError("dispatch must be 'greedy' or 'learned'")
    if dispatch == "learned" and agent.dispatcher is None:
        raise ValueError("learned dispatch requested without a dispatcher")
    records: list[dict[str, float]] = []
    for ep in range(episodes):
        obs, state = env.reset(seed=seed_base + ep)
        assignments = greedy_dispatch(env, None)
        total = 0.0
        done = False
        info: dict = {}
        while not done:
            if dispatch == "learned":
                dobs = dispatch_observation(
                    state,
                    assignments,
                    agent.cfg.num_agents,
                    agent.cfg.num_shops,
                )
                assignments, _, _ = agent.dispatcher.act(
                    dobs, deterministic=True
                )
            else:
                assignments = greedy_dispatch(env, assignments)
            wobs = worker_observation(env, assignments, base_obs=obs)
            mask = hierarchy_action_mask(env, assignments)
            actions = _deterministic_worker_actions(agent, wobs, mask)
            obs, state, rewards, dones, info = env.step(actions)
            total += float(rewards[0])
            done = bool(dones[0])
        records.append(_episode_record(total, info))
    return _aggregate_records(records)


# -------------------------------------------------------------------- training
def _env_from_args(args: argparse.Namespace, seed: int) -> CoopCityEnv:
    cfg = CityConfig(
        seed=int(seed),
        capacity=int(getattr(args, "capacity", CityConfig.capacity)),
        shop_demand_min=int(
            getattr(args, "shop_demand_min", CityConfig.shop_demand_min)
        ),
        shop_demand_max=int(
            getattr(args, "shop_demand_max", CityConfig.shop_demand_max)
        ),
        agent_capacities=tuple(
            int(v) for v in (getattr(args, "agent_capacities", ()) or ())
        ),
        agent_speeds=tuple(
            int(v) for v in (getattr(args, "agent_speeds", ()) or ())
        ),
        demand_arrival_interval=int(
            getattr(
                args,
                "demand_arrival_interval",
                CityConfig.demand_arrival_interval,
            )
        ),
        demand_arrival_waves=int(
            getattr(args, "demand_arrival_waves", CityConfig.demand_arrival_waves)
        ),
        demand_arrival_min=int(
            getattr(args, "demand_arrival_min", CityConfig.demand_arrival_min)
        ),
        demand_arrival_max=int(
            getattr(args, "demand_arrival_max", CityConfig.demand_arrival_max)
        ),
    )
    return CoopCityEnv(cfg)


def _collect_greedy_dataset(
    agent: HierarchicalAgent,
    env: CoopCityEnv,
    steps: int,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Roll out greedy dispatch + deterministic workers to label dispatcher BC."""
    cfg = agent.cfg
    obs_list: list[np.ndarray] = []
    action_list: list[np.ndarray] = []
    obs, state = env.reset(seed=seed)
    assignments = greedy_dispatch(env, None)
    while len(obs_list) < steps:
        teacher = greedy_dispatch(env, assignments)
        obs_list.append(
            dispatch_observation(
                state, assignments, cfg.num_agents, cfg.num_shops
            )
        )
        action_list.append(teacher.copy())
        assignments = teacher
        wobs = worker_observation(env, assignments, base_obs=obs)
        mask = hierarchy_action_mask(env, assignments)
        actions = _deterministic_worker_actions(agent, wobs, mask)
        obs, state, _, dones, _ = env.step(actions)
        if dones[0]:
            obs, state = env.reset()
            assignments = greedy_dispatch(env, None)
    return np.stack(obs_list), np.stack(action_list)


def train_hierarchy(args: argparse.Namespace) -> dict:
    """Two-stage worker then dispatcher training, with stage-1 resumability."""
    seed = int(args.seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = str(getattr(args, "device", "cpu"))

    env = _env_from_args(args, seed)
    eval_env = _env_from_args(args, 1000)
    cfg = HierarchyConfig(
        num_agents=env.num_agents,
        obs_dim=env.obs_dim,
        state_dim=env.state_dim,
        num_shops=len(env.shops),
        hidden=int(getattr(args, "hidden", 128)),
        gamma=float(getattr(args, "gamma", 0.99)),
        gae_lambda=float(getattr(args, "gae_lambda", 0.95)),
        clip_coef=float(getattr(args, "clip_coef", 0.2)),
        ent_coef=float(getattr(args, "ent_coef", 0.01)),
        lr=float(args.lr) if getattr(args, "lr", None) is not None else 3e-4,
        rollout_steps=int(getattr(args, "rollout_steps", 256)),
        ppo_epochs=int(getattr(args, "ppo_epochs", 4)),
        minibatch_size=int(getattr(args, "minibatch_size", 256)),
    )
    save_dir = (
        Path(args.save_dir)
        if getattr(args, "save_dir", None)
        else Path("runs") / f"hierarchy_seed{seed}"
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    worker_path = save_dir / "worker.pt"
    final_path = save_dir / "checkpoint.pt"
    worker_updates = int(getattr(args, "worker_updates", 750))
    dispatcher_updates = int(getattr(args, "dispatcher_updates", 750))
    eval_every = int(getattr(args, "eval_every", 100))
    eval_episodes = int(getattr(args, "eval_episodes", 20))
    bc_steps = int(getattr(args, "bc_steps", 2048))
    bc_epochs = int(getattr(args, "bc_epochs", 30))
    bc_batch_size = int(getattr(args, "bc_batch_size", 256))

    agent = HierarchicalAgent(cfg, device=device)
    wall_time = 0.0
    worker_metrics: dict = {}
    bc_file = save_dir / "bc_data.npz"
    bc_obs_data: Optional[np.ndarray] = None
    bc_actions_data: Optional[np.ndarray] = None
    if worker_path.exists() and worker_updates > 0:
        agent.load(worker_path)
        stage1_metrics_path = save_dir / "worker_metrics.json"
        if stage1_metrics_path.exists():
            worker_metrics = json.loads(
                stage1_metrics_path.read_text(encoding="utf-8")
            )
            wall_time += float(worker_metrics.get("wall_time_sec", 0.0))
        if bc_file.exists():
            stored = np.load(bc_file)
            bc_obs_data = np.asarray(stored["obs"], dtype=np.float32)
            bc_actions_data = np.asarray(stored["actions"], dtype=np.int64)
        print(f"[hierarchy seed{seed}] loaded existing worker checkpoint", flush=True)
    elif worker_updates > 0:
        start = time.time()
        buffer = RolloutBuffer(
            cfg.rollout_steps,
            cfg.num_agents,
            cfg.worker_obs_dim,
            cfg.state_dim,
        )
        obs, state = env.reset(seed=seed)
        assignments = greedy_dispatch(env, None)
        episode_return = 0.0
        episode_returns: list[float] = []
        eval_history: list[dict] = []
        update_history: list[dict] = []
        bc_obs_list: list[np.ndarray] = []
        bc_action_list: list[np.ndarray] = []
        for update in range(1, worker_updates + 1):
            for _ in range(cfg.rollout_steps):
                new_assignments = greedy_dispatch(env, assignments)
                if bc_steps > 0 and len(bc_obs_list) < bc_steps:
                    bc_obs_list.append(
                        dispatch_observation(
                            state,
                            assignments,
                            cfg.num_agents,
                            cfg.num_shops,
                        )
                    )
                    bc_action_list.append(new_assignments.copy())
                assignments = new_assignments
                wobs = worker_observation(env, assignments, base_obs=obs)
                mask = hierarchy_action_mask(env, assignments)
                actions, log_probs, values = agent.worker.act(
                    wobs, state, action_mask=mask
                )
                next_obs, next_state, rewards, dones, info = env.step(actions)
                buffer.add(
                    wobs,
                    state,
                    actions,
                    log_probs,
                    rewards,
                    dones,
                    values,
                    action_masks=mask,
                )
                episode_return += float(rewards[0])
                obs, state = next_obs, next_state
                if dones[0]:
                    episode_returns.append(episode_return)
                    episode_return = 0.0
                    obs, state = env.reset()
                    assignments = greedy_dispatch(env, None)
            assignments = greedy_dispatch(env, assignments)
            wobs = worker_observation(env, assignments, base_obs=obs)
            mask = hierarchy_action_mask(env, assignments)
            _, _, last_values = agent.worker.act(
                wobs, state, action_mask=mask
            )
            losses = agent.worker.update(buffer, last_values)
            buffer.reset()
            recent = episode_returns[-20:]
            record = {
                "update": update,
                "train_return_last20": (
                    float(np.mean(recent)) if recent else 0.0
                ),
                "train_episodes": len(episode_returns),
                **losses,
            }
            update_history.append(record)
            if eval_every > 0 and (
                update % eval_every == 0 or update == worker_updates
            ):
                evaluation = evaluate_hierarchical(
                    agent,
                    eval_env,
                    eval_episodes,
                    seed_base=1000,
                    dispatch="greedy",
                )
                eval_history.append({"update": update, **evaluation})
                print(
                    f"[hierarchy worker seed{seed}] update "
                    f"{update}/{worker_updates} "
                    f"train={record['train_return_last20']:.2f} "
                    f"greedy_eval={evaluation['return_mean']:.2f} "
                    f"success={evaluation['success_mean']:.0%}",
                    flush=True,
                )
            elif update == 1 or update % max(1, worker_updates // 5) == 0:
                print(
                    f"[hierarchy worker seed{seed}] update "
                    f"{update}/{worker_updates} "
                    f"train={record['train_return_last20']:.2f}",
                    flush=True,
                )
        stage_wall = time.time() - start
        wall_time += stage_wall
        agent.save(worker_path, stage="worker")
        if bc_obs_list:
            bc_obs_data = np.stack(bc_obs_list).astype(np.float32)
            bc_actions_data = np.stack(bc_action_list).astype(np.int64)
            np.savez_compressed(
                bc_file, obs=bc_obs_data, actions=bc_actions_data
            )
        worker_metrics = {
            "algo": "hierarchy_worker",
            "seed": seed,
            "config": asdict(cfg),
            "env_config": asdict(env.cfg),
            "worker_updates": worker_updates,
            "wall_time_sec": stage_wall,
            "episode_returns": episode_returns,
            "update_history": update_history,
            "eval_history": eval_history,
            "final_eval": eval_history[-1] if eval_history else None,
        }
        (save_dir / "worker_metrics.json").write_text(
            json.dumps(worker_metrics, indent=2), encoding="utf-8"
        )
        print(
            f"[hierarchy seed{seed}] worker stage done in {stage_wall:.1f}s",
            flush=True,
        )

    # Greedy-labelled data is normally collected inside the worker rollouts;
    # if an older worker checkpoint lacks it, collect a small fallback set.
    if (
        dispatcher_updates > 0
        and bc_epochs > 0
        and bc_steps > 0
        and bc_obs_data is None
    ):
        bc_obs_data, bc_actions_data = _collect_greedy_dataset(
            agent, env, bc_steps, seed=seed
        )
        np.savez_compressed(bc_file, obs=bc_obs_data, actions=bc_actions_data)

    # Freeze the deterministic low-level workers while the dispatcher learns.
    for parameter in agent.worker.actors.parameters():
        parameter.requires_grad_(False)
    for parameter in agent.worker.critic.parameters():
        parameter.requires_grad_(False)
    agent.worker.actors.eval()
    agent.worker.critic.eval()
    if agent.dispatcher is not None:
        agent.dispatcher.actor.train()
        agent.dispatcher.critic.train()

    dispatcher_history: list[dict] = []
    eval_history_learned: list[dict] = []
    bc_info: dict = {}
    if dispatcher_updates > 0:
        if agent.dispatcher is None:
            raise RuntimeError("dispatcher is required for dispatcher training")
        if (
            bc_epochs > 0
            and bc_obs_data is not None
            and bc_actions_data is not None
            and len(bc_obs_data) > 0
        ):
            obs_bc = torch.as_tensor(
                bc_obs_data, dtype=torch.float32, device=device
            )
            act_bc = torch.as_tensor(
                bc_actions_data, dtype=torch.int64, device=device
            )
            n_bc = obs_bc.shape[0]
            agent.dispatcher.actor.train()
            for _ in range(bc_epochs):
                order = np.random.permutation(n_bc)
                for start in range(0, n_bc, max(1, bc_batch_size)):
                    mb = order[start : start + max(1, bc_batch_size)]
                    logits = agent.dispatcher._logits(obs_bc[mb])
                    loss = nn.functional.cross_entropy(
                        logits.reshape(-1, cfg.num_shops),
                        act_bc[mb].reshape(-1),
                    )
                    agent.dispatcher.actor_optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        agent.dispatcher.actor.parameters(),
                        cfg.max_grad_norm,
                    )
                    agent.dispatcher.actor_optimizer.step()
            with torch.no_grad():
                pred = agent.dispatcher._logits(obs_bc).argmax(dim=-1)
                accuracy = float((pred == act_bc).float().mean().item())
            bc_info = {
                "bc_samples": int(n_bc),
                "bc_epochs": int(bc_epochs),
                "bc_accuracy": accuracy,
            }
            print(
                f"[hierarchy seed{seed}] dispatcher BC warm-start: "
                f"{n_bc} samples, {bc_epochs} epochs, "
                f"per-truck accuracy={accuracy:.1%}",
                flush=True,
            )
        start = time.time()
        buffer_d = DispatcherBuffer(
            cfg.rollout_steps,
            cfg.dispatcher_obs_dim,
            cfg.num_agents,
            cfg.num_shops,
        )
        obs, state = env.reset(seed=seed)
        assignments = greedy_dispatch(env, None)
        episode_return = 0.0
        episode_returns = []
        for update in range(1, dispatcher_updates + 1):
            for _ in range(cfg.rollout_steps):
                dobs = dispatch_observation(
                    state, assignments, cfg.num_agents, cfg.num_shops
                )
                new_assignments, log_prob, value = agent.dispatcher.act(dobs)
                assignments = new_assignments
                wobs = worker_observation(env, assignments, base_obs=obs)
                mask = hierarchy_action_mask(env, assignments)
                actions = _deterministic_worker_actions(agent, wobs, mask)
                next_obs, next_state, rewards, dones, info = env.step(actions)
                buffer_d.add(
                    dobs,
                    assignments,
                    log_prob,
                    float(rewards[0]),
                    float(dones[0]),
                    value,
                )
                episode_return += float(rewards[0])
                obs, state = next_obs, next_state
                if dones[0]:
                    episode_returns.append(episode_return)
                    episode_return = 0.0
                    obs, state = env.reset()
                    assignments = greedy_dispatch(env, None)
            dobs = dispatch_observation(
                state, assignments, cfg.num_agents, cfg.num_shops
            )
            last_value = agent.dispatcher.value(dobs)
            losses = agent.dispatcher.update(buffer_d, last_value)
            buffer_d.reset()
            recent = episode_returns[-20:]
            record = {
                "update": update,
                "train_return_last20": (
                    float(np.mean(recent)) if recent else 0.0
                ),
                "train_episodes": len(episode_returns),
                **losses,
            }
            dispatcher_history.append(record)
            if eval_every > 0 and (
                update % eval_every == 0 or update == dispatcher_updates
            ):
                evaluation = evaluate_hierarchical(
                    agent,
                    eval_env,
                    eval_episodes,
                    seed_base=1000,
                    dispatch="learned",
                )
                eval_history_learned.append({"update": update, **evaluation})
                print(
                    f"[hierarchy dispatcher seed{seed}] update "
                    f"{update}/{dispatcher_updates} "
                    f"train={record['train_return_last20']:.2f} "
                    f"learned_eval={evaluation['return_mean']:.2f} "
                    f"success={evaluation['success_mean']:.0%}",
                    flush=True,
                )
            elif update == 1 or update % max(1, dispatcher_updates // 5) == 0:
                print(
                    f"[hierarchy dispatcher seed{seed}] update "
                    f"{update}/{dispatcher_updates} "
                    f"train={record['train_return_last20']:.2f}",
                    flush=True,
                )
        stage_wall = time.time() - start
        wall_time += stage_wall
        print(
            f"[hierarchy seed{seed}] dispatcher stage done in {stage_wall:.1f}s",
            flush=True,
        )
    else:
        stage_wall = 0.0

    agent.save(final_path, stage="full")
    metrics = {
        "algo": "hierarchy",
        "seed": seed,
        "config": asdict(cfg),
        "env_config": asdict(env.cfg),
        "worker_updates": worker_updates,
        "dispatcher_updates": dispatcher_updates,
        "env_steps": (worker_updates + dispatcher_updates)
        * int(cfg.rollout_steps),
        "wall_time_sec": wall_time,
        "dispatcher_wall_time_sec": stage_wall,
        **bc_info,
        "worker_eval_history": worker_metrics.get("eval_history", []),
        "dispatcher_eval_history": eval_history_learned,
        "dispatcher_history": dispatcher_history,
    }
    (save_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(f"Saved hierarchy to {save_dir} in {wall_time:.1f}s", flush=True)
    return metrics


def _parse_int_tuple(value: str) -> tuple[int, ...]:
    text = value.strip()
    if not text:
        return ()
    try:
        values = tuple(int(part.strip()) for part in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected comma-separated integers, got {value!r}"
        ) from exc
    if any(v < 1 for v in values):
        raise argparse.ArgumentTypeError("per-agent values must be >= 1")
    return values


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-dir", default=None)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=256)
    p.add_argument("--worker-updates", type=int, default=750)
    p.add_argument("--dispatcher-updates", type=int, default=750)
    p.add_argument(
        "--bc-steps",
        type=int,
        default=2048,
        help="greedy-labelled steps used to warm-start the dispatcher",
    )
    p.add_argument(
        "--bc-epochs",
        type=int,
        default=30,
        help="supervised epochs for dispatcher behaviour-cloning warm start",
    )
    p.add_argument("--bc-batch-size", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--device", default="cpu")
    p.add_argument("--capacity", type=int, default=CityConfig.capacity)
    p.add_argument(
        "--shop-demand-min", type=int, default=CityConfig.shop_demand_min
    )
    p.add_argument(
        "--shop-demand-max", type=int, default=CityConfig.shop_demand_max
    )
    p.add_argument(
        "--agent-capacities", type=_parse_int_tuple, default=(), metavar="C1,C2,..."
    )
    p.add_argument(
        "--agent-speeds", type=_parse_int_tuple, default=(), metavar="S1,S2,..."
    )
    p.add_argument(
        "--demand-arrival-interval",
        type=int,
        default=CityConfig.demand_arrival_interval,
    )
    p.add_argument(
        "--demand-arrival-waves", type=int, default=CityConfig.demand_arrival_waves
    )
    p.add_argument(
        "--demand-arrival-min", type=int, default=CityConfig.demand_arrival_min
    )
    p.add_argument(
        "--demand-arrival-max", type=int, default=CityConfig.demand_arrival_max
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    train_hierarchy(parse_args(argv))


if __name__ == "__main__":
    main()
