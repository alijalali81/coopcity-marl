"""A compact MAPPO / IPPO implementation for discrete cooperative tasks.

The implementation is intentionally small and readable:

* per-agent categorical actors (or one shared actor);
* a centralised state-value critic for MAPPO, local critics for IPPO;
* GAE(lambda), PPO clipping, entropy regularisation and advantage normalisation;
* one shared team reward, matching the CoopCity environment.

It is not a general-purpose MARL library. It exists so the Unity environment has
a fast, dependency-light reference trainer and a reproducible benchmark.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


@dataclass
class MAPPOConfig:
    num_agents: int
    obs_dim: int
    state_dim: int
    n_actions: int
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
    centralized_critic: bool = True
    share_actor: bool = False
    max_grad_norm: float = 0.5
    mask_actions: bool = False


def _orthogonal(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class Actor(nn.Module):
    """Categorical policy network."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _orthogonal(nn.Linear(obs_dim, hidden), np.sqrt(2.0)),
            nn.Tanh(),
            _orthogonal(nn.Linear(hidden, hidden), np.sqrt(2.0)),
            nn.Tanh(),
            _orthogonal(nn.Linear(hidden, n_actions), 0.01),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class Critic(nn.Module):
    """State-value network used by the PPO-family methods."""

    def __init__(self, input_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _orthogonal(nn.Linear(input_dim, hidden), np.sqrt(2.0)),
            nn.Tanh(),
            _orthogonal(nn.Linear(hidden, hidden), np.sqrt(2.0)),
            nn.Tanh(),
            _orthogonal(nn.Linear(hidden, 1), 1.0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class RolloutBuffer:
    """Fixed-horizon on-policy storage for N agents."""

    def __init__(
        self, steps: int, num_agents: int, obs_dim: int, state_dim: int
    ) -> None:
        self.steps = steps
        self.num_agents = num_agents
        self.obs = np.zeros((steps, num_agents, obs_dim), dtype=np.float32)
        self.state = np.zeros((steps, state_dim), dtype=np.float32)
        self.actions = np.zeros((steps, num_agents), dtype=np.int64)
        self.log_probs = np.zeros((steps, num_agents), dtype=np.float32)
        self.rewards = np.zeros((steps, num_agents), dtype=np.float32)
        self.dones = np.zeros((steps, num_agents), dtype=np.float32)
        self.values = np.zeros((steps, num_agents), dtype=np.float32)
        # Lazily allocated on the first masked ``add`` call: (T, N, n_actions).
        self.action_masks: Optional[np.ndarray] = None
        self._has_unmasked = False
        self.ptr = 0

    def reset(self) -> None:
        self.ptr = 0

    def add(
        self,
        obs: np.ndarray,
        state: np.ndarray,
        actions: np.ndarray,
        log_probs: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        values: np.ndarray,
        action_masks: Optional[np.ndarray] = None,
    ) -> None:
        if self.ptr >= self.steps:
            raise RuntimeError("rollout buffer is full")
        t = self.ptr
        self.obs[t] = obs
        self.state[t] = state
        self.actions[t] = actions
        self.log_probs[t] = log_probs
        self.rewards[t] = rewards
        self.dones[t] = dones
        self.values[t] = values
        if action_masks is not None:
            if self._has_unmasked:
                raise ValueError("mixed masked and unmasked adds in one rollout")
            masks = np.asarray(action_masks, dtype=bool)
            if masks.ndim != 2 or masks.shape[0] != self.num_agents:
                raise ValueError(
                    f"action_masks shape {masks.shape} does not match "
                    f"{self.num_agents} agents"
                )
            if self.action_masks is None:
                self.action_masks = np.zeros(
                    (self.steps, self.num_agents, masks.shape[1]), dtype=bool
                )
            elif masks.shape[1] != self.action_masks.shape[2]:
                raise ValueError("action_masks width changed mid-buffer")
            self.action_masks[t] = masks
        else:
            if self.action_masks is not None:
                raise ValueError("mixed masked and unmasked adds in one rollout")
            self._has_unmasked = True
        self.ptr += 1

    def compute_gae(
        self, last_values: np.ndarray, gamma: float, gae_lambda: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generalised advantage estimation, independently for each agent."""
        advantages = np.zeros_like(self.rewards)
        last = np.zeros(self.num_agents, dtype=np.float32)
        for t in reversed(range(self.ptr)):
            next_values = last_values if t == self.ptr - 1 else self.values[t + 1]
            nonterminal = 1.0 - self.dones[t]
            delta = (
                self.rewards[t]
                + gamma * next_values * nonterminal
                - self.values[t]
            )
            last = delta + gamma * gae_lambda * nonterminal * last
            advantages[t] = last
        returns = advantages + self.values
        return advantages, returns


class MAPPO:
    """MAPPO with an optional fully independent IPPO configuration."""

    def __init__(self, cfg: MAPPOConfig, device: str = "cpu") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        n_actors = 1 if cfg.share_actor else cfg.num_agents
        self.actors = nn.ModuleList(
            [Actor(cfg.obs_dim, cfg.n_actions, cfg.hidden) for _ in range(n_actors)]
        ).to(self.device)
        if cfg.centralized_critic:
            self.critic: nn.Module = Critic(cfg.state_dim, cfg.hidden).to(self.device)
        else:
            self.critic = nn.ModuleList(
                [Critic(cfg.obs_dim, cfg.hidden) for _ in range(cfg.num_agents)]
            ).to(self.device)
        self.actor_optimizer = torch.optim.Adam(
            self.actors.parameters(), lr=cfg.lr, eps=1e-5
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=cfg.lr, eps=1e-5
        )

    # ------------------------------------------------------------------ helpers
    def _actor(self, agent_index: int) -> Actor:
        return self.actors[0] if self.cfg.share_actor else self.actors[agent_index]

    def _values(self, obs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        if self.cfg.centralized_critic:
            value = self.critic(state)
            return value.expand(obs.shape[0])
        return torch.stack(
            [self.critic[i](obs[i]) for i in range(self.cfg.num_agents)]
        )

    # ------------------------------------------------------------------- acting
    @torch.no_grad()
    def act(
        self,
        obs: np.ndarray,
        state: np.ndarray,
        deterministic: bool = False,
        action_mask: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        logits = torch.stack(
            [self._actor(i)(obs_t[i]) for i in range(self.cfg.num_agents)]
        )
        if action_mask is not None:
            mask_t = torch.as_tensor(
                action_mask, dtype=torch.bool, device=self.device
            )
            if mask_t.shape != logits.shape:
                raise ValueError(
                    f"action_mask shape {tuple(mask_t.shape)} does not match "
                    f"logits shape {tuple(logits.shape)}"
                )
            if not bool(mask_t.any(dim=-1).all()):
                raise ValueError("every agent needs at least one legal action")
            logits = logits.masked_fill(~mask_t, -1e9)
        dist = Categorical(logits=logits)
        if deterministic:
            actions = torch.argmax(logits, dim=-1)
        else:
            actions = dist.sample()
        log_probs = dist.log_prob(actions)
        values = self._values(obs_t, state_t)
        return (
            actions.cpu().numpy().astype(np.int64),
            log_probs.cpu().numpy().astype(np.float32),
            values.cpu().numpy().astype(np.float32),
        )

    # ------------------------------------------------------------------ learning
    def update(
        self, buffer: RolloutBuffer, last_values: np.ndarray
    ) -> dict[str, float]:
        cfg = self.cfg
        advantages, returns = buffer.compute_gae(
            last_values, cfg.gamma, cfg.gae_lambda
        )
        adv_mean = advantages.mean()
        adv_std = advantages.std()
        advantages = (advantages - adv_mean) / (adv_std + 1e-8)

        steps = buffer.ptr
        obs_flat = buffer.obs[:steps].reshape(steps * cfg.num_agents, cfg.obs_dim)
        actions_flat = buffer.actions[:steps].reshape(steps * cfg.num_agents)
        logp_flat = buffer.log_probs[:steps].reshape(steps * cfg.num_agents)
        adv_flat = advantages.reshape(steps * cfg.num_agents)
        agent_ids = np.tile(np.arange(cfg.num_agents), steps)
        masks_flat = None
        if buffer.action_masks is not None:
            masks_flat = buffer.action_masks[:steps].reshape(
                steps * cfg.num_agents, buffer.action_masks.shape[2]
            )

        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        kls: list[float] = []

        for _ in range(cfg.ppo_epochs):
            # ---- actor updates
            if cfg.share_actor:
                indices = np.random.permutation(steps * cfg.num_agents)
                for start in range(0, len(indices), cfg.minibatch_size):
                    mb = indices[start : start + cfg.minibatch_size]
                    obs_b = torch.as_tensor(obs_flat[mb], device=self.device)
                    act_b = torch.as_tensor(actions_flat[mb], device=self.device)
                    old_logp_b = torch.as_tensor(logp_flat[mb], device=self.device)
                    adv_b = torch.as_tensor(adv_flat[mb], device=self.device)
                    logits_b = self._actor(0)(obs_b)
                    if masks_flat is not None:
                        mask_b = torch.as_tensor(
                            masks_flat[mb], dtype=torch.bool, device=self.device
                        )
                        logits_b = logits_b.masked_fill(~mask_b, -1e9)
                    dist = Categorical(logits=logits_b)
                    logp = dist.log_prob(act_b)
                    ratio = torch.exp(logp - old_logp_b)
                    surrogate = torch.min(
                        ratio * adv_b,
                        torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)
                        * adv_b,
                    )
                    entropy = dist.entropy().mean()
                    loss = -surrogate.mean() - cfg.ent_coef * entropy
                    self.actor_optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        self.actors.parameters(), cfg.max_grad_norm
                    )
                    self.actor_optimizer.step()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1) - torch.log(ratio)).mean()
                    policy_losses.append(float(loss.item()))
                    entropies.append(float(entropy.item()))
                    kls.append(float(approx_kl.item()))
            else:
                for agent in range(cfg.num_agents):
                    mask = agent_ids == agent
                    agent_obs = obs_flat[mask]
                    agent_actions = actions_flat[mask]
                    agent_logp = logp_flat[mask]
                    agent_adv = adv_flat[mask]
                    agent_masks = (
                        masks_flat[mask] if masks_flat is not None else None
                    )
                    indices = np.random.permutation(steps)
                    for start in range(0, len(indices), cfg.minibatch_size):
                        mb = indices[start : start + cfg.minibatch_size]
                        obs_b = torch.as_tensor(agent_obs[mb], device=self.device)
                        act_b = torch.as_tensor(
                            agent_actions[mb], device=self.device
                        )
                        old_logp_b = torch.as_tensor(
                            agent_logp[mb], device=self.device
                        )
                        adv_b = torch.as_tensor(agent_adv[mb], device=self.device)
                        logits_b = self._actor(agent)(obs_b)
                        if agent_masks is not None:
                            mask_b = torch.as_tensor(
                                agent_masks[mb], dtype=torch.bool, device=self.device
                            )
                            logits_b = logits_b.masked_fill(~mask_b, -1e9)
                        dist = Categorical(logits=logits_b)
                        logp = dist.log_prob(act_b)
                        ratio = torch.exp(logp - old_logp_b)
                        surrogate = torch.min(
                            ratio * adv_b,
                            torch.clamp(
                                ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef
                            )
                            * adv_b,
                        )
                        entropy = dist.entropy().mean()
                        loss = -surrogate.mean() - cfg.ent_coef * entropy
                        self.actor_optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(
                            self.actors.parameters(), cfg.max_grad_norm
                        )
                        self.actor_optimizer.step()
                        with torch.no_grad():
                            approx_kl = ((ratio - 1) - torch.log(ratio)).mean()
                        policy_losses.append(float(loss.item()))
                        entropies.append(float(entropy.item()))
                        kls.append(float(approx_kl.item()))

            # ---- critic updates
            if cfg.centralized_critic:
                indices = np.random.permutation(steps)
                states = torch.as_tensor(
                    buffer.state[:steps], device=self.device
                )
                targets = torch.as_tensor(
                    returns[:steps, 0], dtype=torch.float32, device=self.device
                )
                for start in range(0, len(indices), cfg.minibatch_size):
                    mb = indices[start : start + cfg.minibatch_size]
                    values = self.critic(states[mb])
                    loss = cfg.vf_coef * ((values - targets[mb]) ** 2).mean()
                    self.critic_optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        self.critic.parameters(), cfg.max_grad_norm
                    )
                    self.critic_optimizer.step()
                    value_losses.append(float(loss.item()))
            else:
                for agent in range(cfg.num_agents):
                    agent_obs = buffer.obs[:steps, agent]
                    agent_returns = returns[:steps, agent]
                    indices = np.random.permutation(steps)
                    for start in range(0, len(indices), cfg.minibatch_size):
                        mb = indices[start : start + cfg.minibatch_size]
                        obs_b = torch.as_tensor(
                            agent_obs[mb], device=self.device
                        )
                        target_b = torch.as_tensor(
                            agent_returns[mb], dtype=torch.float32, device=self.device
                        )
                        values = self.critic[agent](obs_b)
                        loss = cfg.vf_coef * ((values - target_b) ** 2).mean()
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

    # ------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "agent_type": "mappo",
                "config": asdict(self.cfg),
                "actors": self.actors.state_dict(),
                "critic": self.critic.state_dict(),
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.actors.load_state_dict(payload["actors"])
        self.critic.load_state_dict(payload["critic"])

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, device: str = "cpu"
    ) -> "MAPPO":
        payload = torch.load(path, map_location=device, weights_only=False)
        agent = cls(MAPPOConfig(**payload["config"]), device=device)
        agent.actors.load_state_dict(payload["actors"])
        agent.critic.load_state_dict(payload["critic"])
        return agent
