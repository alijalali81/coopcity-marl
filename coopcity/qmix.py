"""Compact QMIX and VDN implementations for the discrete CoopCity twin.

The implementation is intentionally small and readable, matching the spirit of
``mappo.py``:

* per-agent Q-networks over local observations;
* a monotonic hyper-network mixer conditioned on the global state (QMIX) or a
  plain sum of agent utilities (VDN);
* an off-policy replay buffer, epsilon-greedy exploration, double-Q targets and
  periodically synchronised target networks.

It is a research baseline for the Python twin, not a general-purpose MARL
library.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


@dataclass
class QMIXConfig:
    num_agents: int
    obs_dim: int
    state_dim: int
    n_actions: int
    hidden: int = 128
    mixer_hidden: int = 64
    gamma: float = 0.99
    lr: float = 1e-4
    batch_size: int = 64
    buffer_capacity: int = 50_000
    warmup_steps: int = 2_000
    train_every: int = 4
    target_update_interval: int = 200
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_anneal_steps: int = 50_000
    max_grad_norm: float = 10.0
    vdn: bool = False
    mask_actions: bool = False


def _orthogonal(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class QNetwork(nn.Module):
    """Per-agent action-value network Q_i(obs_i, .)."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _orthogonal(nn.Linear(obs_dim, hidden), np.sqrt(2.0)),
            nn.ReLU(),
            _orthogonal(nn.Linear(hidden, hidden), np.sqrt(2.0)),
            nn.ReLU(),
            _orthogonal(nn.Linear(hidden, n_actions), 1.0),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class VDNMixer(nn.Module):
    """Additive value decomposition: Q_tot = sum_i Q_i."""

    def forward(
        self, agent_qs: torch.Tensor, states: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        del states
        return agent_qs.sum(dim=1)


class QMixer(nn.Module):
    """Monotonic hyper-network mixer conditioned on the global state.

    The mixing weights are produced by the hyper-networks and normalised to be
    positive and sum to one (softmax over agents for the first layer, over the
    embedding dimension for the second). This keeps the mixer monotonic in each
    agent's Q-value (``dQ_tot / dQ_i >= 0``) while bounding ``Q_tot`` to the
    scale of the agent utilities, which prevents the positive-feedback
    divergence that unnormalised ``abs``-weight QMixers can exhibit on this
    small dense-reward task.
    """

    def __init__(self, num_agents: int, state_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.num_agents = num_agents
        self.embed = hidden
        self.hyper_w1 = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_agents * hidden),
        )
        self.hyper_b1 = nn.Linear(state_dim, hidden)
        self.hyper_w2 = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(
        self, agent_qs: torch.Tensor, states: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if states is None:
            raise ValueError("QMixer requires the global state")
        batch = agent_qs.shape[0]
        w1 = torch.softmax(
            self.hyper_w1(states).view(batch, self.num_agents, self.embed), dim=1
        )
        b1 = self.hyper_b1(states).view(batch, self.embed)
        hidden = nn.functional.elu(
            torch.einsum("bi,bih->bh", agent_qs, w1) + b1
        )
        w2 = torch.softmax(
            self.hyper_w2(states).view(batch, self.embed), dim=1
        )
        b2 = self.hyper_b2(states).view(batch)
        return torch.einsum("bh,bh->b", hidden, w2) + b2


class QMIXReplayBuffer:
    """Circular on-device transition buffer for cooperative team transitions."""

    def __init__(
        self,
        capacity: int,
        num_agents: int,
        obs_dim: int,
        state_dim: int,
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self.num_agents = num_agents
        self.obs = np.zeros((capacity, num_agents, obs_dim), dtype=np.float32)
        self.state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, num_agents), dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros(
            (capacity, num_agents, obs_dim), dtype=np.float32
        )
        self.next_state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        # Lazily allocated when masked transitions are stored.
        self.next_action_masks: Optional[np.ndarray] = None
        self._has_unmasked = False
        self.ptr = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def add(
        self,
        obs: np.ndarray,
        state: np.ndarray,
        actions: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        next_state: np.ndarray,
        done: float,
        next_action_mask: Optional[np.ndarray] = None,
    ) -> None:
        i = self.ptr
        self.obs[i] = obs
        self.state[i] = state
        self.actions[i] = actions
        self.rewards[i] = float(reward)
        self.next_obs[i] = next_obs
        self.next_state[i] = next_state
        self.dones[i] = float(done)
        if next_action_mask is not None:
            if self._has_unmasked:
                raise ValueError("mixed masked and unmasked adds in one buffer")
            masks = np.asarray(next_action_mask, dtype=bool)
            if masks.ndim != 2 or masks.shape[0] != self.num_agents:
                raise ValueError(
                    f"next_action_mask shape {masks.shape} does not match "
                    f"{self.num_agents} agents"
                )
            if self.next_action_masks is None:
                self.next_action_masks = np.zeros(
                    (self.capacity, self.num_agents, masks.shape[1]),
                    dtype=bool,
                )
            elif masks.shape[1] != self.next_action_masks.shape[2]:
                raise ValueError("next_action_mask width changed mid-buffer")
            self.next_action_masks[i] = masks
        else:
            if self.next_action_masks is not None:
                raise ValueError("mixed masked and unmasked adds in one buffer")
            self._has_unmasked = True
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int, rng: Optional[np.random.Generator] = None
    ) -> dict[str, np.ndarray]:
        if self.size == 0:
            raise ValueError("cannot sample from an empty replay buffer")
        if rng is None:
            indices = np.random.randint(0, self.size, size=batch_size)
        else:
            indices = rng.integers(0, self.size, size=batch_size)
        batch = {
            "obs": self.obs[indices],
            "state": self.state[indices],
            "actions": self.actions[indices],
            "rewards": self.rewards[indices],
            "next_obs": self.next_obs[indices],
            "next_state": self.next_state[indices],
            "dones": self.dones[indices],
        }
        if self.next_action_masks is not None:
            batch["next_action_mask"] = self.next_action_masks[indices]
        return batch


class QMIX:
    """QMIX (or VDN when ``cfg.vdn`` is true) with epsilon-greedy behaviour."""

    def __init__(self, cfg: QMIXConfig, device: str = "cpu") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.agent_nets = nn.ModuleList(
            [
                QNetwork(cfg.obs_dim, cfg.n_actions, cfg.hidden)
                for _ in range(cfg.num_agents)
            ]
        ).to(self.device)
        self.mixer: nn.Module = (
            VDNMixer().to(self.device)
            if cfg.vdn
            else QMixer(cfg.num_agents, cfg.state_dim, cfg.mixer_hidden).to(
                self.device
            )
        )
        self.target_agent_nets = copy.deepcopy(self.agent_nets).to(self.device)
        self.target_mixer = copy.deepcopy(self.mixer).to(self.device)
        for parameter in self.target_agent_nets.parameters():
            parameter.requires_grad_(False)
        for parameter in self.target_mixer.parameters():
            parameter.requires_grad_(False)
        self.params = list(self.agent_nets.parameters()) + list(
            self.mixer.parameters()
        )
        self.optimizer = torch.optim.Adam(self.params, lr=cfg.lr, eps=1e-5)
        self.epsilon = cfg.epsilon_start
        self.grad_steps = 0

    # ------------------------------------------------------------------ helpers
    def epsilon_at(self, env_step: int) -> float:
        """Linear epsilon schedule from ``epsilon_start`` to ``epsilon_end``."""
        cfg = self.cfg
        if cfg.epsilon_anneal_steps <= 0:
            return cfg.epsilon_end
        fraction = min(max(env_step / cfg.epsilon_anneal_steps, 0.0), 1.0)
        return cfg.epsilon_start + fraction * (cfg.epsilon_end - cfg.epsilon_start)

    def _q_values(self, obs: torch.Tensor, target: bool = False) -> torch.Tensor:
        nets = self.target_agent_nets if target else self.agent_nets
        return torch.stack(
            [nets[i](obs[:, i, :]) for i in range(self.cfg.num_agents)], dim=1
        )

    def _update_targets(self) -> None:
        self.target_agent_nets.load_state_dict(self.agent_nets.state_dict())
        self.target_mixer.load_state_dict(self.mixer.state_dict())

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
        if obs_t.ndim == 2:
            obs_t = obs_t.unsqueeze(0)
        q_values = self._q_values(obs_t)[0]  # (num_agents, n_actions)
        mask_np: Optional[np.ndarray] = None
        if action_mask is not None:
            mask_np = np.asarray(action_mask, dtype=bool)
            if mask_np.shape != (self.cfg.num_agents, self.cfg.n_actions):
                raise ValueError(
                    f"action_mask shape {mask_np.shape} does not match "
                    f"({self.cfg.num_agents}, {self.cfg.n_actions})"
                )
            if not bool(mask_np.any(axis=1).all()):
                raise ValueError("every agent needs at least one legal action")
            mask_t = torch.as_tensor(
                mask_np, dtype=torch.bool, device=self.device
            )
            q_values = q_values.masked_fill(~mask_t, -1e9)
        actions = torch.argmax(q_values, dim=-1).cpu().numpy().astype(np.int64)
        if not deterministic:
            explore = np.random.random(self.cfg.num_agents) < self.epsilon
            if np.any(explore):
                if mask_np is None:
                    random_actions = np.random.randint(
                        0, self.cfg.n_actions, size=self.cfg.num_agents
                    )
                else:
                    random_actions = actions.copy()
                    for i in np.flatnonzero(explore):
                        legal = np.flatnonzero(mask_np[i])
                        random_actions[i] = int(np.random.choice(legal))
                actions = np.where(explore, random_actions, actions)
        log_probs = np.zeros(self.cfg.num_agents, dtype=np.float32)
        values = np.zeros(self.cfg.num_agents, dtype=np.float32)
        return actions, log_probs, values

    # ------------------------------------------------------------------ learning
    def update(self, batch: dict[str, np.ndarray]) -> dict[str, float]:
        cfg = self.cfg
        obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=self.device)
        state = torch.as_tensor(
            batch["state"], dtype=torch.float32, device=self.device
        )
        actions = torch.as_tensor(batch["actions"], dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(
            batch["rewards"], dtype=torch.float32, device=self.device
        )
        next_obs = torch.as_tensor(
            batch["next_obs"], dtype=torch.float32, device=self.device
        )
        next_state = torch.as_tensor(
            batch["next_state"], dtype=torch.float32, device=self.device
        )
        dones = torch.as_tensor(batch["dones"], dtype=torch.float32, device=self.device)

        q_values = self._q_values(obs)  # (B, N, A)
        chosen = q_values.gather(2, actions.unsqueeze(2)).squeeze(2)
        q_tot = self.mixer(chosen, state)

        with torch.no_grad():
            # Double-Q: online agents select the next joint action, target
            # networks evaluate it, and the target mixer produces Q_tot.
            next_online = self._q_values(next_obs, target=False)
            if batch.get("next_action_mask") is not None:
                next_mask = torch.as_tensor(
                    batch["next_action_mask"], dtype=torch.bool, device=self.device
                )
                if next_mask.shape != next_online.shape:
                    raise ValueError(
                        f"next_action_mask shape {tuple(next_mask.shape)} does "
                        f"not match Q-values {tuple(next_online.shape)}"
                    )
                next_online = next_online.masked_fill(~next_mask, -1e9)
            next_actions = next_online.argmax(dim=2, keepdim=True)
            next_target = self._q_values(next_obs, target=True)
            next_chosen = next_target.gather(2, next_actions).squeeze(2)
            next_q_tot = self.target_mixer(next_chosen, next_state)
            targets = rewards + cfg.gamma * (1.0 - dones) * next_q_tot

        loss = ((q_tot - targets) ** 2).mean()
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.params, cfg.max_grad_norm)
        self.optimizer.step()

        self.grad_steps += 1
        if self.grad_steps % cfg.target_update_interval == 0:
            self._update_targets()

        return {
            "td_loss": float(loss.item()),
            "mean_q": float(q_tot.mean().item()),
            "epsilon": float(self.epsilon),
        }

    # ------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "agent_type": "vdn" if self.cfg.vdn else "qmix",
                "config": asdict(self.cfg),
                "agent_nets": self.agent_nets.state_dict(),
                "mixer": self.mixer.state_dict(),
                "target_agent_nets": self.target_agent_nets.state_dict(),
                "target_mixer": self.target_mixer.state_dict(),
                "grad_steps": self.grad_steps,
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.agent_nets.load_state_dict(payload["agent_nets"])
        self.mixer.load_state_dict(payload["mixer"])
        self.target_agent_nets.load_state_dict(payload["target_agent_nets"])
        self.target_mixer.load_state_dict(payload["target_mixer"])
        self.grad_steps = int(payload.get("grad_steps", 0))

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, device: str = "cpu"
    ) -> "QMIX":
        payload = torch.load(path, map_location=device, weights_only=False)
        agent = cls(QMIXConfig(**payload["config"]), device=device)
        agent.agent_nets.load_state_dict(payload["agent_nets"])
        agent.mixer.load_state_dict(payload["mixer"])
        agent.target_agent_nets.load_state_dict(payload["target_agent_nets"])
        agent.target_mixer.load_state_dict(payload["target_mixer"])
        agent.grad_steps = int(payload.get("grad_steps", 0))
        return agent
