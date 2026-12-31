"""Heterogeneous-Agent PPO (HAPPO) for cooperative multi-agent tasks.

HAPPO (Kuba et al., ICLR 2022) extends PPO to cooperative MARL by updating
per-agent actors sequentially using the multi-agent advantage decomposition:

    A(s, a_{1:n}) = sum_m A^{i_m}(s, a_{i_{1:m-1}}, a_{i_m}).

In the PPO approximation, a random permutation ``i_1..i_n`` of agents is drawn
for each update and a multi-agent factor is propagated along the sequence:

* ``M^{i_1} = A(s, a)`` (normalised GAE from the global critic);
* agent ``i_m`` maximises the PPO-clip surrogate using ``M^{i_1:m}``;
* after updating ``i_m``, ``M^{i_1:m+1} = (pi_new/pi_old)(a^{i_m}|s) * M^{i_1:m}``
  so the next agent accounts for all earlier policy changes.

This implementation is deliberately small and matches the CoopCity MAPPO
interfaces: per-agent categorical actors, one central state-value critic, a
shared team reward, optional conservative legality masks, checkpointing and
deterministic evaluation. When the agents are homogeneous the only difference
from MAPPO is the sequential trust-region-style update order.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .mappo import Actor, Critic, RolloutBuffer


@dataclass
class HAPPOConfig:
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
    max_grad_norm: float = 0.5
    mask_actions: bool = False


def _masked_dist(logits: torch.Tensor, mask: Optional[torch.Tensor]) -> Categorical:
    if mask is not None:
        logits = logits.masked_fill(~mask, -1e9)
    return Categorical(logits=logits)


class HAPPO:
    """Heterogeneous-Agent PPO with per-agent actors and a global critic."""

    def __init__(self, cfg: HAPPOConfig, device: str = "cpu") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.actors = nn.ModuleList(
            [Actor(cfg.obs_dim, cfg.n_actions, cfg.hidden) for _ in range(cfg.num_agents)]
        ).to(self.device)
        self.critic = Critic(cfg.state_dim, cfg.hidden).to(self.device)
        self.actor_optimizers = [
            torch.optim.Adam(actor.parameters(), lr=cfg.lr, eps=1e-5)
            for actor in self.actors
        ]
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=cfg.lr, eps=1e-5
        )

    # ------------------------------------------------------------------ helpers
    def _values(self, obs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        value = self.critic(state)
        return value.expand(obs.shape[0])

    def _validate_order(self, order: Optional[Sequence[int]]) -> list[int]:
        if order is None:
            return [int(a) for a in np.random.permutation(self.cfg.num_agents)]
        values = [int(a) for a in order]
        if sorted(values) != list(range(self.cfg.num_agents)):
            raise ValueError(
                f"order must be a permutation of 0..{self.cfg.num_agents - 1}, "
                f"got {values}"
            )
        return values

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
        mask_t = None
        if action_mask is not None:
            mask_t = torch.as_tensor(
                action_mask, dtype=torch.bool, device=self.device
            )
            expected = (self.cfg.num_agents, self.cfg.n_actions)
            if tuple(mask_t.shape) != expected:
                raise ValueError(
                    f"action_mask shape {tuple(mask_t.shape)} does not match "
                    f"{expected}"
                )
            if not bool(mask_t.any(dim=-1).all()):
                raise ValueError("every agent needs at least one legal action")
        logits = torch.stack(
            [
                self.actors[i](obs_t[i])
                for i in range(self.cfg.num_agents)
            ]
        )
        if mask_t is not None:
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
        self,
        buffer: RolloutBuffer,
        last_values: np.ndarray,
        order: Optional[Sequence[int]] = None,
    ) -> dict[str, float]:
        """Sequential HAPPO update over a completed rollout buffer."""
        cfg = self.cfg
        steps = buffer.ptr
        if steps <= 0:
            raise ValueError("cannot update from an empty rollout buffer")
        advantages, returns = buffer.compute_gae(
            last_values, cfg.gamma, cfg.gae_lambda
        )
        # The central critic produces the same value for every agent, so the
        # shared team advantage is identical across columns. Average for
        # numerical robustness and normalise over the rollout.
        advantage_steps = advantages.mean(axis=1).astype(np.float32)
        adv_mean = float(advantage_steps.mean())
        adv_std = float(advantage_steps.std())
        advantage_steps = (advantage_steps - adv_mean) / (adv_std + 1e-8)

        agent_order = self._validate_order(order)
        masks = (
            buffer.action_masks[:steps]
            if buffer.action_masks is not None
            else None
        )

        # M^{i_1} = A(s, a) for the first agent in the permutation.
        joint_factor = advantage_steps.copy()
        prefix_ratios: dict[int, float] = {}
        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        kls: list[float] = []
        joint_factor_scales: list[float] = []

        obs_np = buffer.obs[:steps]
        actions_np = buffer.actions[:steps]
        log_probs_np = buffer.log_probs[:steps]

        for agent in agent_order:
            actor = self.actors[agent]
            optimizer = self.actor_optimizers[agent]
            agent_obs_np = obs_np[:, agent]
            agent_actions_np = actions_np[:, agent]
            agent_log_probs_np = log_probs_np[:, agent]
            agent_masks_np = masks[:, agent] if masks is not None else None

            # PPO epochs over minibatches for this agent, holding M fixed.
            for _ in range(cfg.ppo_epochs):
                indices = np.random.permutation(steps)
                for start in range(0, steps, cfg.minibatch_size):
                    mb = indices[start : start + cfg.minibatch_size]
                    obs_b = torch.as_tensor(
                        agent_obs_np[mb], dtype=torch.float32, device=self.device
                    )
                    act_b = torch.as_tensor(
                        agent_actions_np[mb], dtype=torch.int64, device=self.device
                    )
                    old_logp_b = torch.as_tensor(
                        agent_log_probs_np[mb],
                        dtype=torch.float32,
                        device=self.device,
                    )
                    factor_b = torch.as_tensor(
                        joint_factor[mb],
                        dtype=torch.float32,
                        device=self.device,
                    )
                    mask_b = (
                        torch.as_tensor(
                            agent_masks_np[mb],
                            dtype=torch.bool,
                            device=self.device,
                        )
                        if agent_masks_np is not None
                        else None
                    )
                    logits_b = actor(obs_b)
                    dist = _masked_dist(logits_b, mask_b)
                    logp = dist.log_prob(act_b)
                    ratio = torch.exp(logp - old_logp_b)
                    surrogate = torch.min(
                        ratio * factor_b,
                        torch.clamp(
                            ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef
                        )
                        * factor_b,
                    )
                    entropy = dist.entropy().mean()
                    loss = -surrogate.mean() - cfg.ent_coef * entropy
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        actor.parameters(), cfg.max_grad_norm
                    )
                    optimizer.step()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1) - torch.log(ratio)).mean()
                    policy_losses.append(float(loss.item()))
                    entropies.append(float(entropy.item()))
                    kls.append(float(approx_kl.item()))

            # Propagate the updated policy ratio to the next agent:
            # M^{i_1:m+1} = (pi_new^{i_m} / pi_old^{i_m}) * M^{i_1:m}.
            with torch.no_grad():
                all_obs = torch.as_tensor(
                    agent_obs_np, dtype=torch.float32, device=self.device
                )
                all_act = torch.as_tensor(
                    agent_actions_np, dtype=torch.int64, device=self.device
                )
                all_old_logp = torch.as_tensor(
                    agent_log_probs_np,
                    dtype=torch.float32,
                    device=self.device,
                )
                all_mask = (
                    torch.as_tensor(
                        agent_masks_np, dtype=torch.bool, device=self.device
                    )
                    if agent_masks_np is not None
                    else None
                )
                new_dist = _masked_dist(actor(all_obs), all_mask)
                new_logp = new_dist.log_prob(all_act)
                prefix_ratio = torch.exp(new_logp - all_old_logp)
                prefix_ratios[agent] = float(prefix_ratio.mean().item())
                joint_factor = (
                    joint_factor * prefix_ratio.cpu().numpy()
                ).astype(np.float32)
                joint_factor_scales.append(
                    float(np.abs(joint_factor).mean())
                )

        # Global state-value critic update, matching MAPPO.
        states = torch.as_tensor(buffer.state[:steps], device=self.device)
        targets = torch.as_tensor(
            returns[:, 0], dtype=torch.float32, device=self.device
        )
        for _ in range(cfg.ppo_epochs):
            indices = np.random.permutation(steps)
            for start in range(0, steps, cfg.minibatch_size):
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

        return {
            "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
            "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "approx_kl": float(np.mean(kls)) if kls else 0.0,
            "joint_factor_scale": (
                float(np.mean(joint_factor_scales))
                if joint_factor_scales
                else 0.0
            ),
        }

    # ------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "agent_type": "happo",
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
    ) -> "HAPPO":
        payload = torch.load(path, map_location=device, weights_only=False)
        if payload.get("agent_type") != "happo":
            raise ValueError(
                f"{path} is not a HAPPO checkpoint "
                f"(agent_type={payload.get('agent_type')!r})"
            )
        agent = cls(HAPPOConfig(**payload["config"]), device=device)
        agent.actors.load_state_dict(payload["actors"])
        agent.critic.load_state_dict(payload["critic"])
        return agent
