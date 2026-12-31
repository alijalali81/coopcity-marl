#!/usr/bin/env python3
"""Train MAPPO, IPPO, HAPPO, QMIX or VDN on CoopCity and evaluate deterministic policies.

Examples::

    python3 -m coopcity.train --algo mappo --updates 300 --seed 0
    python3 -m coopcity.train --algo ippo --updates 300 --seed 0 --save-dir runs/ippo_s0
    python3 -m coopcity.train --algo happo --updates 300 --seed 0
    python3 -m coopcity.train --algo qmix --updates 300 --seed 0
    python3 -m coopcity.train --algo vdn --updates 300 --seed 0

The script writes ``checkpoint.pt``, ``metrics.json`` and ``learning_curve.png``
to ``--save-dir`` (default ``runs/<algo>_seed<seed>``).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np

from .baselines import greedy_action, random_action
from .env import (
    CITY_PRESETS,
    CityConfig,
    NUM_ACTIONS,
    CoopCityEnv,
    city_preset_kwargs,
)
from .happo import HAPPO, HAPPOConfig
from .mappo import MAPPO, MAPPOConfig, RolloutBuffer
from .masking import action_mask
from .qmix import QMIX, QMIXConfig, QMIXReplayBuffer


def _env_pair(args: argparse.Namespace, seed: int) -> tuple[CityConfig, CityConfig]:
    """Training and held-out evaluation configs, including research knobs."""
    shaping = getattr(args, "shaping_coef", None)
    if getattr(args, "no_shaping", False):
        shaping = 0.0
    if shaping is None:
        shaping = CityConfig.shaping_coef
    extra = {
        **city_preset_kwargs(str(getattr(args, "preset", "default"))),
        "shaping_coef": float(shaping),
        "capacity": int(getattr(args, "capacity", CityConfig.capacity)),
        "shop_demand_min": int(
            getattr(args, "shop_demand_min", CityConfig.shop_demand_min)
        ),
        "shop_demand_max": int(
            getattr(args, "shop_demand_max", CityConfig.shop_demand_max)
        ),
        "context_features": not bool(
            getattr(args, "no_context_features", False)
        ),
        "agent_capacities": tuple(
            int(v) for v in (getattr(args, "agent_capacities", ()) or ())
        ),
        "agent_speeds": tuple(
            int(v) for v in (getattr(args, "agent_speeds", ()) or ())
        ),
        "demand_arrival_interval": int(
            getattr(
                args,
                "demand_arrival_interval",
                CityConfig.demand_arrival_interval,
            )
        ),
        "demand_arrival_waves": int(
            getattr(args, "demand_arrival_waves", CityConfig.demand_arrival_waves)
        ),
        "demand_arrival_min": int(
            getattr(args, "demand_arrival_min", CityConfig.demand_arrival_min)
        ),
        "demand_arrival_max": int(
            getattr(args, "demand_arrival_max", CityConfig.demand_arrival_max)
        ),
    }
    return CityConfig(seed=seed, **extra), CityConfig(seed=1000, **extra)


def _aggregate(results: list[dict]) -> dict[str, float]:
    def stat(key: str) -> tuple[float, float]:
        values = np.asarray([r[key] for r in results], dtype=np.float64)
        return float(values.mean()), float(values.std())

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
        mean, std = stat(key)
        out[f"{key}_mean"] = mean
        out[f"{key}_std"] = std
    return out


def _episode_eval_record(total: float, info: dict) -> dict[str, float]:
    """Shared per-episode evaluation record, including coordination metrics."""
    deliveries = np.asarray(
        info.get("episode_delivered_by_agent", []), dtype=np.float64
    )
    imbalance = (
        float(deliveries.max() - deliveries.min()) if deliveries.size else 0.0
    )
    return {
        "return": total,
        "delivered_fraction": 1.0
        - info["remaining_demand"] / max(info["initial_demand"], 1),
        "success": float(info["success"]),
        "steps": float(info["step"]),
        "blocked_moves": float(info.get("blocked_moves", 0)),
        "invalid_actions": float(info.get("invalid_actions", 0)),
        "redundant_shop_visits": float(info.get("episode_redundant_shop_visits", 0)),
        "delivery_imbalance": imbalance,
    }


def evaluate_agent(
    agent,
    env: CoopCityEnv,
    episodes: int,
    seed_base: int = 1000,
    mask_actions: Optional[bool] = None,
) -> dict[str, float]:
    """Deterministic (argmax) evaluation on held-out environment seeds.

    ``mask_actions`` selects conservative legality masking at evaluation time:
    ``None`` follows the agent's own training configuration, ``True`` forces
    masking (useful for evaluating an unmasked checkpoint post hoc) and
    ``False`` disables it.
    """
    if mask_actions is None:
        mask_actions = bool(
            getattr(getattr(agent, "cfg", None), "mask_actions", False)
        )
    results = []
    for ep in range(episodes):
        obs, state = env.reset(seed=seed_base + ep)
        total = 0.0
        done = False
        info: dict = {}
        while not done:
            if mask_actions:
                actions, _, _ = agent.act(
                    obs, state, deterministic=True, action_mask=action_mask(env)
                )
            else:
                actions, _, _ = agent.act(obs, state, deterministic=True)
            obs, state, rewards, dones, info = env.step(actions)
            total += float(rewards[0])
            done = bool(dones[0])
        results.append(_episode_eval_record(total, info))
    return _aggregate(results)


def evaluate_policy_episodes(
    policy, env: CoopCityEnv, episodes: int, seed_base: int = 1000
) -> list[dict[str, float]]:
    """Per-episode evaluation records for a callable ``policy(env) -> actions``."""
    results = []
    for ep in range(episodes):
        obs, state = env.reset(seed=seed_base + ep)
        total = 0.0
        done = False
        info: dict = {}
        while not done:
            actions = policy(env)
            obs, state, rewards, dones, info = env.step(actions)
            total += float(rewards[0])
            done = bool(dones[0])
        results.append(_episode_eval_record(total, info))
    return results


def evaluate_policy(
    policy, env: CoopCityEnv, episodes: int, seed_base: int = 1000
) -> dict[str, float]:
    """Evaluate a callable ``policy(env) -> actions`` on held-out seeds."""
    return _aggregate(evaluate_policy_episodes(policy, env, episodes, seed_base))


def _plot(metrics: dict, path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - plotting is optional
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    returns = np.asarray(metrics["episode_returns"], dtype=np.float64)
    ax = axes[0]
    if returns.size:
        window = min(20, returns.size)
        rolling = np.convolve(returns, np.ones(window) / window, mode="valid")
        ax.plot(np.arange(window, returns.size + 1), rolling, label="train (rolling mean)")
        ax.plot(np.arange(1, returns.size + 1), returns, alpha=0.2, label="train episode")
    ax.set_xlabel("episode")
    ax.set_ylabel("team return")
    ax.set_title("Training return (shared reward)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    eval_points = metrics.get("eval_history", [])
    if eval_points:
        xs = [p["update"] for p in eval_points]
        mean = [p["return_mean"] for p in eval_points]
        std = [p["return_std"] for p in eval_points]
        delivered = [p["delivered_fraction_mean"] * 10.0 for p in eval_points]
        ax.plot(xs, mean, marker="o", label="deterministic eval return")
        ax.fill_between(
            xs,
            np.asarray(mean) - np.asarray(std),
            np.asarray(mean) + np.asarray(std),
            alpha=0.15,
        )
        ax.plot(xs, delivered, marker="s", linestyle="--", label="delivered fraction x10")
    ax.set_xlabel("update")
    ax.set_title("Held-out deterministic evaluation")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def train(args: argparse.Namespace) -> dict:
    if getattr(args, "algo", "mappo") in ("qmix", "vdn"):
        return _train_value_based(args)

    seed = int(args.seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)

    env_cfg, eval_cfg = _env_pair(args, seed)
    env = CoopCityEnv(env_cfg)
    lr = float(args.lr) if getattr(args, "lr", None) is not None else 3e-4
    mask_actions = bool(getattr(args, "mask_actions", False))
    algo = str(args.algo)
    if algo == "happo":
        cfg = HAPPOConfig(
            num_agents=env.num_agents,
            obs_dim=env.obs_dim,
            state_dim=env.state_dim,
            n_actions=NUM_ACTIONS,
            hidden=args.hidden,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_coef=args.clip_coef,
            ent_coef=args.ent_coef,
            lr=lr,
            rollout_steps=args.rollout_steps,
            ppo_epochs=args.ppo_epochs,
            minibatch_size=args.minibatch_size,
            mask_actions=mask_actions,
        )
        agent = HAPPO(cfg, device=args.device)
    else:
        cfg = MAPPOConfig(
            num_agents=env.num_agents,
            obs_dim=env.obs_dim,
            state_dim=env.state_dim,
            n_actions=NUM_ACTIONS,
            hidden=args.hidden,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_coef=args.clip_coef,
            ent_coef=args.ent_coef,
            lr=lr,
            rollout_steps=args.rollout_steps,
            ppo_epochs=args.ppo_epochs,
            minibatch_size=args.minibatch_size,
            centralized_critic=(algo == "mappo"),
            share_actor=args.share_actor,
            mask_actions=mask_actions,
        )
        agent = MAPPO(cfg, device=args.device)
    buffer = RolloutBuffer(cfg.rollout_steps, cfg.num_agents, cfg.obs_dim, cfg.state_dim)

    save_dir = (
        Path(args.save_dir)
        if args.save_dir
        else Path("runs") / f"{args.algo}_seed{seed}"
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    eval_env = CoopCityEnv(eval_cfg)

    episode_returns: list[float] = []
    episode_delivered: list[float] = []
    episode_steps: list[float] = []
    eval_history: list[dict] = []
    update_history: list[dict] = []

    obs, state = env.reset(seed=seed)
    episode_return = 0.0
    start_time = time.time()

    for update in range(1, args.updates + 1):
        for _ in range(cfg.rollout_steps):
            if mask_actions:
                step_mask = action_mask(env)
                actions, log_probs, values = agent.act(
                    obs, state, action_mask=step_mask
                )
            else:
                step_mask = None
                actions, log_probs, values = agent.act(obs, state)
            next_obs, next_state, rewards, dones, info = env.step(actions)
            buffer.add(
                obs,
                state,
                actions,
                log_probs,
                rewards,
                dones,
                values,
                action_masks=step_mask,
            )
            episode_return += float(rewards[0])
            obs, state = next_obs, next_state
            if dones[0]:
                episode_returns.append(episode_return)
                episode_delivered.append(
                    1.0 - info["remaining_demand"] / max(info["initial_demand"], 1)
                )
                episode_steps.append(float(info["step"]))
                episode_return = 0.0
                obs, state = env.reset()

        if mask_actions:
            _, _, last_values = agent.act(
                obs, state, action_mask=action_mask(env)
            )
        else:
            _, _, last_values = agent.act(obs, state)
        losses = agent.update(buffer, last_values)
        buffer.reset()

        recent = episode_returns[-20:]
        record = {
            "update": update,
            "train_return_last20": float(np.mean(recent)) if recent else 0.0,
            "train_episodes": len(episode_returns),
            **losses,
        }
        update_history.append(record)

        if args.eval_every > 0 and (update % args.eval_every == 0 or update == args.updates):
            evaluation = evaluate_agent(
                agent,
                eval_env,
                args.eval_episodes,
                seed_base=1000,
                mask_actions=mask_actions,
            )
            eval_history.append({"update": update, **evaluation})
            print(
                f"[{args.algo} seed{seed}] update {update}/{args.updates} "
                f"train={record['train_return_last20']:.2f} "
                f"eval_return={evaluation['return_mean']:.2f} "
                f"delivered={evaluation['delivered_fraction_mean']:.2%} "
                f"success={evaluation['success_mean']:.0%}",
                flush=True,
            )
        elif update == 1 or update % max(1, args.updates // 5) == 0:
            print(
                f"[{args.algo} seed{seed}] update {update}/{args.updates} "
                f"train={record['train_return_last20']:.2f}",
                flush=True,
            )

    wall_time = time.time() - start_time
    agent.save(save_dir / "checkpoint.pt")
    metrics = {
        "algo": args.algo,
        "seed": seed,
        "config": asdict(cfg),
        "env_config": asdict(env_cfg),
        "wall_time_sec": wall_time,
        "episode_returns": episode_returns,
        "episode_delivered_fraction": episode_delivered,
        "episode_steps": episode_steps,
        "update_history": update_history,
        "eval_history": eval_history,
        "final_eval": eval_history[-1] if eval_history else None,
    }
    with open(save_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    if not args.no_plot:
        _plot(metrics, save_dir / "learning_curve.png")
    print(f"Saved to {save_dir} in {wall_time:.1f}s", flush=True)
    return metrics


def _train_value_based(args: argparse.Namespace) -> dict:
    """Off-policy QMIX / VDN training loop with the same logging contract."""
    algo = args.algo
    seed = int(args.seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)

    updates = int(args.updates)
    rollout_steps = int(getattr(args, "rollout_steps", 256))
    hidden = int(getattr(args, "hidden", 128))
    lr = float(args.lr) if getattr(args, "lr", None) is not None else 1e-4
    gamma = float(getattr(args, "gamma", 0.99))
    device = getattr(args, "device", "cpu")
    eval_every = int(getattr(args, "eval_every", 50))
    eval_episodes = int(getattr(args, "eval_episodes", 20))

    env_cfg, eval_cfg = _env_pair(args, seed)
    env = CoopCityEnv(env_cfg)
    eval_env = CoopCityEnv(eval_cfg)
    mask_actions = bool(getattr(args, "mask_actions", False))
    cfg = QMIXConfig(
        num_agents=env.num_agents,
        obs_dim=env.obs_dim,
        state_dim=env.state_dim,
        n_actions=NUM_ACTIONS,
        hidden=hidden,
        mixer_hidden=int(getattr(args, "mixer_hidden", 64)),
        gamma=gamma,
        lr=lr,
        batch_size=int(getattr(args, "batch_size", 64)),
        buffer_capacity=int(getattr(args, "buffer_capacity", 50_000)),
        warmup_steps=int(getattr(args, "warmup_steps", 2_000)),
        train_every=max(1, int(getattr(args, "train_every", 4))),
        target_update_interval=int(
            getattr(args, "target_update_interval", 200)
        ),
        epsilon_start=float(getattr(args, "epsilon_start", 1.0)),
        epsilon_end=float(getattr(args, "epsilon_end", 0.05)),
        epsilon_anneal_steps=int(
            getattr(args, "epsilon_anneal_steps", 50_000)
        ),
        vdn=(algo == "vdn"),
        mask_actions=mask_actions,
    )
    agent = QMIX(cfg, device=device)
    buffer = QMIXReplayBuffer(
        cfg.buffer_capacity, cfg.num_agents, cfg.obs_dim, cfg.state_dim
    )

    save_dir = (
        Path(args.save_dir)
        if args.save_dir
        else Path("runs") / f"{algo}_seed{seed}"
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    episode_returns: list[float] = []
    episode_delivered: list[float] = []
    episode_steps: list[float] = []
    eval_history: list[dict] = []
    update_history: list[dict] = []

    obs, state = env.reset(seed=seed)
    episode_return = 0.0
    total_steps = 0
    start_time = time.time()

    for update in range(1, updates + 1):
        td_losses: list[float] = []
        mean_qs: list[float] = []
        for _ in range(rollout_steps):
            agent.epsilon = agent.epsilon_at(total_steps)
            if mask_actions:
                current_mask = action_mask(env)
                actions, _, _ = agent.act(
                    obs, state, action_mask=current_mask
                )
            else:
                actions, _, _ = agent.act(obs, state)
            next_obs, next_state, rewards, dones, info = env.step(actions)
            done = bool(dones[0])
            next_mask = action_mask(env) if mask_actions else None
            buffer.add(
                obs,
                state,
                actions,
                float(rewards[0]),
                next_obs,
                next_state,
                float(done),
                next_action_mask=next_mask,
            )
            total_steps += 1
            episode_return += float(rewards[0])
            obs, state = next_obs, next_state
            if done:
                episode_returns.append(episode_return)
                episode_delivered.append(
                    1.0 - info["remaining_demand"] / max(info["initial_demand"], 1)
                )
                episode_steps.append(float(info["step"]))
                episode_return = 0.0
                obs, state = env.reset()
            if (
                len(buffer) >= cfg.batch_size
                and total_steps > cfg.warmup_steps
                and total_steps % cfg.train_every == 0
            ):
                stats = agent.update(buffer.sample(cfg.batch_size))
                td_losses.append(stats["td_loss"])
                mean_qs.append(stats["mean_q"])

        recent = episode_returns[-20:]
        record = {
            "update": update,
            "train_return_last20": float(np.mean(recent)) if recent else 0.0,
            "train_episodes": len(episode_returns),
            "td_loss": float(np.mean(td_losses)) if td_losses else 0.0,
            "mean_q": float(np.mean(mean_qs)) if mean_qs else 0.0,
            "epsilon": float(agent.epsilon),
            "env_steps": total_steps,
            "grad_steps": agent.grad_steps,
        }
        update_history.append(record)

        if eval_every > 0 and (update % eval_every == 0 or update == updates):
            evaluation = evaluate_agent(
                agent,
                eval_env,
                eval_episodes,
                seed_base=1000,
                mask_actions=mask_actions,
            )
            eval_history.append({"update": update, **evaluation})
            print(
                f"[{algo} seed{seed}] update {update}/{updates} "
                f"train={record['train_return_last20']:.2f} "
                f"eval_return={evaluation['return_mean']:.2f} "
                f"delivered={evaluation['delivered_fraction_mean']:.2%} "
                f"success={evaluation['success_mean']:.0%} "
                f"eps={record['epsilon']:.2f}",
                flush=True,
            )
        elif update == 1 or update % max(1, updates // 5) == 0:
            print(
                f"[{algo} seed{seed}] update {update}/{updates} "
                f"train={record['train_return_last20']:.2f} "
                f"eps={record['epsilon']:.2f}",
                flush=True,
            )

    wall_time = time.time() - start_time
    agent.save(save_dir / "checkpoint.pt")
    metrics = {
        "algo": algo,
        "seed": seed,
        "config": asdict(cfg),
        "env_config": asdict(env_cfg),
        "wall_time_sec": wall_time,
        "grad_steps": agent.grad_steps,
        "episode_returns": episode_returns,
        "episode_delivered_fraction": episode_delivered,
        "episode_steps": episode_steps,
        "update_history": update_history,
        "eval_history": eval_history,
        "final_eval": eval_history[-1] if eval_history else None,
    }
    with open(save_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    if not getattr(args, "no_plot", False):
        _plot(metrics, save_dir / "learning_curve.png")
    print(f"Saved to {save_dir} in {wall_time:.1f}s", flush=True)
    return metrics


def _parse_int_tuple(value: str) -> tuple[int, ...]:
    """Parse a comma-separated per-agent list (e.g. ``1,2,3``)."""
    text = value.strip()
    if not text:
        return ()
    parts = [part.strip() for part in text.split(",")]
    if any(not part for part in parts):
        raise argparse.ArgumentTypeError(
            f"expected comma-separated integers, got {value!r}"
        )
    try:
        values = tuple(int(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected comma-separated integers, got {value!r}"
        ) from exc
    if any(v < 1 for v in values):
        raise argparse.ArgumentTypeError("per-agent values must be >= 1")
    return values


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--algo",
        choices=["mappo", "ippo", "happo", "qmix", "vdn"],
        default="mappo",
    )
    p.add_argument("--updates", type=int, default=300)
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=256)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--share-actor", action="store_true")
    p.add_argument("--no-shaping", action="store_true")
    p.add_argument("--shaping-coef", type=float, default=None)
    p.add_argument(
        "--no-context-features",
        action="store_true",
        help="ablate the four context flags and nearest-target offset entries",
    )
    p.add_argument(
        "--mask-actions",
        action="store_true",
        help="constrain acting (and training) to conservative legal actions",
    )
    p.add_argument(
        "--preset",
        choices=sorted(CITY_PRESETS),
        default="default",
        help="city layout/agent-count preset for scaling studies",
    )
    p.add_argument("--capacity", type=int, default=CityConfig.capacity)
    p.add_argument("--shop-demand-min", type=int, default=CityConfig.shop_demand_min)
    p.add_argument("--shop-demand-max", type=int, default=CityConfig.shop_demand_max)
    p.add_argument(
        "--agent-capacities",
        type=_parse_int_tuple,
        default=(),
        metavar="C1,C2,...",
        help="per-agent capacities (empty = homogeneous --capacity)",
    )
    p.add_argument(
        "--agent-speeds",
        type=_parse_int_tuple,
        default=(),
        metavar="S1,S2,...",
        help="per-agent cells moved per move action (empty = all 1)",
    )
    p.add_argument(
        "--demand-arrival-interval",
        type=int,
        default=CityConfig.demand_arrival_interval,
        help="steps between dynamic-demand arrival waves (0 = static)",
    )
    p.add_argument(
        "--demand-arrival-waves",
        type=int,
        default=CityConfig.demand_arrival_waves,
        help="number of additional demand waves arriving during an episode",
    )
    p.add_argument(
        "--demand-arrival-min",
        type=int,
        default=CityConfig.demand_arrival_min,
        help="minimum crates added by each demand wave",
    )
    p.add_argument(
        "--demand-arrival-max",
        type=int,
        default=CityConfig.demand_arrival_max,
        help="maximum crates added by each demand wave",
    )
    # QMIX/VDN options.
    p.add_argument("--mixer-hidden", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--buffer-capacity", type=int, default=50_000)
    p.add_argument("--warmup-steps", type=int, default=2_000)
    p.add_argument("--train-every", type=int, default=4)
    p.add_argument("--target-update-interval", type=int, default=200)
    p.add_argument("--epsilon-start", type=float, default=1.0)
    p.add_argument("--epsilon-end", type=float, default=0.05)
    p.add_argument("--epsilon-anneal-steps", type=int, default=50_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--device", default="cpu")
    p.add_argument("--save-dir", default=None)
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    train(parse_args(argv))


if __name__ == "__main__":
    main()
