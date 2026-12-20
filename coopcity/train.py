#!/usr/bin/env python3
"""Train MAPPO or IPPO on CoopCity and evaluate deterministic policies.

Examples::

    python3 -m coopcity.train --algo mappo --updates 300 --seed 0
    python3 -m coopcity.train --algo ippo --updates 300 --seed 0 --save-dir runs/ippo_s0

The script writes ``checkpoint.pt``, ``metrics.json`` and ``learning_curve.png``
to ``--save-dir`` (default ``runs/<algo>_seed<seed>``).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .baselines import greedy_action, random_action
from .env import CityConfig, NUM_ACTIONS, CoopCityEnv
from .mappo import MAPPO, MAPPOConfig, RolloutBuffer


def _aggregate(results: list[dict]) -> dict[str, float]:
    def stat(key: str) -> tuple[float, float]:
        values = np.asarray([r[key] for r in results], dtype=np.float64)
        return float(values.mean()), float(values.std())

    out: dict[str, float] = {}
    for key in ("return", "delivered_fraction", "success", "steps"):
        mean, std = stat(key)
        out[f"{key}_mean"] = mean
        out[f"{key}_std"] = std
    return out


def evaluate_agent(
    agent: MAPPO, env: CoopCityEnv, episodes: int, seed_base: int = 1000
) -> dict[str, float]:
    """Deterministic (argmax) evaluation on held-out environment seeds."""
    results = []
    for ep in range(episodes):
        obs, state = env.reset(seed=seed_base + ep)
        total = 0.0
        done = False
        info: dict = {}
        while not done:
            actions, _, _ = agent.act(obs, state, deterministic=True)
            obs, state, rewards, dones, info = env.step(actions)
            total += float(rewards[0])
            done = bool(dones[0])
        results.append(
            {
                "return": total,
                "delivered_fraction": 1.0
                - info["remaining_demand"] / max(info["initial_demand"], 1),
                "success": float(info["success"]),
                "steps": float(info["step"]),
            }
        )
    return _aggregate(results)


def evaluate_policy(
    policy, env: CoopCityEnv, episodes: int, seed_base: int = 1000
) -> dict[str, float]:
    """Evaluate a callable ``policy(env) -> actions`` on held-out seeds."""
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
        results.append(
            {
                "return": total,
                "delivered_fraction": 1.0
                - info["remaining_demand"] / max(info["initial_demand"], 1),
                "success": float(info["success"]),
                "steps": float(info["step"]),
            }
        )
    return _aggregate(results)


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
    seed = int(args.seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)

    env_cfg = CityConfig(
        seed=seed,
        shaping_coef=0.0 if args.no_shaping else CityConfig.shaping_coef,
    )
    env = CoopCityEnv(env_cfg)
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
        lr=args.lr,
        rollout_steps=args.rollout_steps,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch_size,
        centralized_critic=(args.algo == "mappo"),
        share_actor=args.share_actor,
    )
    agent = MAPPO(cfg, device=args.device)
    buffer = RolloutBuffer(cfg.rollout_steps, cfg.num_agents, cfg.obs_dim, cfg.state_dim)

    save_dir = (
        Path(args.save_dir)
        if args.save_dir
        else Path("runs") / f"{args.algo}_seed{seed}"
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    eval_env = CoopCityEnv(CityConfig(seed=1000, shaping_coef=env_cfg.shaping_coef))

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
            actions, log_probs, values = agent.act(obs, state)
            next_obs, next_state, rewards, dones, info = env.step(actions)
            buffer.add(obs, state, actions, log_probs, rewards, dones, values)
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
                agent, eval_env, args.eval_episodes, seed_base=1000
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algo", choices=["mappo", "ippo"], default="mappo")
    p.add_argument("--updates", type=int, default=300)
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=256)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--share-actor", action="store_true")
    p.add_argument("--no-shaping", action="store_true")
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
