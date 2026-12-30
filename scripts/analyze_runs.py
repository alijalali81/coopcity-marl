#!/usr/bin/env python3
"""Coordination diagnostics 2.0: evaluate trained runs and export telemetry.

Evaluates trained checkpoints (and optionally hand-coded baselines) with
:mod:`coopcity.diagnostics` and writes:

- ``benchmarks/diagnostics.json`` -- aggregates, per-seed records, per-episode
  arrays, congestion heatmaps and a per-step telemetry sample;
- ``benchmarks/DIAGNOSTICS.md`` -- tables for deadlocks, Gini, hoarding,
  per-shop service time and congestion hot spots;
- ``benchmarks/python_diagnostics.png`` -- congestion heatmap, per-shop service
  times, delivery Gini and deadlock/hoarding rates;
- optional per-episode JSON telemetry files under ``--telemetry-dir``.

Example::

    python3 scripts/analyze_runs.py --algos mappo ippo qmix vdn \
        --seeds 0 1 2 3 4 5 6 7 8 9 --eval-episodes 50 \
        --deadlock-window 20
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coopcity import (  # noqa: E402
    CityConfig,
    CoopCityEnv,
    greedy_action,
    random_action,
    reservation_greedy_action,
)
from coopcity import stats as cstats  # noqa: E402
from coopcity.diagnostics import (  # noqa: E402
    EPISODE_METRIC_KEYS,
    ActionFn,
    evaluate_diagnostics,
    rollout_episode,
)
from scripts.run_sweeps import _json_safe, _load_checkpoint_agent  # noqa: E402

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0

POLICY_LABELS = {
    "mappo": "MAPPO",
    "ippo": "IPPO",
    "qmix": "QMIX",
    "vdn": "VDN",
    "reservation_greedy": "Reservation greedy",
    "greedy": "Greedy",
    "random": "Random",
}
LEARNED_KEYS = ("mappo", "ippo", "qmix", "vdn")
BASELINE_KEYS = ("reservation_greedy", "greedy", "random")
# Episode-level arrays kept in diagnostics.json (small and useful for plots).
STORED_EPISODE_KEYS = (
    "return",
    "steps",
    "success",
    "blocked_moves",
    "invalid_actions",
    "redundant_shop_visits",
    "delivery_imbalance",
    "gini_deliveries",
    "end_cargo",
    "hoarding",
    "avg_cargo_hold_steps",
    "max_delivery_gap",
    "stalled",
    "frozen",
    "state_cycle",
    "deadlock",
)


def _empty_pool(env: CoopCityEnv) -> dict:
    return {
        "episode_values": {key: [] for key in EPISODE_METRIC_KEYS},
        "episode_store": {key: [] for key in STORED_EPISODE_KEYS},
        "shop_service": [[] for _ in env.shops],
        "shop_delivered": [[] for _ in env.shops],
        "delivered_by_agent": [],
        "flags": {
            key: 0
            for key in ("stalled", "frozen", "state_cycle", "deadlock", "hoarding")
        },
        "episodes": 0,
        "occupancy": np.zeros((env.rows, env.cols), dtype=np.int64),
        "blocked_attempts": np.zeros((env.rows, env.cols), dtype=np.int64),
    }


def _accumulate(pool: dict, diag: dict) -> None:
    for episode in diag["per_episode"]:
        for key in EPISODE_METRIC_KEYS:
            pool["episode_values"][key].append(float(episode[key]))
        for key in STORED_EPISODE_KEYS:
            pool["episode_store"][key].append(float(episode[key]))
        for j in range(len(pool["shop_service"])):
            step = episode["shop_service_steps"][j]
            if step is not None:
                pool["shop_service"][j].append(float(step))
            pool["shop_delivered"][j].append(float(episode["shop_delivered"][j]))
        pool["delivered_by_agent"].append(
            [float(v) for v in episode.get("delivered_by_agent", [])]
        )
    for key in pool["flags"]:
        pool["flags"][key] += int(diag["flags"][key])
    pool["episodes"] += int(diag["episodes"])
    pool["occupancy"] += np.asarray(diag["heatmaps"]["occupancy"], dtype=np.int64)
    pool["blocked_attempts"] += np.asarray(
        diag["heatmaps"]["blocked_attempts"], dtype=np.int64
    )


def _heatmap_summary(
    occupancy: np.ndarray, blocked_attempts: np.ndarray, cols: int
) -> dict:
    total_blocked = int(blocked_attempts.sum())
    flat = blocked_attempts.reshape(-1)
    order = np.argsort(flat)[::-1]
    top_cells = []
    for flat_index in order[:5]:
        count = int(flat[flat_index])
        if count <= 0:
            break
        top_cells.append(
            {
                "cell": [int(flat_index // cols), int(flat_index % cols)],
                "blocked_attempts": count,
                "share": float(count / total_blocked) if total_blocked else 0.0,
            }
        )
    return {
        "occupancy": occupancy.tolist(),
        "blocked_attempts": blocked_attempts.tolist(),
        "total_occupancy": int(occupancy.sum()),
        "total_blocked_attempts": total_blocked,
        "top_blocked_cells": top_cells,
    }


def _metric_summaries(
    values: list[float],
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    summary = cstats.summarize(values, n_boot=n_boot, seed=seed)
    return {
        "mean": summary["mean"],
        "std": summary["std"],
        "median": summary["median"],
        "iqm": summary["iqm"],
        "ci95_lo": summary["mean_ci95_lo"],
        "ci95_hi": summary["mean_ci95_hi"],
        "min": summary["min"],
        "max": summary["max"],
        "n": summary["n"],
    }


def _pool_metrics(
    pool: dict,
    env: CoopCityEnv,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Pooled episode-level stats and shop/heatmap aggregates."""
    pooled = {}
    for key in EPISODE_METRIC_KEYS:
        values = pool["episode_values"][key]
        mean, std = (
            (float(np.mean(values)), float(np.std(values)))
            if values
            else (0.0, 0.0)
        )
        pooled[key] = {
            "mean": mean,
            "std": std,
            "n": len(values),
            "ci95_lo": (
                cstats.bootstrap_ci(
                    values, "mean", n_boot=n_boot, seed=seed
                )[0]
                if values
                else float("nan")
            ),
            "ci95_hi": (
                cstats.bootstrap_ci(
                    values, "mean", n_boot=n_boot, seed=seed
                )[1]
                if values
                else float("nan")
            ),
        }
    shop_service = []
    for j, cell in enumerate(env.shops):
        values = pool["shop_service"][j]
        delivered = pool["shop_delivered"][j]
        shop_service.append(
            {
                "shop": j,
                "cell": [int(cell[0]), int(cell[1])],
                "fulfilled_episodes": len(values),
                "unfulfilled_episodes": pool["episodes"] - len(values),
                "mean_service_step": float(np.mean(values)) if values else None,
                "median_service_step": (
                    float(np.median(values)) if values else None
                ),
                "mean_delivered": (
                    float(np.mean(delivered)) if delivered else 0.0
                ),
            }
        )
    per_agent = pool["delivered_by_agent"]
    delivered_by_agent_mean = (
        np.mean(np.asarray(per_agent, dtype=np.float64), axis=0).tolist()
        if per_agent
        else []
    )
    flags = dict(pool["flags"])
    flags["episodes"] = pool["episodes"]
    flags["rates"] = {
        key: (
            float(pool["flags"][key] / pool["episodes"])
            if pool["episodes"]
            else 0.0
        )
        for key in pool["flags"]
    }
    return {
        "pooled_metrics": pooled,
        "flags": flags,
        "shop_service": shop_service,
        "delivered_by_agent_mean": [float(v) for v in delivered_by_agent_mean],
        "heatmaps": _heatmap_summary(
            pool["occupancy"], pool["blocked_attempts"], env.cols
        ),
    }


def _evaluate_learned_policy(
    algo: str,
    seeds: list[int],
    run_root: Path,
    eval_episodes: int,
    eval_seed_base: int,
    deadlock_window: int,
    telemetry_dir: Path | None,
    telemetry_episodes: int,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed_for_boot: int = BOOTSTRAP_SEED,
) -> dict:
    env = CoopCityEnv(CityConfig(seed=eval_seed_base))
    pool = _empty_pool(env)
    per_seed: list[dict] = []
    sample_telemetry: dict | None = None
    for seed_value in seeds:
        run_path = run_root / f"{algo}_seed{seed_value}"
        checkpoint = run_path / "checkpoint.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(
                f"Missing {checkpoint}; train the main benchmark first"
            )
        agent, payload = _load_checkpoint_agent(checkpoint)
        agent_cfg = payload.get("config", {})
        if isinstance(agent_cfg, dict):
            for key in ("num_agents", "obs_dim", "state_dim"):
                if key in agent_cfg and int(agent_cfg[key]) != int(
                    getattr(env, key)
                ):
                    raise ValueError(
                        f"{checkpoint}: {key}={agent_cfg[key]} does not match "
                        f"default env {getattr(env, key)}"
                    )

        def act_fn(obs, state, agent=agent) -> np.ndarray:
            return agent.act(obs, state, deterministic=True)[0]

        diag = evaluate_diagnostics(
            env,
            act_fn,
            episodes=eval_episodes,
            seed_base=eval_seed_base,
            deadlock_window=deadlock_window,
        )
        _accumulate(pool, diag)
        seed_metrics = {
            key: float(diag["metrics"][key]["mean"])
            for key in EPISODE_METRIC_KEYS
        }
        per_seed.append(
            {
                "seed": int(seed_value),
                "checkpoint": str(checkpoint.resolve().relative_to(ROOT.resolve()))
                if checkpoint.resolve().is_relative_to(ROOT.resolve())
                else str(checkpoint),
                "metrics": seed_metrics,
                "flags": dict(diag["flags"]),
                "shop_service": diag["shop_service"],
                "delivered_by_agent_mean": diag["delivered_by_agent_mean"],
            }
        )
        if sample_telemetry is None:
            sample_telemetry = {
                "seed": int(seed_value),
                "eval_seed": int(eval_seed_base),
                "summary": diag["per_episode"][0] if diag["per_episode"] else {},
                "steps": diag["sample_steps"],
            }
        if telemetry_dir is not None and telemetry_episodes > 0:
            telemetry_dir.mkdir(parents=True, exist_ok=True)
            for offset in range(telemetry_episodes):
                eval_seed = eval_seed_base + offset
                rollout = rollout_episode(
                    env, act_fn, seed=eval_seed, deadlock_window=deadlock_window
                )
                payload_out = {
                    "policy": algo,
                    "seed": int(seed_value),
                    "eval_seed": int(eval_seed),
                    "deadlock_window": int(deadlock_window),
                    "summary": rollout["summary"],
                    "steps": rollout["steps"],
                }
                path = telemetry_dir / f"{algo}_seed{seed_value}_ep{eval_seed}.json"
                path.write_text(
                    json.dumps(_json_safe(payload_out), allow_nan=False),
                    encoding="utf-8",
                )

    metrics = {
        key: _metric_summaries(
            [record["metrics"][key] for record in per_seed],
            n_boot=n_boot,
            seed=seed_for_boot,
        )
        for key in EPISODE_METRIC_KEYS
    }
    pooled = _pool_metrics(pool, env, n_boot=n_boot, seed=seed_for_boot)
    return {
        "policy": algo,
        "label": POLICY_LABELS.get(algo, algo),
        "kind": "learned",
        "seeds": [int(s) for s in seeds],
        "eval_episodes_per_seed": int(eval_episodes),
        "deadlock_window": int(deadlock_window),
        "metrics": metrics,
        "pooled_metrics": pooled["pooled_metrics"],
        "flags": pooled["flags"],
        "shop_service": pooled["shop_service"],
        "delivered_by_agent_mean": pooled["delivered_by_agent_mean"],
        "heatmaps": pooled["heatmaps"],
        "episodes": pool["episode_store"],
        "per_seed": per_seed,
        "sample_telemetry": sample_telemetry,
    }


def _evaluate_baseline_policy(
    name: str,
    policy,
    eval_episodes: int,
    eval_seed_base: int,
    deadlock_window: int,
    telemetry_dir: Path | None,
    telemetry_episodes: int,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed_for_boot: int = BOOTSTRAP_SEED,
) -> dict:
    env = CoopCityEnv(CityConfig(seed=eval_seed_base))
    pool = _empty_pool(env)

    if name == "random":
        rng = np.random.default_rng(eval_seed_base)

        def act_fn(obs, state, env=env, rng=rng) -> np.ndarray:
            return random_action(env, rng)

    else:

        def act_fn(obs, state, env=env, policy=policy) -> np.ndarray:
            return policy(env)

    diag = evaluate_diagnostics(
        env,
        act_fn,
        episodes=eval_episodes,
        seed_base=eval_seed_base,
        deadlock_window=deadlock_window,
    )
    _accumulate(pool, diag)
    metrics = {
        key: _metric_summaries(
            [float(v) for v in pool["episode_values"][key]],
            n_boot=n_boot,
            seed=seed_for_boot,
        )
        for key in EPISODE_METRIC_KEYS
    }
    pooled = _pool_metrics(pool, env, n_boot=n_boot, seed=seed_for_boot)
    if telemetry_dir is not None and telemetry_episodes > 0:
        telemetry_dir.mkdir(parents=True, exist_ok=True)
        for offset in range(telemetry_episodes):
            eval_seed = eval_seed_base + offset
            rollout = rollout_episode(
                env, act_fn, seed=eval_seed, deadlock_window=deadlock_window
            )
            payload_out = {
                "policy": name,
                "seed": None,
                "eval_seed": int(eval_seed),
                "deadlock_window": int(deadlock_window),
                "summary": rollout["summary"],
                "steps": rollout["steps"],
            }
            path = telemetry_dir / f"{name}_ep{eval_seed}.json"
            path.write_text(
                json.dumps(_json_safe(payload_out), allow_nan=False),
                encoding="utf-8",
            )
    return {
        "policy": name,
        "label": POLICY_LABELS.get(name, name),
        "kind": "baseline",
        "seeds": [],
        "eval_episodes_per_seed": int(eval_episodes),
        "deadlock_window": int(deadlock_window),
        "metrics": metrics,
        "pooled_metrics": pooled["pooled_metrics"],
        "flags": pooled["flags"],
        "shop_service": pooled["shop_service"],
        "delivered_by_agent_mean": pooled["delivered_by_agent_mean"],
        "heatmaps": pooled["heatmaps"],
        "episodes": pool["episode_store"],
        "per_seed": [],
        "sample_telemetry": {
            "seed": None,
            "eval_seed": int(eval_seed_base),
            "summary": diag["per_episode"][0] if diag["per_episode"] else {},
            "steps": diag["sample_steps"],
        },
    }


def collect_diagnostics(
    algos: list[str],
    seeds: list[int],
    run_root: Path,
    eval_episodes: int = 50,
    eval_seed_base: int = 1000,
    deadlock_window: int = 20,
    include_baselines: bool = True,
    telemetry_dir: Path | None = None,
    telemetry_episodes: int = 1,
) -> dict:
    """Evaluate all requested policies and return the diagnostics payload."""
    policies: dict[str, dict] = {}
    for algo in algos:
        print(f"Diagnostics: {algo} ({len(seeds)} seeds x {eval_episodes} eps)", flush=True)
        policies[algo] = _evaluate_learned_policy(
            algo,
            seeds,
            run_root,
            eval_episodes,
            eval_seed_base,
            deadlock_window,
            telemetry_dir,
            telemetry_episodes,
        )
    if include_baselines:
        for name, policy in (
            ("reservation_greedy", reservation_greedy_action),
            ("greedy", greedy_action),
            ("random", None),
        ):
            print(f"Diagnostics: {name} ({eval_episodes} eps)", flush=True)
            if name == "random":
                # The closure is built inside _evaluate_baseline_policy.
                pass
            policies[name] = _evaluate_baseline_policy(
                name,
                policy,
                eval_episodes,
                eval_seed_base,
                deadlock_window,
                telemetry_dir,
                telemetry_episodes,
            )
    protocol = {
        "run_dir": str(run_root),
        "algos": list(algos),
        "seeds": [int(s) for s in seeds],
        "eval_episodes": int(eval_episodes),
        "eval_seed_base": int(eval_seed_base),
        "deadlock_window": int(deadlock_window),
        "include_baselines": bool(include_baselines),
        "bootstrap": {
            "n_boot": BOOTSTRAP_RESAMPLES,
            "confidence": 0.95,
            "rng_seed": BOOTSTRAP_SEED,
        },
        "flags": {
            "state_cycle": "same (positions, cargo, demand) state visited twice",
            "stalled": "no delivery for >= deadlock_window consecutive steps "
            "after the first delivery, or for an entire episode with no delivery",
            "frozen": "no truck moved and nothing delivered for >= deadlock_window steps",
            "deadlock": "stalled or frozen or state_cycle",
            "hoarding": "crates still in trucks at episode end (end_cargo > 0); "
            "can happen on successful episodes through over-pickup",
        },
    }
    return {"protocol": protocol, "policies": policies}


def _fmt(value, digits: int = 2) -> str:
    if value is None:
        return "-"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "-"
    return f"{number:.{digits}f}"


def _fmt_pct(value, digits: int = 1) -> str:
    if value is None:
        return "-"
    number = float(value)
    if not math.isfinite(number):
        return "-"
    return f"{number * 100.0:.{digits}f}%"


def _policy_stats(policy: dict, key: str) -> dict:
    return policy["metrics"][key]


def _write_diagnostics_markdown(results: dict, path: Path) -> None:
    protocol = results["protocol"]
    policies = results["policies"]
    ordered = [k for k in LEARNED_KEYS if k in policies] + [
        k for k in BASELINE_KEYS if k in policies
    ]
    lines = [
        "# CoopCity coordination diagnostics 2.0",
        "",
        "Generated by `scripts/analyze_runs.py`.",
        "",
        "## Protocol",
        "",
        f"- Deterministic evaluation on {protocol['eval_episodes']} held-out "
        f"episodes per seed (reset seeds {protocol['eval_seed_base']}.."
        f"{protocol['eval_seed_base'] + protocol['eval_episodes'] - 1}); "
        f"learned policies use seeds {protocol['seeds']}.",
        f"- Deadlock/stall window: {protocol['deadlock_window']} consecutive "
        "steps. Learned-policy tables show mean ± std across training seeds "
        "(unit = seed mean over evaluation episodes); baselines show episode-level "
        "mean ± std over evaluation episodes. Flag rates pool all evaluated "
        "episodes.",
        "- Flags: `stalled` = no delivery for at least the window; `frozen` = "
        "no truck moved and nothing delivered for the window; `state_cycle` = "
        "the same `(positions, cargo, demand)` state is visited twice; "
        "`deadlock` = any of those (a suspect indicator, not a proof: a long "
        "delivery gap can also be travel time on the 12x12 grid); `hoarding` "
        "= crates still in trucks at episode end, which can happen on a "
        "successful episode through over-pickup.",
        "- Diagnostics are read-only telemetry layered over `CoopCityEnv`; they "
        "do not change dynamics, rewards or the Unity parity contract.",
        "",
        "## Deadlock, coordination and inequality summary",
        "",
        "| Policy | Episodes | Return | Steps | Success | Blocked | Invalid | "
        "Redundant visits | Delivery imbalance | Gini | Stalled | Frozen | "
        "Cycle | Deadlock | Hoarding | End cargo |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        "---:|---:|---:|",
    ]
    for key in ordered:
        policy = policies[key]
        episodes = int(policy["flags"]["episodes"])
        rates = policy["flags"]["rates"]
        lines.append(
            f"| {policy['label']} | {episodes} | "
            f"{_fmt(_policy_stats(policy, 'return')['mean'])} | "
            f"{_fmt(_policy_stats(policy, 'steps')['mean'], 1)} | "
            f"{_fmt_pct(_policy_stats(policy, 'success')['mean'])} | "
            f"{_fmt(_policy_stats(policy, 'blocked_moves')['mean'])} | "
            f"{_fmt(_policy_stats(policy, 'invalid_actions')['mean'])} | "
            f"{_fmt(_policy_stats(policy, 'redundant_shop_visits')['mean'])} | "
            f"{_fmt(_policy_stats(policy, 'delivery_imbalance')['mean'])} | "
            f"{_fmt(_policy_stats(policy, 'gini_deliveries')['mean'], 3)} | "
            f"{_fmt_pct(rates['stalled'])} | "
            f"{_fmt_pct(rates['frozen'])} | "
            f"{_fmt_pct(rates['state_cycle'])} | "
            f"{_fmt_pct(rates['deadlock'])} | "
            f"{_fmt_pct(rates['hoarding'])} | "
            f"{_fmt(_policy_stats(policy, 'end_cargo')['mean'])} |"
        )

    lines += [
        "",
        "## Hoarding and delivery balance",
        "",
        "| Policy | Pickups / ep | Delivered / ep | Hoarded crates / ep | "
        "Cargo-steps / ep | Avg hold (steps/crate) | Pickup utilisation | "
        "Gini (mean ± std) | Delivered per truck (mean) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for key in ordered:
        policy = policies[key]
        per_truck = ", ".join(
            f"{v:.1f}" for v in policy["delivered_by_agent_mean"]
        )
        gini = _policy_stats(policy, "gini_deliveries")
        lines.append(
            f"| {policy['label']} | "
            f"{_fmt(_policy_stats(policy, 'pickups')['mean'])} | "
            f"{_fmt(_policy_stats(policy, 'delivered')['mean'])} | "
            f"{_fmt(_policy_stats(policy, 'hoarded_crates')['mean'])} | "
            f"{_fmt(_policy_stats(policy, 'cargo_steps')['mean'], 1)} | "
            f"{_fmt(_policy_stats(policy, 'avg_cargo_hold_steps')['mean'])} | "
            f"{_fmt_pct(_policy_stats(policy, 'pickup_utilization')['mean'])} | "
            f"{_fmt(gini['mean'], 3)} ± {_fmt(gini['std'], 3)} | "
            f"{per_truck} |"
        )

    lines += [
        "",
        "## Per-shop service time",
        "",
        "Service step = first step at which a shop's demand reaches zero "
        "(unfulfilled episodes excluded from the service-step mean/median and "
        "counted separately).",
        "",
        "| Policy | Shop | Cell | Fulfilled / episodes | Mean service step | "
        "Median service step | Mean delivered |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for key in ordered:
        policy = policies[key]
        for shop in policy["shop_service"]:
            total = shop["fulfilled_episodes"] + shop["unfulfilled_episodes"]
            lines.append(
                f"| {policy['label']} | {shop['shop']} | "
                f"({shop['cell'][0]}, {shop['cell'][1]}) | "
                f"{shop['fulfilled_episodes']} / {total} | "
                f"{_fmt(shop['mean_service_step'])} | "
                f"{_fmt(shop['median_service_step'])} | "
                f"{_fmt(shop['mean_delivered'])} |"
            )

    lines += [
        "",
        "## Congestion hot spots (blocked move attempts)",
        "",
        "Counts aggregate all evaluated episodes for each policy (learned: "
        "seeds x eval episodes; baselines: eval episodes). `share` is the "
        "fraction of that policy's blocked attempts landing on the cell. "
        "Out-of-bounds blocked attempts are counted in the blocked-move "
        "total but cannot appear in the heatmap.",
        "",
        "| Policy | Total blocked attempts | Top cells: (row, col) count (share) |",
        "|---|---:|---|",
    ]
    for key in ordered:
        policy = policies[key]
        heat = policy["heatmaps"]
        if heat["top_blocked_cells"]:
            top = "; ".join(
                f"({cell['cell'][0]}, {cell['cell'][1]}) "
                f"{cell['blocked_attempts']} ({_fmt_pct(cell['share'])})"
                for cell in heat["top_blocked_cells"]
            )
        else:
            top = "-"
        lines.append(
            f"| {policy['label']} | {heat['total_blocked_attempts']} | {top} |"
        )

    lines += [
        "",
        "## Files",
        "",
        "- `benchmarks/diagnostics.json` - protocol, aggregated metrics, "
        "per-seed records, episode-level arrays, summed heatmaps and one "
        "per-step telemetry sample per policy.",
        "- `benchmarks/DIAGNOSTICS.md` - this report.",
        "- `benchmarks/python_diagnostics.png` - congestion heatmap, per-shop "
        "service times, Gini and deadlock/hoarding rates.",
        "- Optional `--telemetry-dir DIR` exports per-step JSON telemetry "
        "(`<policy>_seed<seed>_ep<eval_seed>.json`).",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _plot_diagnostics(results: dict, path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - plotting is optional
        return

    policies = results["policies"]
    ordered = [k for k in LEARNED_KEYS if k in policies] + [
        k for k in BASELINE_KEYS if k in policies
    ]
    labels = [policies[k]["label"] for k in ordered]
    colors = {
        "mappo": "#1f77b4",
        "ippo": "#ff7f0e",
        "qmix": "#2ca02c",
        "vdn": "#9467bd",
        "reservation_greedy": "#555555",
        "greedy": "#999999",
        "random": "#cccccc",
    }

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # (a) Congestion heatmap for the learned policy with the most blocked moves.
    ax = axes[0, 0]
    learned = [k for k in LEARNED_KEYS if k in policies]
    focus = (
        max(
            learned,
            key=lambda k: policies[k]["metrics"]["blocked_moves"]["mean"],
        )
        if learned
        else ordered[0]
    )
    heat = np.asarray(policies[focus]["heatmaps"]["blocked_attempts"], dtype=float)
    # Mark entity cells for context; trucks' blocked attempts are shown as counts.
    env = CoopCityEnv(CityConfig(seed=1000))
    image = ax.imshow(heat, cmap="Reds", origin="upper")
    for r, c in env.factories:
        ax.scatter([c], [r], marker="s", s=70, facecolors="none", edgecolors="black", linewidths=1.2, label="factory" if (r, c) == env.factories[0] else None)
    for idx, (r, c) in enumerate(env.shops):
        ax.scatter([c], [r], marker="o", s=70, facecolors="none", edgecolors="navy", linewidths=1.2, label="shop" if idx == 0 else None)
    for r in range(heat.shape[0]):
        for c in range(heat.shape[1]):
            if heat[r, c] > 0:
                ax.text(c, r, f"{int(heat[r, c])}", ha="center", va="center", fontsize=6, color="black")
    ax.set_title(
        f"(a) {policies[focus]['label']} blocked-move attempts (all eval episodes)"
    )
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.legend(fontsize=8, loc="lower right")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    # (b) Per-shop mean service step.
    ax = axes[0, 1]
    n_shops = len(env.shops)
    width = 0.8 / max(len(ordered), 1)
    for index, key in enumerate(ordered):
        policy = policies[key]
        xs, ys = [], []
        for shop in policy["shop_service"]:
            if shop["mean_service_step"] is not None:
                xs.append(shop["shop"])
                ys.append(shop["mean_service_step"])
        ax.bar(
            [x + (index - (len(ordered) - 1) / 2) * width for x in xs],
            ys,
            width=width,
            label=policy["label"],
            color=colors.get(key, "#333333"),
            alpha=0.85,
        )
    ax.set_xticks(range(n_shops))
    ax.set_xticklabels([f"shop {j}" for j in range(n_shops)])
    ax.set_ylabel("mean step demand reaches zero")
    ax.set_title("(b) Per-shop service time (fulfilled episodes)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7, ncol=2)

    # (c) Delivery Gini.
    ax = axes[1, 0]
    means = [policies[k]["metrics"]["gini_deliveries"]["mean"] for k in ordered]
    stds = [policies[k]["metrics"]["gini_deliveries"]["std"] for k in ordered]
    x_positions = np.arange(len(ordered))
    ax.bar(
        x_positions,
        means,
        yerr=stds,
        capsize=3,
        color=[colors.get(k, "#333333") for k in ordered],
        alpha=0.85,
    )
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Gini coefficient (delivered crates per truck)")
    ax.set_title("(c) Delivery inequality (mean ± std)")
    ax.grid(axis="y", alpha=0.3)

    # (d) Deadlock / hoarding rates.
    ax = axes[1, 1]
    flag_keys = ["stalled", "frozen", "state_cycle", "deadlock", "hoarding"]
    flag_labels = ["stalled", "frozen", "state cycle", "deadlock", "hoarding"]
    bar_width = 0.8 / len(flag_keys)
    for index, (flag, label) in enumerate(zip(flag_keys, flag_labels)):
        values = [
            policies[k]["flags"]["rates"][flag] * 100.0 for k in ordered
        ]
        ax.bar(
            x_positions + (index - (len(flag_keys) - 1) / 2) * bar_width,
            values,
            width=bar_width,
            label=label,
        )
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("% of evaluated episodes")
    ax.set_title("(d) Deadlock and hoarding episode rates")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7, ncol=2)

    fig.suptitle(
        "CoopCity coordination diagnostics 2.0 "
        f"(window={results['protocol']['deadlock_window']} steps; "
        f"{results['protocol']['eval_episodes']} eval episodes per seed)"
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", default=str(ROOT / "runs")
    )
    parser.add_argument(
        "--algos",
        nargs="+",
        default=list(LEARNED_KEYS),
        choices=list(LEARNED_KEYS),
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=list(range(10))
    )
    parser.add_argument("--eval-episodes", type=int, default=50)
    parser.add_argument("--eval-seed-base", type=int, default=1000)
    parser.add_argument("--deadlock-window", type=int, default=20)
    parser.add_argument("--out-dir", default=str(ROOT / "benchmarks"))
    parser.add_argument("--no-baselines", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--telemetry-dir", default=None)
    parser.add_argument("--telemetry-episodes", type=int, default=1)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = collect_diagnostics(
        algos=list(args.algos),
        seeds=list(args.seeds),
        run_root=Path(args.run_dir),
        eval_episodes=args.eval_episodes,
        eval_seed_base=args.eval_seed_base,
        deadlock_window=args.deadlock_window,
        include_baselines=not args.no_baselines,
        telemetry_dir=Path(args.telemetry_dir) if args.telemetry_dir else None,
        telemetry_episodes=args.telemetry_episodes,
    )
    (out_dir / "diagnostics.json").write_text(
        json.dumps(_json_safe(results), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _write_diagnostics_markdown(results, out_dir / "DIAGNOSTICS.md")
    if not args.no_plots:
        _plot_diagnostics(results, out_dir / "python_diagnostics.png")
    print(f"Wrote diagnostics to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
