#!/usr/bin/env python3
"""Evaluate baselines and trained checkpoints, then write results and plots.

Example (from the repository root)::

    python3 scripts/run_benchmarks.py --seeds 0 1 2 3 4 --eval-episodes 50

Expects checkpoints at ``runs/<algo>_seed<seed>/checkpoint.pt`` as written by
``python3 -m coopcity.train ... --save-dir runs/<algo>_seed<seed>``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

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
from coopcity.mappo import MAPPO  # noqa: E402
from coopcity.qmix import QMIX  # noqa: E402
from coopcity.stats import (  # noqa: E402
    bootstrap_ci,
    bootstrap_diff_ci,
    performance_profile,
    prob_of_improvement,
    steps_to_threshold,
    summarize,
)
from coopcity.train import (  # noqa: E402
    _aggregate,
    evaluate_agent,
    evaluate_policy_episodes,
)

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
SAMPLE_EFFICIENCY_THRESHOLDS = (10.0, 11.0, 12.0)

# Two-sided 95% Student-t critical values (df -> t), with interpolation
# between the tabulated knots and the normal limit beyond 120. Keeping the
# small table avoids adding SciPy to the dependency list.
_T95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
    7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
    13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
    19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
    25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
    40: 2.021, 50: 2.009, 60: 2.000, 80: 1.990, 100: 1.984, 120: 1.980,
    float("inf"): 1.960,
}


def _t_critical_95(df: int) -> float:
    if df < 1:
        return float("nan")
    if df in _T95:
        return _T95[df]
    knots = sorted(_T95)
    lower = max(k for k in knots if k <= df)
    upper = min(k for k in knots if k >= df)
    if lower == upper:
        return _T95[lower]
    span = upper - lower
    return _T95[lower] + (_T95[upper] - _T95[lower]) * (df - lower) / span


def _ci95_from_values(values: list[float]) -> float:
    """Half-width of the t-based 95% CI for the mean of raw samples."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n < 2:
        return 0.0
    return float(_t_critical_95(n - 1) * arr.std(ddof=1) / np.sqrt(n))


def _ci95_from_population_std(std: float, n: int) -> float:
    """95% CI half-width given a ddof=0 std and sample count."""
    if n < 2:
        return 0.0
    sample_std = std * np.sqrt(n / (n - 1))
    return float(_t_critical_95(n - 1) * sample_std / np.sqrt(n))


def _add_episode_ci(stats: dict, episodes: int) -> dict:
    out = dict(stats)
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
        out[f"{key}_ci95"] = _ci95_from_population_std(
            stats[f"{key}_std"], episodes
        )
    return out


EVAL_METRICS = (
    "return_mean",
    "delivered_fraction_mean",
    "success_mean",
    "steps_mean",
    "blocked_moves_mean",
    "invalid_actions_mean",
    "redundant_shop_visits_mean",
    "delivery_imbalance_mean",
)


def _stats_over_seeds(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std())


def evaluate_baselines(eval_episodes: int, seed_base: int) -> dict:
    env = CoopCityEnv(CityConfig(seed=seed_base))
    rng = np.random.default_rng(seed_base)
    policies = {
        "random": lambda e: random_action(e, rng),
        "greedy": greedy_action,
        "reservation_greedy": reservation_greedy_action,
    }
    out: dict[str, dict] = {}
    for name, policy in policies.items():
        records = evaluate_policy_episodes(policy, env, eval_episodes, seed_base)
        stats = _add_episode_ci(_aggregate(records), eval_episodes)
        stats["episode_returns"] = [float(r["return"]) for r in records]
        out[name] = stats
    return out


def evaluate_runs(
    algos: list[str], seeds: list[int], eval_episodes: int, seed_base: int, run_dir: Path
) -> dict:
    env = CoopCityEnv(CityConfig(seed=seed_base))
    out: dict[str, list[dict]] = {}
    for algo in algos:
        out[algo] = []
        for seed in seeds:
            run_path = run_dir / f"{algo}_seed{seed}"
            checkpoint = run_path / "checkpoint.pt"
            if not checkpoint.exists():
                raise FileNotFoundError(
                    f"Missing {checkpoint}; train it with coopcity.train first"
                )
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            agent_type = payload.get("agent_type")
            if agent_type is None:
                agent_type = "qmix" if "vdn" in payload.get("config", {}) else "mappo"
            if agent_type in ("qmix", "vdn"):
                agent = QMIX.from_checkpoint(checkpoint, device="cpu")
            elif agent_type == "happo":
                from coopcity.happo import HAPPO

                agent = HAPPO.from_checkpoint(checkpoint, device="cpu")
            else:
                agent = MAPPO.from_checkpoint(checkpoint, device="cpu")
            stats = _add_episode_ci(
                evaluate_agent(agent, env, eval_episodes, seed_base), eval_episodes
            )
            metrics_path = run_path / "metrics.json"
            train_metrics = (
                json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
            )
            out[algo].append(
                {
                    "seed": seed,
                    "eval": stats,
                    "checkpoint": str(checkpoint),
                    "config": train_metrics.get("config", {}),
                    "wall_time_sec": train_metrics.get("wall_time_sec"),
                    "grad_steps": train_metrics.get("grad_steps"),
                    "episode_returns": train_metrics.get("episode_returns", []),
                    "eval_history": train_metrics.get("eval_history", []),
                }
            )
    return out


def _aggregate_runs(runs: list[dict]) -> dict[str, float]:
    agg: dict[str, float] = {}
    for key in EVAL_METRICS:
        values = [r["eval"][key] for r in runs]
        mean, std = _stats_over_seeds(values)
        agg[f"{key}_mean"] = mean
        agg[f"{key}_std"] = std
        agg[f"{key}_ci95"] = _ci95_from_values(values)
    return agg


def _optimizer_steps_per_seed(config: dict, updates: int) -> int | None:
    """Derive PPO actor + critic optimizer steps from a saved train config."""
    try:
        steps = int(config["rollout_steps"])
        epochs = int(config["ppo_epochs"])
        minibatch = max(1, int(config["minibatch_size"]))
        agents = int(config["num_agents"])
    except (KeyError, TypeError, ValueError):
        return None
    if config.get("share_actor"):
        actor = epochs * math.ceil(steps * agents / minibatch)
    else:
        actor = epochs * agents * math.ceil(steps / minibatch)
    if config.get("centralized_critic"):
        critic = epochs * math.ceil(steps / minibatch)
    else:
        critic = epochs * agents * math.ceil(steps / minibatch)
    return int(updates * (actor + critic))


def _build_reliability(
    baselines: dict,
    algorithms: dict,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Robust summaries and pairwise bootstrap comparisons for eval return."""
    scores: dict[str, list[float]] = {}
    units: dict[str, str] = {}
    for key in ("random", "greedy", "reservation_greedy"):
        if key in baselines:
            scores[key] = [float(v) for v in baselines[key].get("episode_returns", [])]
            units[key] = "held-out evaluation episodes"
    for algo, data in algorithms.items():
        scores[algo] = [
            float(run["eval"]["return_mean"]) for run in data["runs"]
        ]
        units[algo] = "training seeds (per-seed mean over held-out episodes)"

    summaries = {
        key: summarize(values, n_boot=n_boot, confidence=0.95, seed=seed)
        for key, values in scores.items()
        if values
    }
    learned = list(algorithms.keys())
    prob_matrix = {
        a: {b: prob_of_improvement(scores[a], scores[b]) for b in learned}
        for a in learned
    }
    contrasts = []
    for i, a in enumerate(learned):
        for b in learned[i + 1 :]:
            mean_diff, mean_lo, mean_hi = bootstrap_diff_ci(
                scores[a], scores[b], stat="mean", n_boot=n_boot, seed=seed
            )
            iqm_diff, iqm_lo, iqm_hi = bootstrap_diff_ci(
                scores[a], scores[b], stat="iqm", n_boot=n_boot, seed=seed
            )
            contrasts.append(
                {
                    "a": a,
                    "b": b,
                    "mean_diff": mean_diff,
                    "mean_diff_ci95": [mean_lo, mean_hi],
                    "iqm_diff": iqm_diff,
                    "iqm_diff_ci95": [iqm_lo, iqm_hi],
                    "prob_a_gt_b": prob_of_improvement(scores[a], scores[b]),
                }
            )
    return {
        "method": {
            "confidence": 0.95,
            "n_boot": n_boot,
            "rng_seed": seed,
            "iqm": (
                "mean of observations between the 25th and 75th percentiles "
                "(inclusive), matching rliable's IQM"
            ),
            "bootstrap": (
                "percentile bootstrap resampling the unit of observation with "
                "replacement"
            ),
            "units": units,
        },
        "summaries": summaries,
        "pairwise_learned": {
            "prob_improvement": prob_matrix,
            "contrasts": contrasts,
        },
    }


def _build_compute(
    algorithms: dict,
    protocol: dict,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Compute-matched view: steps, wall-clock, and time to return thresholds."""
    updates = int(protocol["updates"])
    env_steps = int(protocol["env_steps"])
    rollout_steps = int(protocol["rollout_steps"])
    out: dict = {
        "notes": [
            "All learned policies use the same environment-step budget per seed.",
            "PPO optimizer steps are derived from epochs x minibatches x actor/critic passes; QMIX/VDN counts are recorded gradient steps.",
            "Wall-clock is measured on local CPU during training; timings are indicative rather than a hardware benchmark.",
            "Estimated wall-clock to threshold scales full-run wall time by first_threshold_update / updates.",
        ],
        "baselines": "Heuristic baselines are training-free (0 training environment steps).",
        "thresholds": list(SAMPLE_EFFICIENCY_THRESHOLDS),
        "learned": {},
    }
    for algo, data in algorithms.items():
        runs = data["runs"]
        walls = [
            float(run["wall_time_sec"])
            for run in runs
            if run.get("wall_time_sec") is not None
        ]
        throughput = [env_steps / w for w in walls if w > 0]
        wall_summary = (
            summarize(walls, n_boot=n_boot, seed=seed) if walls else None
        )
        throughput_summary = (
            summarize(throughput, n_boot=n_boot, seed=seed) if throughput else None
        )

        recorded = [
            int(run["grad_steps"])
            for run in runs
            if run.get("grad_steps") is not None
        ]
        optimizer_summary: dict | None = None
        if recorded:
            optimizer_summary = {
                "value": int(round(float(np.mean(recorded)))),
                "min": int(min(recorded)),
                "max": int(max(recorded)),
                "source": "recorded gradient steps",
            }
        else:
            derived = [
                _optimizer_steps_per_seed(run.get("config", {}), updates)
                for run in runs
            ]
            derived = [v for v in derived if v is not None]
            if derived:
                optimizer_summary = {
                    "value": int(round(float(np.mean(derived)))),
                    "min": int(min(derived)),
                    "max": int(max(derived)),
                    "source": "derived from PPO epochs/minibatches (actor + critic optimizer steps)",
                }

        curve_means = []
        for run in runs:
            vals = [
                float(point["return_mean"])
                for point in run.get("eval_history", [])
                if "return_mean" in point
            ]
            if vals:
                curve_means.append(float(np.mean(vals)))
        curve_summary = (
            summarize(curve_means, n_boot=n_boot, seed=seed)
            if curve_means
            else None
        )

        threshold_rows = []
        for threshold in SAMPLE_EFFICIENCY_THRESHOLDS:
            reached = []
            for run in runs:
                update = steps_to_threshold(run.get("eval_history", []), threshold)
                if update is None:
                    continue
                wall = run.get("wall_time_sec")
                est_wall = (
                    float(wall) * update / updates
                    if wall is not None and updates > 0
                    else None
                )
                reached.append(
                    {
                        "seed": run["seed"],
                        "update": update,
                        "env_steps": update * rollout_steps,
                        "est_wall_sec": est_wall,
                    }
                )
            row: dict = {
                "threshold": threshold,
                "reached_seeds": len(reached),
                "total_seeds": len(runs),
                "median_update": None,
                "median_env_steps": None,
                "median_est_wall_sec": None,
            }
            if reached:
                row["median_update"] = float(
                    np.median([x["update"] for x in reached])
                )
                row["median_env_steps"] = float(
                    np.median([x["env_steps"] for x in reached])
                )
                ests = [
                    x["est_wall_sec"]
                    for x in reached
                    if x["est_wall_sec"] is not None
                ]
                row["median_est_wall_sec"] = (
                    float(np.median(ests)) if ests else None
                )
            threshold_rows.append(row)

        out["learned"][algo] = {
            "seeds": len(runs),
            "env_steps_per_seed": env_steps,
            "total_env_steps": env_steps * len(runs),
            "optimizer_steps_per_seed": optimizer_summary,
            "wall_time_sec": wall_summary,
            "env_steps_per_sec": throughput_summary,
            "mean_eval_return_over_training": curve_summary,
            "thresholds": threshold_rows,
        }
    return out


def _plot(results: dict, out_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover
        return

    plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3})

    colors = {
        "random": "tab:red",
        "greedy": "tab:green",
        "reservation_greedy": "#0d9488",
        "mappo": "tab:blue",
        "ippo": "tab:purple",
        "qmix": "#f59e0b",
        "vdn": "#db2777",
    }
    short_names = {
        "random": "random",
        "greedy": "greedy",
        "reservation_greedy": "res. greedy",
        "mappo": "MAPPO",
        "ippo": "IPPO",
        "qmix": "QMIX",
        "vdn": "VDN",
    }

    # Learning curves: rolling training return per algorithm (mean across seeds).
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    for algo, data in results["algorithms"].items():
        runs = data["runs"]
        curves = [np.asarray(r["episode_returns"], dtype=np.float64) for r in runs]
        curves = [c for c in curves if c.size]
        if not curves:
            continue
        length = min(len(c) for c in curves)
        stacked = np.stack([c[:length] for c in curves])
        window = min(20, length)
        kernel = np.ones(window) / window
        rolling = np.stack(
            [np.convolve(row, kernel, mode="valid") for row in stacked]
        )
        x = np.arange(window, length + 1)
        ax.plot(
            x,
            rolling.mean(axis=0),
            color=colors.get(algo),
            label=f"{algo.upper()} (mean ± 1 std over seeds)",
        )
        if len(curves) > 1:
            ax.fill_between(
                x,
                rolling.mean(axis=0) - rolling.std(axis=0),
                rolling.mean(axis=0) + rolling.std(axis=0),
                color=colors.get(algo),
                alpha=0.15,
            )
    baseline_style = {
        "greedy": ("--", "greedy heuristic"),
        "reservation_greedy": ("-.", "reservation greedy"),
        "random": (":", "random policy"),
    }
    for key, (linestyle, label) in baseline_style.items():
        if key in results["baselines"]:
            ax.axhline(
                results["baselines"][key]["return_mean"],
                color=colors[key],
                linestyle=linestyle,
                linewidth=1,
                label=label,
            )
    ax.set_xlabel("training episode")
    ax.set_ylabel("team return (20-episode rolling mean)")
    ax.set_title("CoopCity Python twin: training curves")
    ax.legend(fontsize=7)

    # Deterministic evaluation history.
    ax = axes[1]
    for algo, data in results["algorithms"].items():
        runs = data["runs"]
        histories = [r["eval_history"] for r in runs if r["eval_history"]]
        if not histories:
            continue
        min_len = min(len(h) for h in histories)
        xs = [h["update"] for h in histories[0][:min_len]]
        y = np.array([[h["return_mean"] for h in hist[:min_len]] for hist in histories])
        delivered = np.array(
            [[h["delivered_fraction_mean"] for h in hist[:min_len]] for hist in histories]
        )
        ax.plot(
            xs,
            y.mean(axis=0),
            color=colors.get(algo),
            marker="o",
            markersize=3,
            label=f"{algo.upper()} eval return",
        )
        ax.fill_between(
            xs,
            y.mean(axis=0) - y.std(axis=0),
            y.mean(axis=0) + y.std(axis=0),
            color=colors.get(algo),
            alpha=0.12,
        )
        ax.plot(
            xs,
            delivered.mean(axis=0) * 10.0,
            color=colors.get(algo),
            linestyle="--",
            marker="s",
            markersize=2,
            label=f"{algo.upper()} delivered x10",
        )
    ax.set_xlabel("update")
    ax.set_title("Held-out deterministic evaluation")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "python_learning_curves.png")
    plt.close(fig)

    # Summary bar chart with 95% confidence interval error bars.
    labels = [k for k in ("random", "greedy", "reservation_greedy") if k in results["baselines"]]
    labels += list(results["algorithms"].keys())
    returns, returns_ci, delivered, delivered_ci = [], [], [], []
    for key in labels:
        if key in results["baselines"]:
            stats = results["baselines"][key]
            returns.append(stats["return_mean"])
            returns_ci.append(stats.get("return_ci95", 0.0))
            delivered.append(stats["delivered_fraction_mean"])
            delivered_ci.append(stats.get("delivered_fraction_ci95", 0.0))
        else:
            agg = results["algorithms"][key]["aggregate"]
            returns.append(agg["return_mean_mean"])
            returns_ci.append(agg.get("return_mean_ci95", 0.0))
            delivered.append(agg["delivered_fraction_mean_mean"])
            delivered_ci.append(agg.get("delivered_fraction_mean_ci95", 0.0))
    x = np.arange(len(labels))
    bar_colors = [colors.get(k, "tab:gray") for k in labels]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].bar(
        x, returns, yerr=returns_ci, capsize=4, color=bar_colors,
        error_kw={"elinewidth": 1.0, "ecolor": "#334155"},
    )
    axes[0].set_xticks(x, [short_names.get(k, k.upper()) for k in labels])
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].set_ylabel("deterministic evaluation return")
    axes[0].set_title("Team return (95% CI)")
    axes[1].bar(
        x, delivered, yerr=delivered_ci, capsize=4, color=bar_colors,
        error_kw={"elinewidth": 1.0, "ecolor": "#334155"},
    )
    axes[1].set_xticks(x, [short_names.get(k, k.upper()) for k in labels])
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("fraction of demand delivered")
    axes[1].set_title("Delivery completion (95% CI)")
    fig.tight_layout()
    fig.savefig(out_dir / "python_eval_summary.png")
    plt.close(fig)

    # Coordination costs bar chart with 95% confidence interval error bars.
    blocked, blocked_ci, redundant, redundant_ci, imbalance, imbalance_ci = (
        [], [], [], [], [], []
    )
    for key in labels:
        if key in results["baselines"]:
            stats = results["baselines"][key]
            blocked.append(stats["blocked_moves_mean"])
            blocked_ci.append(stats.get("blocked_moves_ci95", 0.0))
            redundant.append(stats["redundant_shop_visits_mean"])
            redundant_ci.append(stats.get("redundant_shop_visits_ci95", 0.0))
            imbalance.append(stats["delivery_imbalance_mean"])
            imbalance_ci.append(stats.get("delivery_imbalance_ci95", 0.0))
        else:
            agg = results["algorithms"][key]["aggregate"]
            blocked.append(agg["blocked_moves_mean_mean"])
            blocked_ci.append(agg.get("blocked_moves_mean_ci95", 0.0))
            redundant.append(agg["redundant_shop_visits_mean_mean"])
            redundant_ci.append(agg.get("redundant_shop_visits_mean_ci95", 0.0))
            imbalance.append(agg["delivery_imbalance_mean_mean"])
            imbalance_ci.append(agg.get("delivery_imbalance_mean_ci95", 0.0))
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2))
    panels = [
        (axes[0], blocked, blocked_ci, "blocked moves / episode", "Blocked moves (95% CI)"),
        (axes[1], redundant, redundant_ci, "redundant shop visits / episode", "Redundant visits (95% CI)"),
        (axes[2], imbalance, imbalance_ci, "delivered-crate range across trucks", "Delivery imbalance (95% CI)"),
    ]
    for ax, values, errors, ylabel, title in panels:
        ax.bar(
            x, values, yerr=errors, capsize=4, color=bar_colors,
            error_kw={"elinewidth": 1.0, "ecolor": "#334155"},
        )
        ax.set_xticks(x, [short_names.get(k, k.upper()) for k in labels])
        ax.tick_params(axis="x", rotation=25)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "python_coordination.png")
    plt.close(fig)

    # Reliability figure: per-seed distributions, performance profile,
    # mean/IQM with bootstrap intervals, and sample-efficiency curves.
    reliability = results.get("reliability", {})
    summaries = reliability.get("summaries", {})
    learned_keys = list(results["algorithms"].keys())
    baseline_keys = [
        k
        for k in ("random", "greedy", "reservation_greedy")
        if k in results["baselines"]
    ]
    policy_keys = baseline_keys + learned_keys
    seed_scores = {
        key: np.asarray(
            [run["eval"]["return_mean"] for run in results["algorithms"][key]["runs"]],
            dtype=np.float64,
        )
        for key in learned_keys
    }
    episode_scores = {
        key: np.asarray(
            results["baselines"][key].get("episode_returns", []),
            dtype=np.float64,
        )
        for key in baseline_keys
    }
    all_scores = {**episode_scores, **seed_scores}

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.4))

    # (a) Per-seed evaluation returns: boxplot plus individual seed points.
    ax = axes[0, 0]
    seed_lists = [seed_scores[key] for key in learned_keys]
    if seed_lists and all(vals.size for vals in seed_lists):
        bp = ax.boxplot(
            seed_lists,
            patch_artist=True,
            widths=0.45,
            showfliers=False,
            medianprops={"color": "#111827", "linewidth": 1.2},
        )
        for patch, key in zip(bp["boxes"], learned_keys):
            patch.set_facecolor(colors.get(key, "tab:gray"))
            patch.set_alpha(0.28)
        rng = np.random.default_rng(0)
        for i, key in enumerate(learned_keys, start=1):
            vals = seed_scores[key]
            jitter = rng.uniform(-0.11, 0.11, size=vals.size)
            ax.scatter(
                i + jitter,
                vals,
                s=24,
                color=colors.get(key, "tab:gray"),
                edgecolors="#111827",
                linewidths=0.4,
                zorder=3,
            )
        ax.set_xticks(
            range(1, len(learned_keys) + 1),
            [short_names.get(k, k.upper()) for k in learned_keys],
        )
    for key in ("greedy", "reservation_greedy"):
        if key in results["baselines"]:
            mean_return = results["baselines"][key]["return_mean"]
            ax.axhline(
                mean_return,
                color=colors[key],
                linestyle="--" if key == "greedy" else "-.",
                linewidth=1.1,
                label=f"{short_names[key]} mean ({mean_return:.2f})",
            )
    ax.set_ylabel("per-seed mean eval return (50 episodes)")
    ax.set_title("(a) Per-seed evaluation returns (10 seeds)")
    ax.legend(fontsize=7)

    # (b) Performance profile / empirical score tail probability.
    ax = axes[0, 1]
    finite_scores = [arr for arr in all_scores.values() if arr.size]
    if finite_scores:
        lo = min(float(arr.min()) for arr in finite_scores)
        hi = max(float(arr.max()) for arr in finite_scores)
        thresholds = np.linspace(lo, hi, 160)
        line_styles = {"random": ":", "greedy": "--", "reservation_greedy": "-."}
        for key in policy_keys:
            arr = all_scores[key]
            if not arr.size:
                continue
            ax.plot(
                thresholds,
                performance_profile(arr, thresholds),
                color=colors.get(key, "tab:gray"),
                linestyle=line_styles.get(key, "-"),
                linewidth=1.7 if key in learned_keys else 1.2,
                label=short_names.get(key, key.upper()),
            )
        ax.set_xlabel("deterministic evaluation return threshold")
        ax.set_ylabel("fraction of runs ≥ threshold")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title("(b) Performance profile (learned: seeds; baselines: episodes)")
        ax.legend(fontsize=7, ncol=2)

    # (c) Mean and IQM with 95% bootstrap confidence intervals.
    ax = axes[1, 0]
    y_positions = np.arange(len(policy_keys))
    for offset, stat_key, marker, label in (
        (0.17, "iqm", "o", "IQM (± 95% bootstrap CI)"),
        (-0.17, "mean", "^", "mean (± 95% bootstrap CI)"),
    ):
        valid: list[tuple[int, float, float, float, str]] = []
        for idx, key in enumerate(policy_keys):
            summary = summaries.get(key)
            if not summary:
                continue
            center = float(summary[stat_key])
            lo = max(0.0, center - float(summary[f"{stat_key}_ci95_lo"]))
            hi = max(0.0, float(summary[f"{stat_key}_ci95_hi"]) - center)
            valid.append((idx, center, lo, hi, key))
        for idx, center, lo, hi, key in valid:
            ax.errorbar(
                center,
                idx + offset,
                xerr=[[lo], [hi]],
                fmt=marker,
                color=colors.get(key, "tab:gray"),
                capsize=3,
                markersize=6,
                markeredgecolor="#111827",
                markeredgewidth=0.4,
            )
        ax.scatter([], [], marker=marker, color="#334155", label=label)
    ax.set_yticks(
        y_positions, [short_names.get(k, k.upper()) for k in policy_keys]
    )
    ax.invert_yaxis()
    ax.set_xlabel("deterministic evaluation return")
    ax.set_title("(c) Mean and IQM with 95% bootstrap CI")
    ax.legend(fontsize=7, loc="lower left")

    # (d) Sample efficiency: held-out eval return vs environment steps.
    ax = axes[1, 1]
    for key in learned_keys:
        runs = results["algorithms"][key]["runs"]
        histories = [run["eval_history"] for run in runs if run.get("eval_history")]
        if not histories:
            continue
        min_len = min(len(history) for history in histories)
        xs = np.array(
            [
                history["update"] * results["protocol"]["rollout_steps"] / 1000.0
                for history in histories[0][:min_len]
            ]
        )
        y = np.array(
            [
                [point["return_mean"] for point in history[:min_len]]
                for history in histories
            ]
        )
        mean_curve = y.mean(axis=0)
        bands = np.array(
            [
                bootstrap_ci(y[:, j], stat="mean", n_boot=1000, seed=0)
                for j in range(min_len)
            ]
        )
        ax.plot(
            xs,
            mean_curve,
            color=colors.get(key),
            marker="o",
            markersize=3,
            label=key.upper(),
        )
        ax.fill_between(
            xs, bands[:, 0], bands[:, 1], color=colors.get(key), alpha=0.14
        )
    for key in ("greedy", "reservation_greedy"):
        if key in results["baselines"]:
            ax.axhline(
                results["baselines"][key]["return_mean"],
                color=colors[key],
                linestyle="--" if key == "greedy" else "-.",
                linewidth=1.0,
                label=short_names[key],
            )
    ax.set_xlabel("environment steps per seed (thousands)")
    ax.set_ylabel("held-out eval return")
    ax.set_title("(d) Sample efficiency (mean with 95% bootstrap CI)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "python_reliability.png")
    plt.close(fig)


def _write_markdown(results: dict, path: Path) -> None:
    lines = [
        "# CoopCity Python benchmark results",
        "",
        "Generated by `scripts/run_benchmarks.py`.",
        "",
        f"- Training budget: {results['protocol']['updates']} outer updates × "
        f"{results['protocol']['rollout_steps']} environment steps = "
        f"**{results['protocol']['env_steps']:,} environment steps per seed**. "
        "PPO policies take one update per outer step; QMIX/VDN take off-policy "
        "gradient steps inside each rollout after warmup.",
        f"- Seeds: `{results['protocol']['seeds']}`",
        f"- Deterministic evaluation: {results['protocol']['eval_episodes']} held-out episodes "
        f"(reset seeds {results['protocol']['eval_seed_base']}.."
        f"{results['protocol']['eval_seed_base'] + results['protocol']['eval_episodes'] - 1})",
        f"- Training checkpoints: held-out evaluation every "
        f"{results['protocol'].get('train_eval_every', 100)} updates with "
        f"{results['protocol'].get('train_eval_episodes', 20)} episodes (used for learning curves and sample-efficiency thresholds).",
        f"- Hidden units: {results['protocol']['hidden']}, device: `{results['protocol']['device']}`",
        "",
        "## Baselines and learned policies",
        "",
        "Values are mean ± std. For learned policies, std is over training seeds; for the",
        "random, greedy and reservation-greedy baselines, std is over evaluation episodes.",
        "See the 95% confidence intervals below the table.",
        "",
        "| Policy | Eval return | Demand delivered | Success rate | Mean steps |",
        "|---|---:|---:|---:|---:|",
    ]

    def row(name: str, stats: dict) -> str:
        return (
            f"| {name} | {stats['return_mean']:.2f} ± {stats['return_std']:.2f} "
            f"| {stats['delivered_fraction_mean']:.1%} ± {stats['delivered_fraction_std']:.1%} "
            f"| {stats['success_mean']:.1%} ± {stats['success_std']:.1%} "
            f"| {stats['steps_mean']:.1f} ± {stats['steps_std']:.1f} |"
        )

    lines.append(row("Random policy", results["baselines"]["random"]))
    lines.append(row("Greedy heuristic (not learned)", results["baselines"]["greedy"]))
    if "reservation_greedy" in results["baselines"]:
        lines.append(
            row(
                "Reservation greedy (not learned, centralised)",
                results["baselines"]["reservation_greedy"],
            )
        )
    for algo, data in results["algorithms"].items():
        agg = data["aggregate"]
        stats = {
            "return_mean": agg["return_mean_mean"],
            "return_std": agg["return_mean_std"],
            "delivered_fraction_mean": agg["delivered_fraction_mean_mean"],
            "delivered_fraction_std": agg["delivered_fraction_mean_std"],
            "success_mean": agg["success_mean_mean"],
            "success_std": agg["success_mean_std"],
            "steps_mean": agg["steps_mean_mean"],
            "steps_std": agg["steps_mean_std"],
        }
        lines.append(row(f"{algo.upper()} (learned)", stats))

    # 95% confidence intervals table.
    n_seeds = len(results["protocol"]["seeds"])
    n_episodes = results["protocol"]["eval_episodes"]

    def ci_row(name: str, mean_ret, ci_ret, mean_del, ci_del, mean_suc, ci_suc) -> str:
        del_lo = max(0.0, mean_del - ci_del)
        del_hi = min(1.0, mean_del + ci_del)
        suc_lo = max(0.0, mean_suc - ci_suc)
        suc_hi = min(1.0, mean_suc + ci_suc)
        return (
            f"| {name} "
            f"| [{mean_ret - ci_ret:.2f}, {mean_ret + ci_ret:.2f}] "
            f"| [{del_lo:.1%}, {del_hi:.1%}] "
            f"| [{suc_lo:.1%}, {suc_hi:.1%}] |"
        )

    lines += [
        "",
        "## 95% confidence intervals",
        "",
        "Two-sided 95% Student-t intervals for the mean. Intervals are computed across the",
        f"{n_seeds} training seeds for learned policies and across the {n_episodes} held-out",
        "evaluation episodes for baselines (episode-level std is converted to the unbiased",
        "sample std for the interval). Percentage intervals are truncated to [0%, 100%];",
        "full untruncated half-widths are in `python_results.json`.",
        "",
        "| Policy | Eval return 95% CI | Demand delivered 95% CI | Success rate 95% CI |",
        "|---|---:|---:|---:|",
    ]
    for key in ("random", "greedy", "reservation_greedy"):
        if key not in results["baselines"]:
            continue
        stats = results["baselines"][key]
        name = {
            "random": "Random policy",
            "greedy": "Greedy heuristic",
            "reservation_greedy": "Reservation greedy",
        }[key]
        lines.append(
            ci_row(
                name,
                stats["return_mean"], stats.get("return_ci95", 0.0),
                stats["delivered_fraction_mean"], stats.get("delivered_fraction_ci95", 0.0),
                stats["success_mean"], stats.get("success_ci95", 0.0),
            )
        )
    for algo, data in results["algorithms"].items():
        agg = data["aggregate"]
        lines.append(
            ci_row(
                f"{algo.upper()} (learned)",
                agg["return_mean_mean"], agg.get("return_mean_ci95", 0.0),
                agg["delivered_fraction_mean_mean"], agg.get("delivered_fraction_mean_ci95", 0.0),
                agg["success_mean_mean"], agg.get("success_mean_ci95", 0.0),
            )
        )

    display_names = {
        "random": "Random policy",
        "greedy": "Greedy heuristic",
        "reservation_greedy": "Reservation greedy",
        "mappo": "MAPPO (learned)",
        "ippo": "IPPO (learned)",
        "qmix": "QMIX (learned)",
        "vdn": "VDN (learned)",
    }
    baselines_order = [
        k for k in ("random", "greedy", "reservation_greedy") if k in results["baselines"]
    ]
    learned_order = list(results["algorithms"].keys())
    policy_order = baselines_order + learned_order

    reliability = results.get("reliability", {})
    summaries = reliability.get("summaries", {})
    if summaries:
        lines += [
            "",
            "## Reliability and bootstrap statistics",
            "",
            "The t-intervals above are sensitive to a single unlucky seed. This table adds robust summaries used for small-sample RL evaluation (median/IQR, IQM, min–max) and percentile bootstrap 95% CIs. The resampling unit is the training seed for learned policies (per-seed mean over the held-out episodes) and the held-out episode for the training-free baselines. IQM is the mean of observations between the 25th and 75th percentiles (inclusive), matching rliable's definition; bootstrap CIs use 10,000 resamples with a fixed seed.",
            "",
            "| Policy | Unit (n) | Mean | Mean bootstrap 95% CI | Median [IQR] | IQM | IQM bootstrap 95% CI | Min–Max |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for key in policy_order:
            summary = summaries.get(key)
            if not summary:
                continue
            unit = "episodes" if key in baselines_order else "seeds"
            lines.append(
                f"| {display_names.get(key, key.upper())} | {unit} ({summary['n']}) "
                f"| {summary['mean']:.2f} | [{summary['mean_ci95_lo']:.2f}, {summary['mean_ci95_hi']:.2f}] "
                f"| {summary['median']:.2f} [{summary['q25']:.2f}, {summary['q75']:.2f}] "
                f"| {summary['iqm']:.2f} | [{summary['iqm_ci95_lo']:.2f}, {summary['iqm_ci95_hi']:.2f}] "
                f"| {summary['min']:.2f}–{summary['max']:.2f} |"
            )
        contrasts = reliability.get("pairwise_learned", {}).get("contrasts", [])
        if contrasts:
            lines += [
                "",
                "### Pairwise comparisons (learned policies, seed-level eval returns)",
                "",
                "`Δ mean` and `Δ IQM` are A − B, with independent percentile bootstrap 95% CIs over the training seeds. `P(A > B)` is the probability that a random seed from A scores above a random seed from B (ties count 0.5; Mann–Whitney probability of superiority).",
                "",
                "| Comparison (A − B) | Δ mean [95% CI] | Δ IQM [95% CI] | P(A > B) |",
                "|---|---:|---:|---:|",
            ]
            for contrast in contrasts:
                mean_lo, mean_hi = contrast["mean_diff_ci95"]
                iqm_lo, iqm_hi = contrast["iqm_diff_ci95"]
                lines.append(
                    f"| {contrast['a'].upper()} − {contrast['b'].upper()} "
                    f"| {contrast['mean_diff']:+.2f} [{mean_lo:+.2f}, {mean_hi:+.2f}] "
                    f"| {contrast['iqm_diff']:+.2f} [{iqm_lo:+.2f}, {iqm_hi:+.2f}] "
                    f"| {contrast['prob_a_gt_b']:.2f} |"
                )

    compute = results.get("compute", {})
    if compute.get("learned"):
        lines += [
            "",
            "## Compute-matched comparison",
            "",
            f"All learned policies use the same environment-step budget ({results['protocol']['env_steps']:,} per seed; "
            f"{results['protocol']['env_steps'] * n_seeds:,} across all seeds). Compute still differs because PPO takes several "
            "epochs and actor/critic passes per outer update, while QMIX/VDN take off-policy gradient steps inside each rollout. "
            "Wall-clock is recorded during training on a local CPU (single-threaded per job; runs shared the machine) and is indicative rather than a hardware benchmark.",
            "",
            "| Algorithm | Env steps / seed | Optimizer steps / seed | Wall-clock / seed (s) | Throughput (env steps/s) | Mean eval return over training |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for algo in learned_order:
            comp = compute["learned"][algo]
            optimizer = comp.get("optimizer_steps_per_seed")
            optimizer_text = f"{optimizer['value']:,}" if optimizer else "—"
            wall = comp.get("wall_time_sec") or {}
            throughput = comp.get("env_steps_per_sec") or {}
            curve = comp.get("mean_eval_return_over_training") or {}
            lines.append(
                f"| {algo.upper()} | {comp['env_steps_per_seed']:,} | {optimizer_text} "
                f"| {wall.get('mean', float('nan')):.1f} ± {wall.get('std', float('nan')):.1f} "
                f"(median {wall.get('median', float('nan')):.1f}) "
                f"| {throughput.get('mean', float('nan')):.0f} ± {throughput.get('std', float('nan')):.0f} "
                f"| {curve.get('mean', float('nan')):.2f} ± {curve.get('std', float('nan')):.2f} |"
            )
        lines += [
            "",
            "PPO optimizer-step counts are derived from `updates × epochs × minibatches × actor/critic passes`; QMIX/VDN counts are recorded gradient steps. The last column averages the held-out evaluation return across all training checkpoints, so it rewards fast learning as well as final performance.",
            "",
            "### Sample efficiency: steps to reach an eval return threshold",
            "",
            "Cells show how many seeds reached the threshold at any evaluation checkpoint, the median environment steps among those seeds (first checkpoint where the mean return over the training-eval episodes was ≥ threshold), and an estimated wall-clock obtained by scaling the full training wall time by `first_update / total_updates`. Training checkpoints are evaluated every "
            f"{results['protocol'].get('train_eval_every', 100)} updates, so step resolution is "
            f"{results['protocol']['rollout_steps'] * results['protocol'].get('train_eval_every', 100):,} environment steps. Baselines are training-free and omitted.",
            "",
            "| Eval return threshold | " + " | ".join(a.upper() for a in learned_order) + " |",
            "|---:|" + "---:|" * len(learned_order),
        ]
        for threshold in compute.get("thresholds", []):
            cells = []
            for algo in learned_order:
                row = next(
                    (
                        r
                        for r in compute["learned"][algo]["thresholds"]
                        if r["threshold"] == threshold
                    ),
                    None,
                )
                if not row or row["reached_seeds"] == 0:
                    cells.append(f"0/{compute['learned'][algo]['seeds']} seeds")
                else:
                    cells.append(
                        f"{row['reached_seeds']}/{row['total_seeds']} seeds · "
                        f"{row['median_env_steps'] / 1000.0:.1f}k steps · "
                        f"~{row['median_est_wall_sec']:.0f} s"
                    )
            lines.append(f"| ≥ {threshold:.1f} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Coordination metrics",
        "",
        "Additional episode-level coordination costs from the same held-out evaluation.",
        "`Blocked moves` counts rejected movement attempts, `invalid actions` counts invalid",
        "interactions, `redundant visits` counts entries onto a shop with zero remaining",
        "demand, and `delivery imbalance` is max − min crates delivered across trucks.",
        "",
        "| Policy | Blocked moves/ep | Invalid actions/ep | Redundant visits/ep | Delivery imbalance |",
        "|---|---:|---:|---:|---:|",
    ]

    def coord_row(name: str, stats: dict) -> str:
        return (
            f"| {name} "
            f"| {stats['blocked_moves_mean']:.2f} ± {stats['blocked_moves_std']:.2f} "
            f"| {stats['invalid_actions_mean']:.2f} ± {stats['invalid_actions_std']:.2f} "
            f"| {stats['redundant_shop_visits_mean']:.2f} ± {stats['redundant_shop_visits_std']:.2f} "
            f"| {stats['delivery_imbalance_mean']:.2f} ± {stats['delivery_imbalance_std']:.2f} |"
        )

    baseline_names = {
        "random": "Random policy",
        "greedy": "Greedy heuristic",
        "reservation_greedy": "Reservation greedy",
    }
    for key in ("random", "greedy", "reservation_greedy"):
        if key in results["baselines"]:
            lines.append(coord_row(baseline_names[key], results["baselines"][key]))
    coord_metrics = (
        "blocked_moves_mean",
        "invalid_actions_mean",
        "redundant_shop_visits_mean",
        "delivery_imbalance_mean",
    )
    for algo, data in results["algorithms"].items():
        agg = data["aggregate"]
        stats: dict[str, float] = {}
        for metric in coord_metrics:
            stats[metric] = agg[f"{metric}_mean"]
            stats[metric.replace("_mean", "_std")] = agg[f"{metric}_std"]
        lines.append(coord_row(f"{algo.upper()} (learned)", stats))

    lines += [
        "",
        "## Per-seed learned policy evaluation",
        "",
        "| Algorithm | Seed | Eval return | Demand delivered | Success rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for algo, data in results["algorithms"].items():
        for run in data["runs"]:
            ev = run["eval"]
            lines.append(
                f"| {algo.upper()} | {run['seed']} | {ev['return_mean']:.2f} "
                f"| {ev['delivered_fraction_mean']:.1%} | {ev['success_mean']:.0%} |"
            )

    lines += [
        "",
        "## Files",
        "",
        "- `benchmarks/python_results.json` — all protocol settings, per-seed metrics and learning curves.",
        "- `benchmarks/python_learning_curves.png` — training and evaluation curves.",
        "- `benchmarks/python_eval_summary.png` — final eval comparison.",
        "- `benchmarks/python_coordination.png` — blocked moves, redundant visits and delivery imbalance.",
        "- `benchmarks/python_reliability.png` — per-seed distributions, performance profile, bootstrap mean/IQM intervals and sample-efficiency curves.",
        "",
        "The Unity ML-Agents environment mirrors the same observation, action, reward",
        "and episode semantics. This benchmark runs the Python digital twin so it is fast and",
        "reproducible without a Unity installation. See `docs/design.md` for the parity notes.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--algos",
        nargs="+",
        default=["mappo", "ippo", "qmix", "vdn"],
        choices=["mappo", "ippo", "qmix", "vdn"],
    )
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--eval-episodes", type=int, default=50)
    p.add_argument("--eval-seed-base", type=int, default=1000)
    p.add_argument("--run-dir", default="runs")
    p.add_argument("--out-dir", default="benchmarks")
    p.add_argument("--updates", type=int, default=1500)
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--train-eval-every", type=int, default=100)
    p.add_argument("--train-eval-episodes", type=int, default=20)
    p.add_argument("--bootstrap-resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args(argv)

    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    baselines = evaluate_baselines(args.eval_episodes, args.eval_seed_base)
    algorithms = {
        algo: {
            "runs": runs,
            "aggregate": _aggregate_runs(runs),
        }
        for algo, runs in evaluate_runs(
            args.algos, args.seeds, args.eval_episodes, args.eval_seed_base, run_dir
        ).items()
    }

    protocol = {
        "updates": args.updates,
        "rollout_steps": args.rollout_steps,
        "env_steps": args.updates * args.rollout_steps,
        "seeds": args.seeds,
        "eval_episodes": args.eval_episodes,
        "eval_seed_base": args.eval_seed_base,
        "train_eval_every": args.train_eval_every,
        "train_eval_episodes": args.train_eval_episodes,
        "hidden": 128,
        "device": "cpu",
        "algorithms": args.algos,
        "confidence": 0.95,
        "ci_method": "two-sided Student-t",
        "bootstrap": {
            "n_boot": args.bootstrap_resamples,
            "confidence": 0.95,
            "rng_seed": BOOTSTRAP_SEED,
        },
    }
    results = {
        "protocol": protocol,
        "baselines": baselines,
        "algorithms": algorithms,
        "reliability": _build_reliability(
            baselines,
            algorithms,
            n_boot=args.bootstrap_resamples,
            seed=BOOTSTRAP_SEED,
        ),
        "compute": _build_compute(
            algorithms,
            protocol,
            n_boot=args.bootstrap_resamples,
            seed=BOOTSTRAP_SEED,
        ),
    }
    (out_dir / "python_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    _write_markdown(results, out_dir / "RESULTS.md")
    if not args.no_plots:
        _plot(results, out_dir)
    print(json.dumps({k: v["aggregate"] for k, v in algorithms.items()}, indent=2))
    print("Baselines:", json.dumps({k: {m: v[m] for m in ("return_mean", "delivered_fraction_mean", "success_mean") if m in v} for k, v in baselines.items()}, indent=2))
    print(f"Wrote results to {out_dir}")


if __name__ == "__main__":
    main()
