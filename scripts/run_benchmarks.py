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
from coopcity.train import evaluate_agent, evaluate_policy  # noqa: E402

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
    random_stats = evaluate_policy(
        lambda e: random_action(e, rng), env, eval_episodes, seed_base
    )
    greedy_stats = evaluate_policy(greedy_action, env, eval_episodes, seed_base)
    reservation_stats = evaluate_policy(
        reservation_greedy_action, env, eval_episodes, seed_base
    )
    return {
        "random": _add_episode_ci(random_stats, eval_episodes),
        "greedy": _add_episode_ci(greedy_stats, eval_episodes),
        "reservation_greedy": _add_episode_ci(reservation_stats, eval_episodes),
    }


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
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--eval-episodes", type=int, default=50)
    p.add_argument("--eval-seed-base", type=int, default=1000)
    p.add_argument("--run-dir", default="runs")
    p.add_argument("--out-dir", default="benchmarks")
    p.add_argument("--updates", type=int, default=1500)
    p.add_argument("--rollout-steps", type=int, default=256)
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
        "hidden": 128,
        "device": "cpu",
        "algorithms": args.algos,
        "confidence": 0.95,
        "ci_method": "two-sided Student-t",
    }
    results = {
        "protocol": protocol,
        "baselines": baselines,
        "algorithms": algorithms,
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
