#!/usr/bin/env python3
"""Evaluate baselines and trained checkpoints, then write results and plots.

Example (from the repository root)::

    python3 scripts/run_benchmarks.py --seeds 0 1 2 --eval-episodes 50

Expects checkpoints at ``runs/<algo>_seed<seed>/checkpoint.pt`` as written by
``python3 -m coopcity.train ... --save-dir runs/<algo>_seed<seed>``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coopcity import CityConfig, CoopCityEnv, greedy_action, random_action  # noqa: E402
from coopcity.mappo import MAPPO  # noqa: E402
from coopcity.train import evaluate_agent, evaluate_policy  # noqa: E402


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
    return {"random": random_stats, "greedy": greedy_stats}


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
            agent = MAPPO.from_checkpoint(checkpoint, device="cpu")
            stats = evaluate_agent(agent, env, eval_episodes, seed_base)
            metrics_path = run_path / "metrics.json"
            train_metrics = (
                json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
            )
            out[algo].append(
                {
                    "seed": seed,
                    "eval": stats,
                    "checkpoint": str(checkpoint),
                    "episode_returns": train_metrics.get("episode_returns", []),
                    "eval_history": train_metrics.get("eval_history", []),
                }
            )
    return out


def _aggregate_runs(runs: list[dict]) -> dict[str, float]:
    agg: dict[str, float] = {}
    for key in (
        "return_mean",
        "delivered_fraction_mean",
        "success_mean",
        "steps_mean",
    ):
        mean, std = _stats_over_seeds([r["eval"][key] for r in runs])
        agg[f"{key}_mean"] = mean
        agg[f"{key}_std"] = std
    return agg


def _plot(results: dict, out_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover
        return

    plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3})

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
        ax.plot(x, rolling.mean(axis=0), label=f"{algo.upper()} (mean over seeds)")
        if len(curves) > 1:
            ax.fill_between(
                x,
                rolling.mean(axis=0) - rolling.std(axis=0),
                rolling.mean(axis=0) + rolling.std(axis=0),
                alpha=0.15,
            )
    greedy = results["baselines"]["greedy"]["return_mean"]
    random = results["baselines"]["random"]["return_mean"]
    ax.axhline(greedy, color="tab:green", linestyle="--", linewidth=1, label="greedy heuristic")
    ax.axhline(random, color="tab:red", linestyle=":", linewidth=1, label="random policy")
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
        ax.plot(xs, y.mean(axis=0), marker="o", markersize=3, label=f"{algo.upper()} eval return")
        ax.fill_between(xs, y.mean(axis=0) - y.std(axis=0), y.mean(axis=0) + y.std(axis=0), alpha=0.12)
        ax.plot(
            xs,
            delivered.mean(axis=0) * 10.0,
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

    # Summary bar chart.
    labels = ["random", "greedy"] + list(results["algorithms"].keys())
    returns = [
        results["baselines"]["random"]["return_mean"],
        results["baselines"]["greedy"]["return_mean"],
    ] + [
        results["algorithms"][a]["aggregate"]["return_mean_mean"]
        for a in results["algorithms"]
    ]
    delivered = [
        results["baselines"]["random"]["delivered_fraction_mean"],
        results["baselines"]["greedy"]["delivered_fraction_mean"],
    ] + [
        results["algorithms"][a]["aggregate"]["delivered_fraction_mean_mean"]
        for a in results["algorithms"]
    ]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(x, returns, color=["tab:red", "tab:green", "tab:blue", "tab:purple"][: len(labels)])
    axes[0].set_xticks(x, [l.upper() for l in labels])
    axes[0].set_ylabel("deterministic evaluation return")
    axes[0].set_title("Team return")
    axes[1].bar(x, delivered, color=["tab:red", "tab:green", "tab:blue", "tab:purple"][: len(labels)])
    axes[1].set_xticks(x, [l.upper() for l in labels])
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("fraction of demand delivered")
    axes[1].set_title("Delivery completion")
    fig.tight_layout()
    fig.savefig(out_dir / "python_eval_summary.png")
    plt.close(fig)


def _write_markdown(results: dict, path: Path) -> None:
    lines = [
        "# CoopCity Python benchmark results",
        "",
        "Generated by `scripts/run_benchmarks.py`.",
        "",
        f"- Training budget: {results['protocol']['updates']} PPO updates × "
        f"{results['protocol']['rollout_steps']} rollout steps "
        f"({results['protocol']['env_steps']:,} environment steps per seed)",
        f"- Seeds: `{results['protocol']['seeds']}`",
        f"- Deterministic evaluation: {results['protocol']['eval_episodes']} held-out episodes "
        f"(reset seeds {results['protocol']['eval_seed_base']}.."
        f"{results['protocol']['eval_seed_base'] + results['protocol']['eval_episodes'] - 1})",
        f"- Hidden units: {results['protocol']['hidden']}, device: `{results['protocol']['device']}`",
        "",
        "## Baselines and learned policies",
        "",
        "Values are mean ± std. For learned policies, std is over training seeds; for the",
        "random and greedy baselines, std is over evaluation episodes.",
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
        "",
        "The Unity ML-Agents environment mirrors the same observation, action, reward",
        "and episode semantics. This benchmark runs the Python digital twin so it is fast and",
        "reproducible without a Unity installation. See `docs/design.md` for the parity notes.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algos", nargs="+", default=["mappo", "ippo"], choices=["mappo", "ippo"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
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
    print("Baselines:", json.dumps({k: {m: v[m] for m in ("return_mean", "delivered_fraction_mean", "success_mean")} for k, v in baselines.items()}, indent=2))
    print(f"Wrote results to {out_dir}")


if __name__ == "__main__":
    main()
