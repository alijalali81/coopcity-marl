#!/usr/bin/env python3
"""M5 HAPPO study: heterogeneous-agent PPO on homogeneous and heterogeneous tasks.

HAPPO (Heterogeneous-Agent PPO, Kuba et al., ICLR 2022) updates per-agent
actors sequentially along a random permutation, multiplying a multi-agent
factor by each earlier agent's new/old policy ratio. This study trains HAPPO on
the four M4-lite conditions and compares it against the committed MAPPO, IPPO
and QMIX checkpoints and the random/greedy/reservation-greedy baselines:

``default``
    Homogeneous capacity-2, speed-1 trucks with static demand.
``hetero``
    Per-agent capacities ``(1, 2, 3)`` and speeds ``(2, 1, 1)``.
``dynamic``
    Homogeneous fleet with two dynamic-demand waves at steps 30 and 60.
``hetero_dynamic``
    Both modifications together.

Protocol matches the main benchmark and M4-lite: 1,500 updates x 256 rollout
steps (384,000 environment steps per seed), seeds 0-2, deterministic evaluation
on 50 held-out episodes (reset seeds 1000..1049), bootstrap 95% CIs. All
non-HAPPO learned checkpoints are reused from the main and M4-lite runs; only
the 12 HAPPO runs (4 conditions x 3 seeds) are trained here.

Examples::

    python3 scripts/run_happo.py run --jobs 6
    python3 scripts/run_happo.py run --dry-run
    python3 scripts/run_happo.py report --eval-episodes 50
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coopcity.train import evaluate_agent  # noqa: E402
from scripts.run_m4_lite import (  # noqa: E402
    ALGOS as M4_ALGOS,
    EVAL_EPISODES,
    EVAL_SEED_BASE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    SEEDS,
    UPDATES,
    ROLLOUT_STEPS,
    Condition,
    _demand_label,
    _fleet_label,
    _thread_env,
    build_conditions,
    evaluate_baselines_for_condition,
)
from scripts.run_sweeps import (  # noqa: E402
    _display_path,
    _fmt_ci,
    _fmt_num,
    _json_safe,
    _load_checkpoint_agent,
    _summarize_runs,
)

STUDY_ALGOS = ("happo", "mappo", "ippo", "qmix")
BASELINES = ("random", "greedy", "reservation_greedy")


def happo_run_path(run_root: Path, condition: Condition, seed: int) -> Path:
    """Checkpoint directory for the HAPPO run of a study condition."""
    return run_root / "m5_happo" / condition.slug / f"happo_seed{seed}"


def algorithm_run_path(
    run_root: Path, condition: Condition, algo: str, seed: int
) -> Path:
    if algo == "happo":
        return happo_run_path(run_root, condition, seed)
    return condition.run_path(run_root, algo, seed)


def collect_missing_jobs(
    conditions: list[Condition], run_root: Path, log_dir: Path
) -> list[tuple[Condition, str, int, Path, Path]]:
    """HAPPO training jobs whose checkpoints do not exist yet."""
    jobs = []
    for condition in conditions:
        for seed in condition.seeds:
            run_dir = happo_run_path(run_root, condition, seed)
            if (run_dir / "checkpoint.pt").exists():
                continue
            log_path = log_dir / f"{condition.slug}_happo_seed{seed}.log"
            jobs.append((condition, "happo", seed, run_dir, log_path))
    return jobs


def run_happo(
    run_root: Path,
    jobs: int = 6,
    dry_run: bool = False,
) -> int:
    conditions = build_conditions()
    log_dir = run_root / "m5_happo" / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    missing = collect_missing_jobs(conditions, run_root, log_dir)
    total = sum(len(c.seeds) for c in conditions)
    if dry_run:
        for condition, algo, seed, run_dir, log_path in missing:
            print(
                " ".join(condition.train_args(algo, seed, run_dir))
                + f" > {log_path} 2>&1"
            )
        print(f"{len(missing)} missing / {total} total HAPPO jobs")
        return 0
    if not missing:
        print(f"All {total} HAPPO jobs already have checkpoints.")
        return 0

    print(
        f"Launching {len(missing)} HAPPO jobs (of {total}) with {jobs} workers",
        flush=True,
    )
    env = _thread_env()
    failures: list[tuple[str, int, int]] = []

    def execute(job):
        condition, algo, seed, run_dir, log_path = job
        run_dir.mkdir(parents=True, exist_ok=True)
        start = time.time()
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.run(
                condition.train_args(algo, seed, run_dir),
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=str(ROOT),
            )
        return (
            condition,
            algo,
            seed,
            proc.returncode,
            time.time() - start,
            log_path,
        )

    started = time.time()
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = {pool.submit(execute, job): job for job in missing}
        for future in as_completed(futures):
            condition, algo, seed, rc, elapsed, log_path = future.result()
            status = "ok" if rc == 0 else f"rc={rc}"
            print(
                f"[{time.strftime('%H:%M:%S')}] {condition.slug} "
                f"{algo} seed{seed} {status} in {elapsed:.0f}s ({log_path})",
                flush=True,
            )
            if rc != 0:
                failures.append((condition.slug, seed, rc))
    print(
        f"HAPPO finished in {time.time() - started:.0f}s; "
        f"{len(missing) - len(failures)} ok, {len(failures)} failed.",
        flush=True,
    )
    return 1 if failures else 0


def evaluate_happo_condition(
    condition: Condition,
    run_root: Path,
    algos: tuple[str, ...] = STUDY_ALGOS,
    seeds: tuple[int, ...] | None = None,
    eval_episodes: int = EVAL_EPISODES,
    eval_seed_base: int = EVAL_SEED_BASE,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Evaluate all requested learned policies and baselines for a condition."""
    seeds = tuple(condition.seeds if seeds is None else seeds)
    meta_env = condition.env(seed=eval_seed_base)
    entry: dict = {
        "slug": condition.slug,
        "label": condition.label,
        "params": {
            "capacity": int(condition.capacity),
            "shop_demand_min": int(condition.shop_demand_min),
            "shop_demand_max": int(condition.shop_demand_max),
            "agent_capacities": [int(v) for v in condition.agent_capacities],
            "agent_speeds": [int(v) for v in condition.agent_speeds],
            "demand_arrival_interval": int(condition.demand_arrival_interval),
            "demand_arrival_waves": int(condition.demand_arrival_waves),
            "demand_arrival_min": int(condition.demand_arrival_min),
            "demand_arrival_max": int(condition.demand_arrival_max),
            "reuse_main": bool(condition.reuse_main),
        },
        "env": {
            "rows": meta_env.rows,
            "cols": meta_env.cols,
            "num_agents": meta_env.num_agents,
            "obs_dim": meta_env.obs_dim,
            "state_dim": meta_env.state_dim,
            "max_steps": meta_env.cfg.max_steps,
            "max_demand": meta_env.max_demand,
            "capacities": [int(v) for v in meta_env.capacities],
            "speeds": [int(v) for v in meta_env.speeds],
            "fleet_features": bool(meta_env.fleet_features),
        },
        "algorithms": {},
        "baselines": {},
    }
    for algo in algos:
        runs = []
        for seed_value in seeds:
            run_path = algorithm_run_path(
                run_root, condition, algo, seed_value
            )
            checkpoint = run_path / "checkpoint.pt"
            if not checkpoint.exists():
                raise FileNotFoundError(
                    f"Missing {checkpoint}; run scripts/run_happo.py run first"
                )
            agent, payload = _load_checkpoint_agent(checkpoint)
            eval_env = condition.env(seed=eval_seed_base)
            agent_cfg = payload.get("config", {})
            if isinstance(agent_cfg, dict):
                for key in ("num_agents", "obs_dim", "state_dim"):
                    if key in agent_cfg and int(agent_cfg[key]) != int(
                        getattr(eval_env, key)
                    ):
                        raise ValueError(
                            f"{checkpoint}: checkpoint {key}={agent_cfg[key]} "
                            f"does not match condition env "
                            f"{getattr(eval_env, key)}"
                        )
            stats = evaluate_agent(
                agent, eval_env, eval_episodes, seed_base=eval_seed_base
            )
            metrics_path = run_path / "metrics.json"
            train_metrics = (
                json.loads(metrics_path.read_text(encoding="utf-8"))
                if metrics_path.exists()
                else {}
            )
            runs.append(
                {
                    "seed": seed_value,
                    "eval": stats,
                    "checkpoint": _display_path(checkpoint),
                    "wall_time_sec": train_metrics.get("wall_time_sec"),
                }
            )
        entry["algorithms"][algo] = {
            "summary": _summarize_runs(runs, n_boot=n_boot, seed=seed),
            "runs": runs,
        }
    entry["baselines"] = evaluate_baselines_for_condition(
        condition,
        eval_episodes=eval_episodes,
        eval_seed_base=eval_seed_base,
        n_boot=n_boot,
        seed=seed,
    )
    return entry


def _write_happo_markdown(results: dict, path: Path) -> None:
    protocol = results["protocol"]
    conditions = results["conditions"]
    lines: list[str] = [
        "# CoopCity M5: HAPPO on homogeneous and heterogeneous tasks",
        "",
        "Generated by `scripts/run_happo.py report`.",
        "",
        "## Protocol",
        "",
        f"- Training budget: {protocol['updates']} updates x "
        f"{protocol['rollout_steps']} rollout steps = "
        f"**{protocol['env_steps']:,} environment steps per seed**.",
        f"- Deterministic evaluation: {protocol['eval_episodes']} held-out "
        f"episodes (reset seeds {protocol['eval_seed_base']}.."
        f"{protocol['eval_seed_base'] + protocol['eval_episodes'] - 1}), "
        "final checkpoint, argmax actions.",
        f"- Seeds: {', '.join(str(s) for s in protocol['seeds'])} for "
        f"{', '.join(a.upper() for a in protocol['algos'])}; HAPPO is trained "
        "for this study, while MAPPO/IPPO/QMIX checkpoints are reused from the "
        "main benchmark (`default`) and M4-lite study.",
        f"- Statistics: mean ± std over seeds, percentile bootstrap 95% CIs "
        f"({protocol['bootstrap']['n_boot']:,} resamples); `n` is the number "
        "of training seeds. Baselines are evaluated on the same held-out "
        "episodes.",
        "",
        "## Conditions",
        "",
        "| Condition | Fleet | Demand | Agents | Obs dim |",
        "|---|---|---|---:|---:|",
    ]
    for entry in conditions:
        params = entry["params"]
        env = entry["env"]
        lines.append(
            f"| {entry['label']} | {_fleet_label(params)} | "
            f"{_demand_label(params)} | {env['num_agents']} | "
            f"{env['obs_dim']} |"
        )
    lines += [
        "",
        "## HAPPO method",
        "",
        "HAPPO keeps per-agent categorical actors and one global state-value "
        "critic. Each update draws a random permutation of agents, sets the "
        "multi-agent factor to the normalised shared GAE advantage, updates "
        "each actor in turn with the PPO-clip surrogate using that factor, "
        "and multiplies the factor by the just-updated agent's new/old policy "
        "ratio before moving to the next agent. Unlike MAPPO/IPPO, actors are "
        "never parameter-shared and the update order makes earlier policy "
        "changes visible to later agents, matching the multi-agent advantage "
        "decomposition. Masked training uses the same conservative legality "
        "mask as the other PPO-family methods.",
        "",
        "## Learned policies",
        "",
        "| Condition | Policy | n | Return mean ± std | Mean 95% CI | "
        "Success | Delivered | Steps |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for entry in conditions:
        for algo, payload in entry["algorithms"].items():
            summary = payload["summary"]
            lines.append(
                f"| {entry['label']} | {algo.upper()} | {summary['n']} | "
                f"{_fmt_num(summary['mean'])} ± {_fmt_num(summary['std'])} | "
                f"{_fmt_ci(summary['mean_ci95_lo'], summary['mean_ci95_hi'])} | "
                f"{_fmt_num(float(summary['success_mean']) * 100.0, 1)}% | "
                f"{_fmt_num(float(summary['delivered_fraction_mean']) * 100.0, 1)}% | "
                f"{_fmt_num(summary['steps_mean'], 1)} |"
            )
    lines += [
        "",
        "## Baselines",
        "",
        "| Condition | Policy | Return mean ± std | Mean 95% CI | "
        "Success | Delivered | Steps |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    baseline_names = {
        "random": "Random",
        "greedy": "Greedy",
        "reservation_greedy": "Reservation greedy",
    }
    for entry in conditions:
        for name in BASELINES:
            summary = entry["baselines"][name]
            lines.append(
                f"| {entry['label']} | {baseline_names[name]} | "
                f"{_fmt_num(summary['mean'])} ± {_fmt_num(summary['std'])} | "
                f"{_fmt_ci(summary['mean_ci95_lo'], summary['mean_ci95_hi'])} | "
                f"{_fmt_num(float(summary['success_mean']) * 100.0, 1)}% | "
                f"{_fmt_num(float(summary['delivered_fraction_mean']) * 100.0, 1)}% | "
                f"{_fmt_num(summary['steps_mean'], 1)} |"
            )
    lines += [
        "",
        "## Files",
        "",
        "- `benchmarks/happo_results.json` - protocol, per-condition environment "
        "metadata, per-seed evaluations and bootstrap summaries.",
        "- `benchmarks/HAPPO.md` - this report.",
        "- `benchmarks/python_happo.png` - success-rate and return comparisons "
        "across conditions and policies.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _plot_happo(results: dict, path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - plotting is optional
        return

    conditions = results["conditions"]
    labels = [entry["slug"].replace("_", "\n+ ") for entry in conditions]
    policy_specs = [
        ("happo", "HAPPO", "#9467bd"),
        ("mappo", "MAPPO", "#1f77b4"),
        ("ippo", "IPPO", "#ff7f0e"),
        ("qmix", "QMIX", "#2ca02c"),
        ("reservation_greedy", "Reservation greedy", "#555555"),
        ("greedy", "Greedy", "#999999"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(conditions))
    width = 0.13
    for ax, panel, field, scale, ylabel in (
        (axes[0], "(a)", "success_mean", 100.0, "held-out success rate (%)"),
        (axes[1], "(b)", "mean", 1.0, "held-out team return"),
    ):
        for k, (name, pretty, color) in enumerate(policy_specs):
            xs, vals, errs = [], [], []
            for i, entry in enumerate(conditions):
                if name in entry["algorithms"]:
                    summary = entry["algorithms"][name]["summary"]
                elif name in entry["baselines"]:
                    summary = entry["baselines"][name]
                else:
                    continue
                xs.append(i + (k - (len(policy_specs) - 1) / 2.0) * width)
                vals.append(float(summary[field]) * scale)
                errs.append(float(summary["std"]) * scale)
            if not xs:
                continue
            ax.bar(
                xs,
                vals,
                width=width,
                yerr=errs,
                capsize=2,
                color=color,
                label=pretty,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{panel} {ylabel}")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(
        "CoopCity M5: HAPPO vs MAPPO/IPPO/QMIX on homogeneous and "
        f"heterogeneous tasks ({results['protocol']['eval_episodes']} "
        "held-out episodes)"
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report_happo(
    run_root: Path,
    out_dir: Path,
    eval_episodes: int = EVAL_EPISODES,
    eval_seed_base: int = EVAL_SEED_BASE,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    make_plots: bool = True,
    algos: tuple[str, ...] | None = None,
    seeds: tuple[int, ...] | None = None,
) -> int:
    """Evaluate HAPPO and baseline checkpoints, write JSON/markdown/plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    study_algos = tuple(STUDY_ALGOS if algos is None else algos)
    conditions = build_conditions()
    if seeds is None:
        study_seeds = tuple(SEEDS)
    else:
        study_seeds = tuple(int(s) for s in seeds)
    entries = []
    for condition in conditions:
        print(f"Evaluating HAPPO condition {condition.slug}", flush=True)
        entries.append(
            evaluate_happo_condition(
                condition,
                run_root,
                algos=study_algos,
                seeds=study_seeds,
                eval_episodes=eval_episodes,
                eval_seed_base=eval_seed_base,
                n_boot=bootstrap_resamples,
                seed=BOOTSTRAP_SEED,
            )
        )
    protocol = {
        "updates": UPDATES,
        "rollout_steps": ROLLOUT_STEPS,
        "env_steps": UPDATES * ROLLOUT_STEPS,
        "eval_episodes": eval_episodes,
        "eval_seed_base": eval_seed_base,
        "confidence": 0.95,
        "bootstrap": {
            "n_boot": bootstrap_resamples,
            "rng_seed": BOOTSTRAP_SEED,
        },
        "seeds": list(study_seeds),
        "algos": list(study_algos),
        "trained_algos": ["happo"],
        "reused_algos": [a for a in study_algos if a != "happo"],
        "m4_lite_algos": list(M4_ALGOS),
    }
    results = {"protocol": protocol, "conditions": entries}
    (out_dir / "happo_results.json").write_text(
        json.dumps(_json_safe(results), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _write_happo_markdown(results, out_dir / "HAPPO.md")
    if make_plots:
        _plot_happo(results, out_dir / "python_happo.png")
    print(f"Wrote HAPPO results to {out_dir}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="train missing HAPPO checkpoints")
    run_p.add_argument("--run-dir", default=str(ROOT / "runs"))
    run_p.add_argument("--jobs", type=int, default=6)
    run_p.add_argument("--dry-run", action="store_true")

    report_p = sub.add_parser("report", help="evaluate and write HAPPO report")
    report_p.add_argument("--run-dir", default=str(ROOT / "runs"))
    report_p.add_argument("--out-dir", default=str(ROOT / "benchmarks"))
    report_p.add_argument("--eval-episodes", type=int, default=EVAL_EPISODES)
    report_p.add_argument(
        "--eval-seed-base", type=int, default=EVAL_SEED_BASE
    )
    report_p.add_argument(
        "--bootstrap-resamples", type=int, default=BOOTSTRAP_RESAMPLES
    )
    report_p.add_argument("--no-plots", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "run":
        return run_happo(
            Path(args.run_dir),
            jobs=args.jobs,
            dry_run=args.dry_run,
        )
    return report_happo(
        Path(args.run_dir),
        Path(args.out_dir),
        eval_episodes=args.eval_episodes,
        eval_seed_base=args.eval_seed_base,
        bootstrap_resamples=args.bootstrap_resamples,
        make_plots=not args.no_plots,
    )


if __name__ == "__main__":
    raise SystemExit(main())
