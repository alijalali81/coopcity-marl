#!/usr/bin/env python3
"""M6 study: hierarchical dispatching and navigating workers in the Python twin.

The dispatcher assigns every truck a target shop at each environment step; a
target-conditioned MAPPO worker chooses the low-level CoopCity action, with
unloading restricted to the assigned shop by a legality mask.  Training is
two-stage and budget-matched with the flat benchmarks:

1. 750 worker updates x 256 steps with a sticky reservation greedy dispatcher;
2. 750 dispatcher updates x 256 steps with the deterministic workers frozen,
   after a behaviour-cloning warm start on greedy-labelled states collected
   during the worker rollouts.

That is 384,000 environment steps per seed, matching the flat 1,500-update
protocol.  The study evaluates:

* ``hierarchy_learned`` - learned dispatcher + learned workers;
* ``hierarchy_greedy`` - greedy reservation dispatcher + the same workers;
* flat MAPPO/IPPO/QMIX/HAPPO checkpoints reused from the main, M4-lite and M5
  studies (plus masked MAPPO on the default condition);
* random, greedy and reservation-greedy baselines.

Conditions are the homogeneous `default` task and the combined
`hetero_dynamic` stress task from M4-lite.

Examples::

    python3 scripts/run_hierarchy.py run --jobs 6
    python3 scripts/run_hierarchy.py run --dry-run
    python3 scripts/run_hierarchy.py report --eval-episodes 50
"""

from __future__ import annotations

import argparse
import json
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

from coopcity.env import CityConfig  # noqa: E402
from coopcity.hierarchy import (  # noqa: E402
    HierarchicalAgent,
    evaluate_hierarchical,
)
from coopcity.train import evaluate_agent  # noqa: E402
from scripts.run_happo import happo_run_path  # noqa: E402
from scripts.run_m4_lite import (  # noqa: E402
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    EVAL_EPISODES,
    EVAL_SEED_BASE,
    SEEDS,
    UPDATES as FLAT_UPDATES,
    ROLLOUT_STEPS,
    Condition,
    _demand_label,
    _fleet_label,
    _thread_env,
    build_conditions as build_m4_conditions,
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

WORKER_UPDATES = 750
DISPATCHER_UPDATES = 750
STUDY_SLUGS = ("default", "hetero_dynamic")
HIERARCHY_ALGOS = ("hierarchy_learned", "hierarchy_greedy")
FLAT_ALGOS = ("mappo", "mappo_masked", "ippo", "qmix", "happo")
ALL_ALGOS = HIERARCHY_ALGOS + FLAT_ALGOS
BASELINES = ("random", "greedy", "reservation_greedy")
POLICY_NAMES = {
    "hierarchy_learned": "Hierarchy (learned dispatcher)",
    "hierarchy_greedy": "Hierarchy (greedy dispatch)",
    "mappo": "MAPPO",
    "mappo_masked": "MAPPO (masked)",
    "ippo": "IPPO",
    "qmix": "QMIX",
    "happo": "HAPPO",
    "random": "Random",
    "greedy": "Greedy",
    "reservation_greedy": "Reservation greedy",
}


def build_conditions() -> list[Condition]:
    """M6 conditions: homogeneous default and combined heterogeneous+dynamic."""
    by_slug = {c.slug: c for c in build_m4_conditions()}
    return [by_slug[slug] for slug in STUDY_SLUGS]


def hierarchy_run_path(
    run_root: Path, condition: Condition, seed: int
) -> Path:
    return run_root / "m6_hierarchy" / condition.slug / f"seed{seed}"


def flat_run_path(
    run_root: Path, condition: Condition, algo: str, seed: int
) -> Path | None:
    if algo == "happo":
        return happo_run_path(run_root, condition, seed)
    if algo == "mappo_masked":
        if condition.slug != "default":
            return None
        return run_root / "masking" / f"mappo_seed{seed}"
    return condition.run_path(run_root, algo, seed)


def hierarchy_train_args(
    condition: Condition, seed: int, save_dir: Path
) -> list[str]:
    args = [
        sys.executable,
        "-m",
        "coopcity.hierarchy",
        "--seed",
        str(seed),
        "--save-dir",
        str(save_dir),
        "--worker-updates",
        str(WORKER_UPDATES),
        "--dispatcher-updates",
        str(DISPATCHER_UPDATES),
        "--rollout-steps",
        str(ROLLOUT_STEPS),
        "--eval-every",
        "100",
        "--eval-episodes",
        "20",
    ]
    if condition.capacity != CityConfig.capacity:
        args += ["--capacity", str(condition.capacity)]
    if condition.shop_demand_min != CityConfig.shop_demand_min:
        args += ["--shop-demand-min", str(condition.shop_demand_min)]
    if condition.shop_demand_max != CityConfig.shop_demand_max:
        args += ["--shop-demand-max", str(condition.shop_demand_max)]
    if condition.agent_capacities:
        args += [
            "--agent-capacities",
            ",".join(str(int(v)) for v in condition.agent_capacities),
        ]
    if condition.agent_speeds:
        args += [
            "--agent-speeds",
            ",".join(str(int(v)) for v in condition.agent_speeds),
        ]
    if condition.demand_arrival_waves > 0:
        args += [
            "--demand-arrival-interval",
            str(condition.demand_arrival_interval),
            "--demand-arrival-waves",
            str(condition.demand_arrival_waves),
            "--demand-arrival-min",
            str(condition.demand_arrival_min),
            "--demand-arrival-max",
            str(condition.demand_arrival_max),
        ]
    return args


def collect_missing_jobs(
    conditions: list[Condition], run_root: Path, log_dir: Path
) -> list[tuple[Condition, int, Path, Path]]:
    """Hierarchy training jobs whose final checkpoint does not exist yet."""
    jobs = []
    for condition in conditions:
        for seed in condition.seeds:
            run_dir = hierarchy_run_path(run_root, condition, seed)
            if (run_dir / "checkpoint.pt").exists():
                continue
            log_path = log_dir / f"{condition.slug}_hier_seed{seed}.log"
            jobs.append((condition, seed, run_dir, log_path))
    return jobs


def run_hierarchy(
    run_root: Path,
    jobs: int = 6,
    dry_run: bool = False,
) -> int:
    conditions = build_conditions()
    log_dir = run_root / "m6_hierarchy" / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    missing = collect_missing_jobs(conditions, run_root, log_dir)
    total = sum(len(c.seeds) for c in conditions)
    if dry_run:
        for condition, seed, run_dir, log_path in missing:
            print(
                " ".join(hierarchy_train_args(condition, seed, run_dir))
                + f" > {log_path} 2>&1"
            )
        print(f"{len(missing)} missing / {total} total hierarchy jobs")
        return 0
    if not missing:
        print(f"All {total} hierarchy jobs already have checkpoints.")
        return 0

    print(
        f"Launching {len(missing)} hierarchy jobs (of {total}) with "
        f"{jobs} workers",
        flush=True,
    )
    env = _thread_env()
    failures: list[tuple[str, int, int]] = []

    def execute(job):
        condition, seed, run_dir, log_path = job
        run_dir.mkdir(parents=True, exist_ok=True)
        start = time.time()
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.run(
                hierarchy_train_args(condition, seed, run_dir),
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=str(ROOT),
            )
        return (
            condition,
            seed,
            proc.returncode,
            time.time() - start,
            log_path,
        )

    started = time.time()
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = {pool.submit(execute, job): job for job in missing}
        for future in as_completed(futures):
            condition, seed, rc, elapsed, log_path = future.result()
            status = "ok" if rc == 0 else f"rc={rc}"
            print(
                f"[{time.strftime('%H:%M:%S')}] {condition.slug} "
                f"hierarchy seed{seed} {status} in {elapsed:.0f}s "
                f"({log_path})",
                flush=True,
            )
            if rc != 0:
                failures.append((condition.slug, seed, rc))
    print(
        f"Hierarchy finished in {time.time() - started:.0f}s; "
        f"{len(missing) - len(failures)} ok, {len(failures)} failed.",
        flush=True,
    )
    return 1 if failures else 0


def _load_flat_agent(
    condition: Condition, algo: str, seed: int, run_root: Path
):
    path = flat_run_path(run_root, condition, algo, seed)
    if path is None:
        return None
    checkpoint = path / "checkpoint.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Missing {checkpoint}; train/reuse flat baselines first"
        )
    agent, payload = _load_checkpoint_agent(checkpoint)
    eval_env = condition.env(seed=EVAL_SEED_BASE)
    agent_cfg = payload.get("config", {})
    if isinstance(agent_cfg, dict):
        for key in ("num_agents", "obs_dim", "state_dim"):
            if key in agent_cfg and int(agent_cfg[key]) != int(
                getattr(eval_env, key)
            ):
                raise ValueError(
                    f"{checkpoint}: checkpoint {key}={agent_cfg[key]} "
                    f"does not match condition env {getattr(eval_env, key)}"
                )
    return agent, checkpoint


def evaluate_hierarchy_condition(
    condition: Condition,
    run_root: Path,
    flat_algos: tuple[str, ...] = FLAT_ALGOS,
    seeds: tuple[int, ...] | None = None,
    eval_episodes: int = EVAL_EPISODES,
    eval_seed_base: int = EVAL_SEED_BASE,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Evaluate hierarchy checkpoints, flat policies and baselines."""
    study_seeds = tuple(condition.seeds if seeds is None else seeds)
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
            "num_factories": len(meta_env.factories),
            "num_shops": len(meta_env.shops),
            "worker_obs_dim": meta_env.obs_dim + 4,
            "dispatcher_obs_dim": meta_env.state_dim
            + meta_env.num_agents * len(meta_env.shops),
            "max_steps": meta_env.cfg.max_steps,
            "max_demand": meta_env.max_demand,
            "capacities": [int(v) for v in meta_env.capacities],
            "speeds": [int(v) for v in meta_env.speeds],
            "fleet_features": bool(meta_env.fleet_features),
        },
        "algorithms": {},
        "baselines": {},
    }
    for algo in HIERARCHY_ALGOS:
        runs = []
        for seed_value in study_seeds:
            run_path = hierarchy_run_path(run_root, condition, seed_value)
            checkpoint = run_path / "checkpoint.pt"
            if not checkpoint.exists():
                raise FileNotFoundError(
                    f"Missing {checkpoint}; run scripts/run_hierarchy.py run first"
                )
            agent = HierarchicalAgent.from_checkpoint(
                checkpoint,
                device="cpu",
                require_dispatcher=(algo == "hierarchy_learned"),
            )
            cfg = agent.cfg
            for key, expected in (
                ("num_agents", meta_env.num_agents),
                ("obs_dim", meta_env.obs_dim),
                ("state_dim", meta_env.state_dim),
                ("num_shops", len(meta_env.shops)),
            ):
                if int(getattr(cfg, key)) != int(expected):
                    raise ValueError(
                        f"{checkpoint}: hierarchy {key}="
                        f"{getattr(cfg, key)} does not match condition env "
                        f"{expected}"
                    )
            eval_env = condition.env(seed=eval_seed_base)
            stats = evaluate_hierarchical(
                agent,
                eval_env,
                eval_episodes,
                seed_base=eval_seed_base,
                dispatch=(
                    "learned"
                    if algo == "hierarchy_learned"
                    else "greedy"
                ),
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

    for algo in flat_algos:
        if algo == "mappo_masked" and condition.slug != "default":
            continue
        runs = []
        for seed_value in study_seeds:
            loaded = _load_flat_agent(condition, algo, seed_value, run_root)
            if loaded is None:
                continue
            agent, checkpoint = loaded
            eval_env = condition.env(seed=eval_seed_base)
            stats = evaluate_agent(
                agent, eval_env, eval_episodes, seed_base=eval_seed_base
            )
            metrics_path = checkpoint.parent / "metrics.json"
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
        if runs:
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


def _write_hierarchy_markdown(results: dict, path: Path) -> None:
    protocol = results["protocol"]
    conditions = results["conditions"]
    lines: list[str] = [
        "# CoopCity M6: hierarchical dispatching and navigation",
        "",
        "Generated by `scripts/run_hierarchy.py report`.",
        "",
        "## Protocol",
        "",
        f"- Hierarchy budget: {protocol['worker_updates']} worker updates + "
        f"{protocol['dispatcher_updates']} dispatcher updates, each x "
        f"{protocol['rollout_steps']} steps = "
        f"**{protocol['env_steps']:,} environment steps per seed** "
        f"(same as {protocol['flat_updates']} flat updates).",
        f"- Deterministic evaluation: {protocol['eval_episodes']} held-out "
        f"episodes (reset seeds {protocol['eval_seed_base']}.."
        f"{protocol['eval_seed_base'] + protocol['eval_episodes'] - 1}), "
        "final checkpoint, argmax actions.",
        f"- Seeds: {', '.join(str(s) for s in protocol['seeds'])}. Hierarchy "
        "checkpoints are trained for this study; flat MAPPO/IPPO/QMIX/HAPPO "
        "checkpoints are reused from the main, M4-lite and M5 studies, plus "
        "masked MAPPO on `default` from the masking study.",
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
        "## Hierarchy method",
        "",
        "**Dispatcher.** At every environment step the dispatcher observes "
        "the global state concatenated with a one-hot vector of the current "
        "shop assignment and outputs one categorical shop choice per truck "
        "(`num_shops` actions per truck). The resulting assignment is held "
        "until the next step.",
        "",
        "**Workers.** Each truck has a target-conditioned MAPPO actor and a "
        "shared central critic, conditioned on the 35/37-float environment "
        "observation plus four assignment features: normalised offset to the "
        "assigned shop, assigned shop demand fraction, and an at-assigned-shop "
        "flag. Workers use the conservative legality mask from the masking "
        "study with unloading allowed only at the assigned shop. When empty "
        "they pick up at a factory; once loaded they deliver to the assigned "
        "shop.",
        "",
        "**Two-stage training.** Stage 1 trains the workers with MAPPO against "
        "a sticky reservation greedy dispatcher (the `hierarchy_greedy` "
        "controller). Stage 2 freezes the deterministic workers, warm-starts "
        "the dispatcher actor by behaviour cloning on 2,048 greedy-labelled "
        "states collected during the worker rollouts (30 epochs), and then "
        "trains the dispatcher with PPO on team rewards; the final checkpoint "
        "holds both components. Thus `hierarchy_learned` vs "
        "`hierarchy_greedy` is a controlled dispatch ablation with identical "
        "workers, and both are budget-matched to the flat 384k-step protocol "
        "(the behaviour-cloning labels come from the stage-1 rollouts rather "
        "than extra environment steps).",
        "",
        "## Hierarchical and flat learned policies",
        "",
        "| Condition | Policy | n | Return mean ± std | Mean 95% CI | "
        "Success | Delivered | Steps |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for entry in conditions:
        for algo, payload in entry["algorithms"].items():
            summary = payload["summary"]
            lines.append(
                f"| {entry['label']} | {POLICY_NAMES.get(algo, algo)} | "
                f"{summary['n']} | "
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
    for entry in conditions:
        for name in BASELINES:
            summary = entry["baselines"][name]
            lines.append(
                f"| {entry['label']} | {POLICY_NAMES[name]} | "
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
        "- `benchmarks/hierarchy_results.json` - protocol, per-condition "
        "environment metadata, per-seed evaluations and bootstrap summaries.",
        "- `benchmarks/HIERARCHY.md` - this report.",
        "- `benchmarks/python_hierarchy.png` - success-rate and return "
        "comparisons across conditions and policies.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _plot_hierarchy(results: dict, path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - plotting is optional
        return

    conditions = results["conditions"]
    labels = [entry["slug"].replace("_", "\n+ ") for entry in conditions]
    policy_specs = [
        ("hierarchy_learned", "Hierarchy (learned dispatch)", "#1b9e77"),
        ("hierarchy_greedy", "Hierarchy (greedy dispatch)", "#66a61e"),
        ("mappo", "MAPPO", "#1f77b4"),
        ("happo", "HAPPO", "#9467bd"),
        ("qmix", "QMIX", "#2ca02c"),
        ("reservation_greedy", "Reservation greedy", "#555555"),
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
        "CoopCity M6: hierarchical dispatch vs flat policies "
        f"({results['protocol']['eval_episodes']} held-out episodes)"
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report_hierarchy(
    run_root: Path,
    out_dir: Path,
    eval_episodes: int = EVAL_EPISODES,
    eval_seed_base: int = EVAL_SEED_BASE,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    make_plots: bool = True,
    flat_algos: tuple[str, ...] = FLAT_ALGOS,
    seeds: tuple[int, ...] | None = None,
) -> int:
    """Evaluate hierarchy and flat policies, write JSON/markdown/plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    conditions = build_conditions()
    study_seeds = tuple(SEEDS if seeds is None else (int(s) for s in seeds))
    entries = []
    for condition in conditions:
        print(f"Evaluating hierarchy condition {condition.slug}", flush=True)
        entries.append(
            evaluate_hierarchy_condition(
                condition,
                run_root,
                flat_algos=tuple(flat_algos),
                seeds=study_seeds,
                eval_episodes=eval_episodes,
                eval_seed_base=eval_seed_base,
                n_boot=bootstrap_resamples,
                seed=BOOTSTRAP_SEED,
            )
        )
    protocol = {
        "updates": WORKER_UPDATES + DISPATCHER_UPDATES,
        "worker_updates": WORKER_UPDATES,
        "dispatcher_updates": DISPATCHER_UPDATES,
        "flat_updates": FLAT_UPDATES,
        "rollout_steps": ROLLOUT_STEPS,
        "env_steps": (WORKER_UPDATES + DISPATCHER_UPDATES) * ROLLOUT_STEPS,
        "eval_episodes": eval_episodes,
        "eval_seed_base": eval_seed_base,
        "confidence": 0.95,
        "bootstrap": {
            "n_boot": bootstrap_resamples,
            "rng_seed": BOOTSTRAP_SEED,
        },
        "seeds": list(study_seeds),
        "algos": list(HIERARCHY_ALGOS) + list(flat_algos),
        "trained_algos": list(HIERARCHY_ALGOS),
        "reused_algos": list(flat_algos),
        "conditions": list(STUDY_SLUGS),
    }
    results = {"protocol": protocol, "conditions": entries}
    (out_dir / "hierarchy_results.json").write_text(
        json.dumps(_json_safe(results), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _write_hierarchy_markdown(results, out_dir / "HIERARCHY.md")
    if make_plots:
        _plot_hierarchy(results, out_dir / "python_hierarchy.png")
    print(f"Wrote hierarchy results to {out_dir}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="train missing hierarchy checkpoints")
    run_p.add_argument("--run-dir", default=str(ROOT / "runs"))
    run_p.add_argument("--jobs", type=int, default=6)
    run_p.add_argument("--dry-run", action="store_true")

    report_p = sub.add_parser("report", help="evaluate and write M6 report")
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
        return run_hierarchy(
            Path(args.run_dir),
            jobs=args.jobs,
            dry_run=args.dry_run,
        )
    return report_hierarchy(
        Path(args.run_dir),
        Path(args.out_dir),
        eval_episodes=args.eval_episodes,
        eval_seed_base=args.eval_seed_base,
        bootstrap_resamples=args.bootstrap_resamples,
        make_plots=not args.no_plots,
    )


if __name__ == "__main__":
    raise SystemExit(main())
