#!/usr/bin/env python3
"""M4-lite study: heterogeneous fleets and dynamic demand in the Python twin.

Compares four conditions on the default 12x12 city:

``default``
    Committed main-benchmark checkpoints (homogeneous capacity 2, speed 1,
    static shop demand 1-3). Reused from ``runs/<algo>_seed<seed>``.
``hetero``
    Heterogeneous fleet: capacities ``(1, 2, 3)`` and speeds ``(2, 1, 1)``.
    A speed-2 truck advances up to two cells per move action and stops before
    a wall or occupied cell without a penalty. The two extra observation
    features are own capacity / max capacity and own speed / max speed.
``dynamic``
    Homogeneous fleet with two dynamic-demand waves at steps 30 and 60, each
    adding 1-2 crates distributed uniformly at random across shops.
``hetero_dynamic``
    Both modifications together.

All learned policies use 1,500 updates x 256 rollout steps (384,000
environment steps per seed), seeds 0-2, deterministic evaluation on 50
held-out episodes (reset seeds 1000..1049), and the same statistics as the
main benchmark. Baselines (random, greedy and reservation greedy) are
evaluated on the same held-out episodes.

Examples::

    python3 scripts/run_m4_lite.py run --jobs 6
    python3 scripts/run_m4_lite.py run --dry-run
    python3 scripts/run_m4_lite.py report --eval-episodes 50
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
from dataclasses import dataclass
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
from coopcity.train import (  # noqa: E402
    evaluate_agent,
    evaluate_policy_episodes,
)
from scripts.run_sweeps import (  # noqa: E402
    _display_path,
    _fmt_ci,
    _fmt_num,
    _json_safe,
    _load_checkpoint_agent,
    _summarize_episodes,
    _summarize_runs,
)

UPDATES = 1500
ROLLOUT_STEPS = 256
EVAL_EPISODES = 50
EVAL_SEED_BASE = 1000
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0

ALGOS = ("mappo", "ippo", "qmix")
SEEDS = (0, 1, 2)
BASELINES = ("random", "greedy", "reservation_greedy")

HETERO_CAPACITIES = (1, 2, 3)
HETERO_SPEEDS = (2, 1, 1)
DYNAMIC_INTERVAL = 30
DYNAMIC_WAVES = 2
DYNAMIC_MIN = 1
DYNAMIC_MAX = 2


@dataclass(frozen=True)
class Condition:
    """One M4-lite condition."""

    slug: str
    label: str
    capacity: int = 2
    shop_demand_min: int = 1
    shop_demand_max: int = 3
    agent_capacities: tuple[int, ...] = ()
    agent_speeds: tuple[int, ...] = ()
    demand_arrival_interval: int = 0
    demand_arrival_waves: int = 0
    demand_arrival_min: int = 1
    demand_arrival_max: int = 2
    reuse_main: bool = False
    algos: tuple[str, ...] = ALGOS
    seeds: tuple[int, ...] = SEEDS

    def city_kwargs(self, seed: int = 0) -> dict:
        return {
            "capacity": int(self.capacity),
            "shop_demand_min": int(self.shop_demand_min),
            "shop_demand_max": int(self.shop_demand_max),
            "agent_capacities": tuple(int(v) for v in self.agent_capacities),
            "agent_speeds": tuple(int(v) for v in self.agent_speeds),
            "demand_arrival_interval": int(self.demand_arrival_interval),
            "demand_arrival_waves": int(self.demand_arrival_waves),
            "demand_arrival_min": int(self.demand_arrival_min),
            "demand_arrival_max": int(self.demand_arrival_max),
            "seed": int(seed),
        }

    def env(self, seed: int = EVAL_SEED_BASE) -> CoopCityEnv:
        return CoopCityEnv(CityConfig(**self.city_kwargs(seed=seed)))

    def run_path(self, run_root: Path, algo: str, seed: int) -> Path:
        if self.reuse_main:
            return run_root / f"{algo}_seed{seed}"
        return run_root / "m4_lite" / self.slug / f"{algo}_seed{seed}"

    def train_args(self, algo: str, seed: int, save_dir: Path) -> list[str]:
        args = [
            sys.executable,
            "-m",
            "coopcity.train",
            "--algo",
            algo,
            "--updates",
            str(UPDATES),
            "--rollout-steps",
            str(ROLLOUT_STEPS),
            "--eval-every",
            "100",
            "--eval-episodes",
            "20",
            "--seed",
            str(seed),
            "--save-dir",
            str(save_dir),
            "--no-plot",
        ]
        if self.capacity != CityConfig.capacity:
            args += ["--capacity", str(self.capacity)]
        if self.shop_demand_min != CityConfig.shop_demand_min:
            args += ["--shop-demand-min", str(self.shop_demand_min)]
        if self.shop_demand_max != CityConfig.shop_demand_max:
            args += ["--shop-demand-max", str(self.shop_demand_max)]
        if self.agent_capacities:
            args += [
                "--agent-capacities",
                ",".join(str(int(v)) for v in self.agent_capacities),
            ]
        if self.agent_speeds:
            args += [
                "--agent-speeds",
                ",".join(str(int(v)) for v in self.agent_speeds),
            ]
        if self.demand_arrival_waves > 0:
            args += [
                "--demand-arrival-interval",
                str(self.demand_arrival_interval),
                "--demand-arrival-waves",
                str(self.demand_arrival_waves),
                "--demand-arrival-min",
                str(self.demand_arrival_min),
                "--demand-arrival-max",
                str(self.demand_arrival_max),
            ]
        return args


def build_conditions() -> list[Condition]:
    """All M4-lite conditions in a stable report order."""
    dynamic = {
        "demand_arrival_interval": DYNAMIC_INTERVAL,
        "demand_arrival_waves": DYNAMIC_WAVES,
        "demand_arrival_min": DYNAMIC_MIN,
        "demand_arrival_max": DYNAMIC_MAX,
    }
    hetero = {
        "agent_capacities": HETERO_CAPACITIES,
        "agent_speeds": HETERO_SPEEDS,
    }
    return [
        Condition(
            slug="default",
            label="default (homogeneous, static)",
            reuse_main=True,
            algos=tuple(ALGOS),
            seeds=tuple(SEEDS),
        ),
        Condition(
            slug="hetero",
            label="heterogeneous fleet",
            algos=tuple(ALGOS),
            seeds=tuple(SEEDS),
            **hetero,
        ),
        Condition(
            slug="dynamic",
            label="dynamic demand",
            algos=tuple(ALGOS),
            seeds=tuple(SEEDS),
            **dynamic,
        ),
        Condition(
            slug="hetero_dynamic",
            label="heterogeneous fleet + dynamic demand",
            algos=tuple(ALGOS),
            seeds=tuple(SEEDS),
            **hetero,
            **dynamic,
        ),
    ]


def _thread_env() -> dict[str, str]:
    env = dict(os.environ)
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env.setdefault(key, "1")
    return env


def collect_missing_jobs(
    conditions: list[Condition], run_root: Path, log_dir: Path
) -> list[tuple[Condition, str, int, Path, Path]]:
    """Training jobs whose checkpoints do not exist yet."""
    jobs = []
    for condition in conditions:
        for algo in condition.algos:
            for seed in condition.seeds:
                run_dir = condition.run_path(run_root, algo, seed)
                if (run_dir / "checkpoint.pt").exists():
                    continue
                log_path = log_dir / f"{condition.slug}_{algo}_seed{seed}.log"
                jobs.append((condition, algo, seed, run_dir, log_path))
    return jobs


def run_m4_lite(
    run_root: Path,
    jobs: int = 6,
    dry_run: bool = False,
) -> int:
    conditions = build_conditions()
    log_dir = run_root / "m4_lite" / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    missing = collect_missing_jobs(conditions, run_root, log_dir)
    total = sum(len(c.algos) * len(c.seeds) for c in conditions)
    if dry_run:
        for condition, algo, seed, run_dir, log_path in missing:
            print(
                " ".join(condition.train_args(algo, seed, run_dir))
                + f" > {log_path} 2>&1"
            )
        print(f"{len(missing)} missing / {total} total jobs for M4-lite")
        return 0
    if not missing:
        print(f"All {total} M4-lite jobs already have checkpoints.")
        return 0

    missing.sort(key=lambda job: 0 if job[1] == "qmix" else 1)
    print(
        f"Launching {len(missing)} jobs (of {total}) for M4-lite "
        f"with {jobs} workers",
        flush=True,
    )
    env = _thread_env()
    failures: list[tuple[str, str, int, int]] = []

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
                failures.append((condition.slug, algo, seed, rc))
    print(
        f"M4-lite finished in {time.time() - started:.0f}s; "
        f"{len(missing) - len(failures)} ok, {len(failures)} failed.",
        flush=True,
    )
    return 1 if failures else 0


def evaluate_baselines_for_condition(
    condition: Condition,
    eval_episodes: int = EVAL_EPISODES,
    eval_seed_base: int = EVAL_SEED_BASE,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Evaluate random, greedy and reservation greedy on held-out episodes."""
    env = condition.env(seed=eval_seed_base)
    rng = np.random.default_rng(eval_seed_base)
    policies = {
        "random": lambda e: random_action(e, rng),
        "greedy": greedy_action,
        "reservation_greedy": reservation_greedy_action,
    }
    out: dict[str, dict] = {}
    for name, policy in policies.items():
        records = evaluate_policy_episodes(
            policy, env, eval_episodes, eval_seed_base
        )
        out[name] = _summarize_episodes(records, n_boot=n_boot, seed=seed)
    return out


def evaluate_m4_condition(
    condition: Condition,
    run_root: Path,
    eval_episodes: int = EVAL_EPISODES,
    eval_seed_base: int = EVAL_SEED_BASE,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Evaluate every checkpoint of one condition plus its baselines."""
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
    for algo in condition.algos:
        runs = []
        for seed_value in condition.seeds:
            run_path = condition.run_path(run_root, algo, seed_value)
            checkpoint = run_path / "checkpoint.pt"
            if not checkpoint.exists():
                raise FileNotFoundError(
                    f"Missing {checkpoint}; run scripts/run_m4_lite.py run first"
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


def _fleet_label(params: dict) -> str:
    caps = params["agent_capacities"] or [params["capacity"]] * 3
    speeds = params["agent_speeds"] or [1] * 3
    return "caps " + "/".join(str(int(v)) for v in caps) + ", speeds " + "/".join(
        str(int(v)) for v in speeds
    )


def _demand_label(params: dict) -> str:
    if params["demand_arrival_waves"] <= 0:
        return f"static {params['shop_demand_min']}-{params['shop_demand_max']}"
    return (
        f"+{params['demand_arrival_waves']} waves x "
        f"{params['demand_arrival_min']}-{params['demand_arrival_max']} "
        f"@ step {params['demand_arrival_interval']}"
    )


def _write_m4_markdown(results: dict, path: Path) -> None:
    protocol = results["protocol"]
    conditions = results["conditions"]
    lines: list[str] = [
        "# CoopCity M4-lite: heterogeneous fleets and dynamic demand",
        "",
        "Generated by `scripts/run_m4_lite.py report`.",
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
        f"{', '.join(a.upper() for a in protocol['algos'])}; the `default` "
        "condition reuses the committed main-benchmark checkpoints.",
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
        "Condition details:",
        "",
        "- **`default`** is the 12x12 static-demand benchmark with three "
        "capacity-2, speed-1 trucks; its checkpoints and baselines are the "
        "same protocol as the main benchmark.",
        "- **`hetero`** gives truck 0 capacity 1 and speed 2, truck 1 "
        "capacity 2 and speed 1, and truck 2 capacity 3 and speed 1. A move "
        "action advances a truck up to its speed along the chosen direction "
        "and stops before a wall or occupied cell; only a move that enters no "
        "cell is penalised as blocked. Two observation features are appended "
        "(own capacity / max capacity, own speed / max speed), taking "
        "`obs_dim` from 35 to 37 and `state_dim` from 110 to 116. The Unity-"
        "facing `greedy_action` heuristic is unchanged.",
        "- **`dynamic`** keeps the homogeneous fleet but adds two demand "
        "waves after steps 30 and 60. Each wave adds a random 1-2 crates "
        "distributed uniformly at random across the four shops; the total "
        "episode demand is pre-sampled at reset and included in "
        "`initial_demand` and `remaining_demand`. The episode can finish only "
        "after all waves have arrived and all demand is delivered. Demand "
        "observations are normalised by the worst-case per-shop demand "
        "(3 + 2 x 2 = 7).",
        "- **`hetero_dynamic`** combines both modifications. Because total "
        "demand is larger than in the static task, returns are not directly "
        "comparable across conditions; compare success, delivered fraction "
        "and steps as well as return.",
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
        "- `benchmarks/m4_results.json` - protocol, per-condition environment "
        "metadata, per-seed evaluations and bootstrap summaries.",
        "- `benchmarks/M4_LITE.md` - this report.",
        "- `benchmarks/python_m4.png` - success-rate and return comparisons "
        "across conditions and policies.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _plot_m4_lite(results: dict, path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - plotting is optional
        return

    conditions = results["conditions"]
    labels = [entry["slug"].replace("_", "\n+ ") for entry in conditions]
    policy_specs = [
        ("mappo", "MAPPO", "#1f77b4"),
        ("ippo", "IPPO", "#ff7f0e"),
        ("qmix", "QMIX", "#2ca02c"),
        ("reservation_greedy", "Reservation greedy", "#555555"),
        ("greedy", "Greedy", "#999999"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(conditions))
    width = 0.16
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
        "CoopCity M4-lite: heterogeneous fleet and dynamic demand "
        f"(3 seeds; {results['protocol']['eval_episodes']} held-out episodes)"
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report_m4_lite(
    run_root: Path,
    out_dir: Path,
    eval_episodes: int = EVAL_EPISODES,
    eval_seed_base: int = EVAL_SEED_BASE,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    make_plots: bool = True,
) -> int:
    """Evaluate M4-lite checkpoints and write JSON/markdown/plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    conditions = build_conditions()
    entries = []
    for condition in conditions:
        print(f"Evaluating M4-lite condition {condition.slug}", flush=True)
        entries.append(
            evaluate_m4_condition(
                condition,
                run_root,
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
        "seeds": list(SEEDS),
        "algos": list(ALGOS),
        "hetero_capacities": list(HETERO_CAPACITIES),
        "hetero_speeds": list(HETERO_SPEEDS),
        "dynamic": {
            "interval": DYNAMIC_INTERVAL,
            "waves": DYNAMIC_WAVES,
            "crates_min": DYNAMIC_MIN,
            "crates_max": DYNAMIC_MAX,
        },
    }
    results = {"protocol": protocol, "conditions": entries}
    (out_dir / "m4_results.json").write_text(
        json.dumps(_json_safe(results), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _write_m4_markdown(results, out_dir / "M4_LITE.md")
    if make_plots:
        _plot_m4_lite(results, out_dir / "python_m4.png")
    print(f"Wrote M4-lite results to {out_dir}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="train missing M4-lite checkpoints")
    run_p.add_argument("--run-dir", default=str(ROOT / "runs"))
    run_p.add_argument("--jobs", type=int, default=6)
    run_p.add_argument("--dry-run", action="store_true")

    report_p = sub.add_parser("report", help="evaluate and write M4-lite report")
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
        return run_m4_lite(
            Path(args.run_dir),
            jobs=args.jobs,
            dry_run=args.dry_run,
        )
    return report_m4_lite(
        Path(args.run_dir),
        Path(args.out_dir),
        eval_episodes=args.eval_episodes,
        eval_seed_base=args.eval_seed_base,
        bootstrap_resamples=args.bootstrap_resamples,
        make_plots=not args.no_plots,
    )


if __name__ == "__main__":
    raise SystemExit(main())
