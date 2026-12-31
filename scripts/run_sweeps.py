#!/usr/bin/env python3
"""Train and report CoopCity environment sweeps.

Suites
------
``shaping``
    MAPPO/IPPO across target-set distance shaping coefficients
    ``{0.0, 0.01, 0.03, 0.05}`` (seeds 0-4), plus a MAPPO ablation with the
    four context flags and two nearest-target offsets zeroed at shaping
    ``0.01`` and ``0.03``.
``capacity_demand``
    MAPPO/IPPO across capacity ``{1, 2, 3}`` x shop demand ``{1-2, 1-3, 1-5}``
    (seeds 0-2).
``scaling``
    MAPPO/IPPO/QMIX across the lattice city presets ``small`` (9x9, 2 agents),
    ``default`` (12x12, 3 agents), ``large`` (15x15, 4 agents) and ``xlarge``
    (18x18, 5 agents, MAPPO/IPPO only), seeds 0-2.

The default point of each suite reuses the main-benchmark checkpoints
(``runs/<algo>_seed<seed>``) so every suite is anchored to the committed
10-seed protocol. All sweep runs use 1,500 updates x 256 rollout steps
(384,000 environment steps per seed), deterministic evaluation on 50 held-out
seeds (1000..1049), and the same reporting statistics as the main benchmark.

Examples::

    # dry-run the job list
    python3 scripts/run_sweeps.py run --suite shaping --dry-run
    # train missing runs for one suite with 8 workers
    python3 scripts/run_sweeps.py run --suite shaping --jobs 8
    # evaluate checkpoints and rebuild benchmarks/SWEEPS.md + plots
    python3 scripts/run_sweeps.py report --eval-episodes 50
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
    CITY_PRESETS,
    CityConfig,
    CoopCityEnv,
    city_preset_kwargs,
    greedy_action,
    random_action,
    reservation_greedy_action,
)
from coopcity import stats as cstats  # noqa: E402
from coopcity.train import (  # noqa: E402
    evaluate_agent,
    evaluate_policy_episodes,
)

# Kept explicit so tests and reports share the exact protocol constants.
SWEEP_UPDATES = 1500
SWEEP_ROLLOUT_STEPS = 256
SWEEP_EVAL_EPISODES = 50
SWEEP_EVAL_SEED_BASE = 1000
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0

SHAPING_COEFFS = (0.0, 0.01, 0.03, 0.05)
SHAPING_SEEDS = (0, 1, 2, 3, 4)
CONTEXT_ABLATION_COEFFS = (0.01, 0.03)
CAPACITIES = (1, 2, 3)
DEMANDS = ((1, 2), (1, 3), (1, 5))
CAPACITY_SEEDS = (0, 1, 2)
SCALING_PRESETS = ("small", "default", "large", "xlarge")
SCALING_ALGOS = ("mappo", "ippo", "qmix")
SCALING_SEEDS = (0, 1, 2)
XLARGE_ALGOS = ("mappo", "ippo")


@dataclass(frozen=True)
class Condition:
    """One environment configuration in a sweep suite."""

    suite: str
    slug: str
    label: str
    preset: str = "default"
    shaping_coef: float = 0.03
    capacity: int = 2
    demand_min: int = 1
    demand_max: int = 3
    context_features: bool = True
    algos: tuple[str, ...] = ("mappo", "ippo")
    seeds: tuple[int, ...] = (0, 1, 2)
    reuse_main: bool = False

    def city_kwargs(self, seed: int = 0) -> dict:
        return {
            **city_preset_kwargs(self.preset),
            "shaping_coef": float(self.shaping_coef),
            "capacity": int(self.capacity),
            "shop_demand_min": int(self.demand_min),
            "shop_demand_max": int(self.demand_max),
            "context_features": bool(self.context_features),
            "seed": int(seed),
        }

    def env(self, seed: int = SWEEP_EVAL_SEED_BASE) -> CoopCityEnv:
        return CoopCityEnv(CityConfig(**self.city_kwargs(seed=seed)))

    def run_path(self, run_root: Path, algo: str, seed: int) -> Path:
        if self.reuse_main:
            return run_root / f"{algo}_seed{seed}"
        return run_root / "sweeps" / self.suite / self.slug / f"{algo}_seed{seed}"

    def train_args(self, algo: str, seed: int, save_dir: Path) -> list[str]:
        args = [
            sys.executable,
            "-m",
            "coopcity.train",
            "--algo",
            algo,
            "--updates",
            str(SWEEP_UPDATES),
            "--rollout-steps",
            str(SWEEP_ROLLOUT_STEPS),
            "--eval-every",
            "100",
            "--eval-episodes",
            "20",
            "--seed",
            str(seed),
            "--preset",
            self.preset,
            "--capacity",
            str(self.capacity),
            "--shop-demand-min",
            str(self.demand_min),
            "--shop-demand-max",
            str(self.demand_max),
            "--shaping-coef",
            f"{self.shaping_coef:g}",
            "--save-dir",
            str(save_dir),
            "--no-plot",
        ]
        if not self.context_features:
            args.append("--no-context-features")
        return args


def build_conditions() -> list[Condition]:
    """All sweep conditions in a stable order."""
    conditions: list[Condition] = []
    for coef in SHAPING_COEFFS:
        conditions.append(
            Condition(
                suite="shaping",
                slug=f"c{coef:g}",
                label=f"shaping={coef:g}",
                shaping_coef=coef,
                algos=("mappo", "ippo"),
                seeds=SHAPING_SEEDS,
                reuse_main=(coef == 0.03),
            )
        )
    for coef in CONTEXT_ABLATION_COEFFS:
        conditions.append(
            Condition(
                suite="shaping",
                slug=f"noctx_c{coef:g}",
                label=f"shaping={coef:g}, no context features",
                shaping_coef=coef,
                context_features=False,
                algos=("mappo",),
                seeds=SHAPING_SEEDS,
            )
        )
    for capacity in CAPACITIES:
        for demand_min, demand_max in DEMANDS:
            default_point = (
                capacity == 2 and demand_min == 1 and demand_max == 3
            )
            conditions.append(
                Condition(
                    suite="capacity_demand",
                    slug=f"cap{capacity}_dem{demand_min}-{demand_max}",
                    label=(
                        f"capacity={capacity}, demand={demand_min}-{demand_max}"
                    ),
                    capacity=capacity,
                    demand_min=demand_min,
                    demand_max=demand_max,
                    algos=("mappo", "ippo"),
                    seeds=CAPACITY_SEEDS,
                    reuse_main=default_point,
                )
            )
    for preset in SCALING_PRESETS:
        conditions.append(
            Condition(
                suite="scaling",
                slug=preset,
                label=f"preset={preset}",
                preset=preset,
                algos=(
                    XLARGE_ALGOS if preset == "xlarge" else SCALING_ALGOS
                ),
                seeds=SCALING_SEEDS,
                reuse_main=(preset == "default"),
            )
        )
    return conditions


def conditions_for_suite(suite: str) -> list[Condition]:
    conditions = build_conditions()
    if suite == "all":
        return conditions
    return [c for c in conditions if c.suite == suite]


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
    """Return training jobs whose checkpoints do not exist yet."""
    jobs = []
    for condition in conditions:
        for algo in condition.algos:
            for seed in condition.seeds:
                run_dir = condition.run_path(run_root, algo, seed)
                checkpoint = run_dir / "checkpoint.pt"
                if checkpoint.exists():
                    continue
                log_path = (
                    log_dir / f"{condition.suite}_{condition.slug}_{algo}_seed{seed}.log"
                )
                jobs.append((condition, algo, seed, run_dir, log_path))
    return jobs


def run_sweeps(
    suite: str,
    run_root: Path,
    jobs: int = 8,
    dry_run: bool = False,
) -> int:
    conditions = conditions_for_suite(suite)
    log_dir = run_root / "sweeps" / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    missing = collect_missing_jobs(conditions, run_root, log_dir)
    total_jobs = sum(len(c.algos) * len(c.seeds) for c in conditions)
    if dry_run:
        for condition, algo, seed, run_dir, log_path in missing:
            print(
                " ".join(
                    condition.train_args(algo, seed, run_dir)
                )
                + f" > {log_path} 2>&1"
            )
        print(
            f"{len(missing)} missing / {total_jobs} total jobs for suite={suite}"
        )
        return 0
    if not missing:
        print(f"All {total_jobs} jobs for suite={suite} already have checkpoints.")
        return 0

    # Longest jobs first keeps the parallel pool from ending on a long tail.
    missing.sort(key=lambda job: 0 if job[1] == "qmix" else 1)
    print(
        f"Launching {len(missing)} jobs (of {total_jobs}) for suite={suite} "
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
        elapsed = time.time() - start
        return condition, algo, seed, proc.returncode, elapsed, log_path

    started = time.time()
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = {pool.submit(execute, job): job for job in missing}
        for future in as_completed(futures):
            condition, algo, seed, rc, elapsed, log_path = future.result()
            status = "ok" if rc == 0 else f"rc={rc}"
            print(
                f"[{time.strftime('%H:%M:%S')}] {condition.suite}/{condition.slug} "
                f"{algo} seed{seed} {status} in {elapsed:.0f}s ({log_path})",
                flush=True,
            )
            if rc != 0:
                failures.append((condition.slug, algo, seed, rc))
    print(
        f"Suite={suite} finished in {time.time() - started:.0f}s; "
        f"{len(missing) - len(failures)} ok, {len(failures)} failed.",
        flush=True,
    )
    return 1 if failures else 0


_EPISODE_METRIC_KEYS = (
    "delivered_fraction_mean",
    "success_mean",
    "steps_mean",
    "blocked_moves_mean",
    "invalid_actions_mean",
    "redundant_shop_visits_mean",
    "delivery_imbalance_mean",
)
_BASELINE_METRIC_KEYS = (
    "delivered_fraction",
    "success",
    "steps",
    "blocked_moves",
    "invalid_actions",
    "redundant_shop_visits",
    "delivery_imbalance",
)


def _load_checkpoint_agent(checkpoint: Path):
    """Load a trained agent from a checkpoint, mirroring run_benchmarks.py."""
    import torch

    from coopcity.happo import HAPPO
    from coopcity.mappo import MAPPO
    from coopcity.qmix import QMIX

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    agent_type = payload.get("agent_type")
    if agent_type is None:
        agent_type = "qmix" if "vdn" in payload.get("config", {}) else "mappo"
    if agent_type in ("qmix", "vdn"):
        agent = QMIX.from_checkpoint(str(checkpoint), device="cpu")
    elif agent_type == "happo":
        agent = HAPPO.from_checkpoint(str(checkpoint), device="cpu")
    else:
        agent = MAPPO.from_checkpoint(str(checkpoint), device="cpu")
    return agent, payload


def _summarize_runs(
    runs: list[dict], n_boot: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> dict:
    """Seed-level summary for one condition/algorithm."""
    scores = [float(run["eval"]["return_mean"]) for run in runs]
    summary = cstats.summarize(scores, n_boot=n_boot, seed=seed)
    if not math.isfinite(float(summary["iqm"])):
        # IQM is undefined for fewer than 4 seeds; keep its CI consistent.
        summary["iqm"] = float("nan")
        summary["iqm_ci95_lo"] = float("nan")
        summary["iqm_ci95_hi"] = float("nan")
    for key in _EPISODE_METRIC_KEYS:
        summary[key] = float(
            np.mean([float(run["eval"][key]) for run in runs])
        )
    wall = [
        float(run["wall_time_sec"])
        for run in runs
        if run.get("wall_time_sec") is not None
    ]
    summary["wall_time_sec_mean"] = float(np.mean(wall)) if wall else float("nan")
    summary["scores"] = scores
    return summary


def _summarize_episodes(
    records: list[dict], n_boot: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> dict:
    """Episode-level summary for a training-free baseline in one condition."""
    scores = [float(record["return"]) for record in records]
    summary = cstats.summarize(scores, n_boot=n_boot, seed=seed)
    if not math.isfinite(float(summary["iqm"])):
        summary["iqm"] = float("nan")
        summary["iqm_ci95_lo"] = float("nan")
        summary["iqm_ci95_hi"] = float("nan")
    for key in _BASELINE_METRIC_KEYS:
        summary[f"{key}_mean"] = float(
            np.mean([float(record[key]) for record in records])
        )
    summary["scores"] = scores
    return summary


def evaluate_baselines_for_condition(
    condition: Condition,
    eval_episodes: int = SWEEP_EVAL_EPISODES,
    eval_seed_base: int = SWEEP_EVAL_SEED_BASE,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Evaluate random, greedy and reservation greedy in a condition's env."""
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


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def evaluate_sweep_condition(
    condition: Condition,
    run_root: Path,
    eval_episodes: int = SWEEP_EVAL_EPISODES,
    eval_seed_base: int = SWEEP_EVAL_SEED_BASE,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Evaluate every checkpoint of one condition plus its baselines."""
    meta_env = condition.env(seed=eval_seed_base)
    entry: dict = {
        "suite": condition.suite,
        "slug": condition.slug,
        "label": condition.label,
        "params": {
            "preset": condition.preset,
            "shaping_coef": condition.shaping_coef,
            "capacity": condition.capacity,
            "shop_demand_min": condition.demand_min,
            "shop_demand_max": condition.demand_max,
            "context_features": condition.context_features,
            "reuse_main": condition.reuse_main,
        },
        "env": {
            "rows": meta_env.rows,
            "cols": meta_env.cols,
            "num_agents": meta_env.num_agents,
            "obs_dim": meta_env.obs_dim,
            "state_dim": meta_env.state_dim,
            "num_factories": len(meta_env.factories),
            "num_shops": len(meta_env.shops),
            "max_steps": meta_env.cfg.max_steps,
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
                    f"Missing {checkpoint}; run scripts/run_sweeps.py run first"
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
                            f"does not match sweep env {getattr(eval_env, key)}"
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


def _fmt_num(value, digits: int = 2) -> str:
    if value is None:
        return "-"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "-"
    return f"{number:.{digits}f}"


def _fmt_ci(lo, hi, digits: int = 2) -> str:
    if lo is None or hi is None:
        return "-"
    lo_f, hi_f = float(lo), float(hi)
    if not (math.isfinite(lo_f) and math.isfinite(hi_f)):
        return "-"
    return f"[{lo_f:.{digits}f}, {hi_f:.{digits}f}]"


def _condition_table_rows(
    condition: dict,
    label_cells: str,
    policy_names: dict[str, str] | None = None,
) -> list[str]:
    policy_names = policy_names or {}
    rows = []
    for algo, payload in condition["algorithms"].items():
        summary = payload["summary"]
        name = policy_names.get(algo, algo.upper())
        iqm = summary["iqm"]
        iqm_cell = (
            f"{_fmt_num(iqm)} "
            f"{_fmt_ci(summary['iqm_ci95_lo'], summary['iqm_ci95_hi'])}"
            if iqm is not None and math.isfinite(float(iqm))
            else "-"
        )
        rows.append(
            "| "
            f"{label_cells} | {name} | {summary['n']} | "
            f"{_fmt_num(summary['mean'])} ± {_fmt_num(summary['std'])} | "
            f"{iqm_cell} | "
            f"{_fmt_ci(summary['mean_ci95_lo'], summary['mean_ci95_hi'])} | "
            f"{_fmt_num(float(summary['success_mean']) * 100.0, 1)}% | "
            f"{_fmt_num(float(summary['delivered_fraction_mean']) * 100.0, 1)}% | "
            f"{_fmt_num(summary['steps_mean'], 1)} |"
        )
    return rows


def _write_sweep_markdown(results: dict, path: Path) -> None:
    protocol = results["protocol"]
    suites = results["suites"]
    lines: list[str] = [
        "# CoopCity environment sweep results",
        "",
        "Generated by `scripts/run_sweeps.py report`.",
        "",
        "## Protocol",
        "",
        f"- Training budget: {protocol['updates']} updates x "
        f"{protocol['rollout_steps']} rollout steps = "
        f"**{protocol['env_steps']:,} environment steps per seed** "
        "(same as the main benchmark).",
        f"- Deterministic evaluation: {protocol['eval_episodes']} held-out "
        f"episodes (reset seeds {protocol['eval_seed_base']}.."
        f"{protocol['eval_seed_base'] + protocol['eval_episodes'] - 1}), "
        "final checkpoint.",
        "- Statistics: mean ± std, median/IQR, IQM and percentile bootstrap 95% "
        f"CIs ({protocol['bootstrap']['n_boot']:,} resamples); `n` is the number "
        "of training seeds. Learned policies are each evaluated on "
        f"{protocol['eval_episodes']} held-out episodes; baselines are evaluated "
        f"on the same {protocol['eval_episodes']} episodes (statistics across "
        "episodes).",
        "- Default points reuse the committed main-benchmark checkpoints: "
        "shaping `0.03` with context features, capacity `2` with demand `1-3`, "
        "and the default 12x12 map with 3 agents.",
        "- Returns include shaping rewards, and larger/harder settings change "
        "the achievable total return (more shops, higher demand). Compare "
        "conditions on success, delivered fraction and steps as well as return.",
        "- Suites: shaping = MAPPO/IPPO, seeds 0-4; capacity/demand = "
        "MAPPO/IPPO, seeds 0-2; scaling = MAPPO/IPPO/QMIX, seeds 0-2 "
        "(xlarge: MAPPO/IPPO).",
        "",
        "## Shaping sweep",
        "",
        "| Shaping | Context | Policy | n | Return mean ± std | IQM [95% CI] | "
        "Mean 95% CI | Success | Delivered | Steps |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in suites["shaping"]["conditions"]:
        params = condition["params"]
        lines += _condition_table_rows(
            condition,
            f"{params['shaping_coef']:g} | "
            f"{'on' if params['context_features'] else 'off'}",
        )
    lines += [
        "",
        "Context `off` zeroes the four context flags and the two nearest-target "
        "offset entries (indices 3-8), matching the information in the earlier "
        "29-float observation with the same network input width. The baseline "
        "policies ignore observations, so their behaviour is identical across "
        "the context ablation at a fixed shaping coefficient.",
        "",
        "### Baselines (shaping changes the reward, so returns shift with the coefficient)",
        "",
        "| Shaping | Greedy return | Greedy success | Greedy delivered | "
        "Greedy steps | Reservation return | Reservation success | "
        "Reservation delivered | Reservation steps |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in suites["shaping"]["conditions"]:
        if not condition["params"]["context_features"]:
            continue
        greedy = condition["baselines"]["greedy"]
        reservation = condition["baselines"]["reservation_greedy"]
        lines.append(
            f"| {condition['params']['shaping_coef']:g} | "
            f"{_fmt_num(greedy['mean'])} | "
            f"{_fmt_num(float(greedy['success_mean']) * 100.0, 1)}% | "
            f"{_fmt_num(float(greedy['delivered_fraction_mean']) * 100.0, 1)}% | "
            f"{_fmt_num(greedy['steps_mean'], 1)} | "
            f"{_fmt_num(reservation['mean'])} | "
            f"{_fmt_num(float(reservation['success_mean']) * 100.0, 1)}% | "
            f"{_fmt_num(float(reservation['delivered_fraction_mean']) * 100.0, 1)}% | "
            f"{_fmt_num(reservation['steps_mean'], 1)} |"
        )

    lines += [
        "",
        "## Capacity and demand sweep",
        "",
        "| Capacity | Demand | Policy | n | Return mean ± std | "
        "IQM [95% CI] | Mean 95% CI | Success | Delivered | Steps |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in suites["capacity_demand"]["conditions"]:
        params = condition["params"]
        lines += _condition_table_rows(
            condition,
            f"{params['capacity']} | "
            f"{params['shop_demand_min']}-{params['shop_demand_max']}",
        )
    lines += [
        "",
        "### Baselines by capacity/demand",
        "",
        "| Capacity | Demand | Greedy return | Greedy success | Greedy delivered | "
        "Greedy steps | Reservation return | Reservation success | "
        "Reservation delivered | Reservation steps |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in suites["capacity_demand"]["conditions"]:
        params = condition["params"]
        greedy = condition["baselines"]["greedy"]
        reservation = condition["baselines"]["reservation_greedy"]
        lines.append(
            f"| {params['capacity']} | "
            f"{params['shop_demand_min']}-{params['shop_demand_max']} | "
            f"{_fmt_num(greedy['mean'])} | "
            f"{_fmt_num(float(greedy['success_mean']) * 100.0, 1)}% | "
            f"{_fmt_num(float(greedy['delivered_fraction_mean']) * 100.0, 1)}% | "
            f"{_fmt_num(greedy['steps_mean'], 1)} | "
            f"{_fmt_num(reservation['mean'])} | "
            f"{_fmt_num(float(reservation['success_mean']) * 100.0, 1)}% | "
            f"{_fmt_num(float(reservation['delivered_fraction_mean']) * 100.0, 1)}% | "
            f"{_fmt_num(reservation['steps_mean'], 1)} |"
        )

    lines += [
        "",
        "## Grid and agent scaling",
        "",
        "| Preset | Grid | Agents | Policy | n | Return mean ± std | "
        "IQM [95% CI] | Mean 95% CI | Success | Delivered | Steps |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in suites["scaling"]["conditions"]:
        env = condition["env"]
        params = condition["params"]
        lines += _condition_table_rows(
            condition,
            f"{params['preset']} | {env['rows']}x{env['cols']} | "
            f"{env['num_agents']}",
        )
    lines += [
        "",
        "### Baselines by city preset",
        "",
        "| Preset | Grid | Agents | Greedy return | Greedy success | "
        "Greedy delivered | Greedy steps | Reservation return | "
        "Reservation success | Reservation delivered | Reservation steps |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in suites["scaling"]["conditions"]:
        env = condition["env"]
        params = condition["params"]
        greedy = condition["baselines"]["greedy"]
        reservation = condition["baselines"]["reservation_greedy"]
        lines.append(
            f"| {params['preset']} | {env['rows']}x{env['cols']} | "
            f"{env['num_agents']} | "
            f"{_fmt_num(greedy['mean'])} | "
            f"{_fmt_num(float(greedy['success_mean']) * 100.0, 1)}% | "
            f"{_fmt_num(float(greedy['delivered_fraction_mean']) * 100.0, 1)}% | "
            f"{_fmt_num(greedy['steps_mean'], 1)} | "
            f"{_fmt_num(reservation['mean'])} | "
            f"{_fmt_num(float(reservation['success_mean']) * 100.0, 1)}% | "
            f"{_fmt_num(float(reservation['delivered_fraction_mean']) * 100.0, 1)}% | "
            f"{_fmt_num(reservation['steps_mean'], 1)} |"
        )

    lines += [
        "",
        "## Files",
        "",
        "- `benchmarks/sweep_results.json` - all sweep protocol settings, "
        "per-seed metrics and bootstrap summaries.",
        "- `benchmarks/SWEEPS.md` - this report.",
        "- `benchmarks/python_sweeps.png` - shaping curve, capacity x demand "
        "heatmaps, and grid/agent scaling curves.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _plot_sweeps(results: dict, path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - plotting is optional
        return

    suites = results["suites"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    colors = {
        "mappo": "#1f77b4",
        "ippo": "#ff7f0e",
        "qmix": "#2ca02c",
        "vdn": "#9467bd",
        "reservation_greedy": "#555555",
        "greedy": "#999999",
    }
    markers = {"mappo": "o", "ippo": "s", "qmix": "^", "vdn": "D"}

    # (a) Shaping sweep: behaviour metric (success rate), since returns
    # include the shaping reward and are not comparable across coefficients.
    ax = axes[0, 0]
    shaping = suites["shaping"]["conditions"]
    for algo in ("mappo", "ippo"):
        for context_on in (True, False):
            if not context_on and algo != "mappo":
                continue
            points = [
                c
                for c in shaping
                if bool(c["params"]["context_features"]) == context_on
                and algo in c["algorithms"]
            ]
            points.sort(key=lambda c: c["params"]["shaping_coef"])
            if not points:
                continue
            xs = [c["params"]["shaping_coef"] for c in points]
            ys = [
                float(c["algorithms"][algo]["summary"]["success_mean"]) * 100.0
                for c in points
            ]
            ax.plot(
                xs,
                ys,
                marker=markers[algo] if context_on else "x",
                linestyle="-" if context_on else "--",
                color=colors[algo],
                label=f"{algo.upper()} "
                + ("(context on)" if context_on else "(context off)"),
            )
    ax.set_xlabel("shaping coefficient")
    ax.set_ylabel("held-out success rate (%)")
    ax.set_ylim(-5, 105)
    ax.set_title("(a) Shaping sweep: success rate (5 seeds; dashed = no context)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # (b)/(c) Capacity x demand heatmaps for MAPPO and IPPO.
    capacity = suites["capacity_demand"]["conditions"]
    caps = sorted({c["params"]["capacity"] for c in capacity})
    demands = sorted(
        {(c["params"]["shop_demand_min"], c["params"]["shop_demand_max"]) for c in capacity}
    )
    lookup = {
        (c["params"]["capacity"], c["params"]["shop_demand_min"], c["params"]["shop_demand_max"]): c
        for c in capacity
    }
    matrices: dict[str, np.ndarray] = {}
    for algo in ("mappo", "ippo"):
        matrix = np.full((len(caps), len(demands)), np.nan, dtype=np.float64)
        for i, cap in enumerate(caps):
            for j, (dmin, dmax) in enumerate(demands):
                condition = lookup.get((cap, dmin, dmax))
                if condition and algo in condition["algorithms"]:
                    matrix[i, j] = (
                        float(
                            condition["algorithms"][algo]["summary"][
                                "success_mean"
                            ]
                        )
                        * 100.0
                    )
        matrices[algo] = matrix
    for ax, algo, panel in (
        (axes[0, 1], "mappo", "(b)"),
        (axes[1, 0], "ippo", "(c)"),
    ):
        matrix = matrices[algo]
        image = ax.imshow(
            matrix, cmap="viridis", aspect="auto", vmin=0.0, vmax=100.0
        )
        ax.set_xticks(range(len(demands)))
        ax.set_xticklabels([f"{d[0]}-{d[1]}" for d in demands])
        ax.set_yticks(range(len(caps)))
        ax.set_yticklabels([f"cap {c}" for c in caps])
        ax.set_xlabel("shop demand range")
        ax.set_ylabel("truck capacity")
        ax.set_title(
            f"{panel} {algo.upper()} success rate (top) and return (bottom)"
        )
        for i in range(len(caps)):
            for j in range(len(demands)):
                success = matrix[i, j]
                condition = lookup.get((caps[i], demands[j][0], demands[j][1]))
                if condition and algo in condition["algorithms"] and math.isfinite(success):
                    ret = condition["algorithms"][algo]["summary"]["mean"]
                    ax.text(
                        j,
                        i,
                        f"{success:.0f}%\nret {ret:.2f}",
                        ha="center",
                        va="center",
                        color="white" if success < 55.0 else "black",
                        fontsize=8,
                    )
        colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        colorbar.set_label("success rate (%)")

    # (d) Grid/agent scaling: success rate (task scale changes return).
    ax = axes[1, 1]
    scaling = suites["scaling"]["conditions"]
    preset_order = [p for p in SCALING_PRESETS if any(c["params"]["preset"] == p for c in scaling)]
    scaling_lookup = {c["params"]["preset"]: c for c in scaling}
    for algo in ("mappo", "ippo", "qmix"):
        xs, ys = [], []
        for idx, preset in enumerate(preset_order):
            condition = scaling_lookup.get(preset)
            if not condition or algo not in condition["algorithms"]:
                continue
            xs.append(idx)
            ys.append(
                float(condition["algorithms"][algo]["summary"]["success_mean"])
                * 100.0
            )
        if not xs:
            continue
        ax.plot(
            xs,
            ys,
            marker=markers.get(algo, "o"),
            color=colors[algo],
            label=algo.upper(),
        )
    for baseline, style in (("reservation_greedy", "--"), ("greedy", ":")):
        xs, ys = [], []
        for idx, preset in enumerate(preset_order):
            condition = scaling_lookup.get(preset)
            if not condition:
                continue
            xs.append(idx)
            ys.append(
                float(condition["baselines"][baseline]["success_mean"]) * 100.0
            )
        if xs:
            ax.plot(
                xs,
                ys,
                linestyle=style,
                marker=".",
                color=colors[baseline],
                label=baseline.replace("_", " "),
            )
    labels = []
    for preset in preset_order:
        condition = scaling_lookup.get(preset)
        if condition:
            env = condition["env"]
            labels.append(
                f"{preset}\n{env['rows']}x{env['cols']}, {env['num_agents']} agents"
            )
        else:
            labels.append(preset)
    ax.set_xticks(range(len(preset_order)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("held-out success rate (%)")
    ax.set_ylim(-5, 105)
    ax.set_title("(d) Grid/agent scaling: success rate (3 seeds)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")

    fig.suptitle(
        "CoopCity environment sweeps (deterministic evaluation, "
        f"{results['protocol']['eval_episodes']} held-out episodes)"
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _json_safe(value):
    """Recursively convert NumPy scalars and non-finite floats to strict JSON."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def report_sweeps(
    run_root: Path,
    out_dir: Path,
    eval_episodes: int = SWEEP_EVAL_EPISODES,
    eval_seed_base: int = SWEEP_EVAL_SEED_BASE,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    make_plots: bool = True,
) -> int:
    """Evaluate sweep checkpoints and write JSON/markdown/plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    suites: dict[str, dict] = {}
    for suite in ("shaping", "capacity_demand", "scaling"):
        conditions = conditions_for_suite(suite)
        print(
            f"Evaluating suite {suite}: {len(conditions)} conditions",
            flush=True,
        )
        suites[suite] = {
            "conditions": [
                evaluate_sweep_condition(
                    condition,
                    run_root,
                    eval_episodes=eval_episodes,
                    eval_seed_base=eval_seed_base,
                    n_boot=bootstrap_resamples,
                    seed=BOOTSTRAP_SEED,
                )
                for condition in conditions
            ]
        }
    protocol = {
        "updates": SWEEP_UPDATES,
        "rollout_steps": SWEEP_ROLLOUT_STEPS,
        "env_steps": SWEEP_UPDATES * SWEEP_ROLLOUT_STEPS,
        "eval_episodes": eval_episodes,
        "eval_seed_base": eval_seed_base,
        "confidence": 0.95,
        "bootstrap": {
            "n_boot": bootstrap_resamples,
            "rng_seed": BOOTSTRAP_SEED,
        },
        "suites": {
            "shaping": {
                "seeds": list(SHAPING_SEEDS),
                "algos": ["mappo", "ippo"],
                "coeffs": list(SHAPING_COEFFS),
                "context_ablation_coeffs": list(CONTEXT_ABLATION_COEFFS),
            },
            "capacity_demand": {
                "seeds": list(CAPACITY_SEEDS),
                "algos": ["mappo", "ippo"],
                "capacities": list(CAPACITIES),
                "demands": [list(d) for d in DEMANDS],
            },
            "scaling": {
                "seeds": list(SCALING_SEEDS),
                "algos": list(SCALING_ALGOS),
                "xlarge_algos": list(XLARGE_ALGOS),
                "presets": list(CITY_PRESETS),
            },
        },
    }
    results = {"protocol": protocol, "suites": suites}
    (out_dir / "sweep_results.json").write_text(
        json.dumps(_json_safe(results), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _write_sweep_markdown(results, out_dir / "SWEEPS.md")
    if make_plots:
        _plot_sweeps(results, out_dir / "python_sweeps.png")
    print(f"Wrote sweep results to {out_dir}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="train missing sweep checkpoints")
    run_p.add_argument(
        "--suite",
        choices=["shaping", "capacity_demand", "scaling", "all"],
        default="all",
    )
    run_p.add_argument("--run-dir", default=str(ROOT / "runs"))
    run_p.add_argument("--jobs", type=int, default=8)
    run_p.add_argument("--dry-run", action="store_true")

    report_p = sub.add_parser("report", help="evaluate and write sweep reports")
    report_p.add_argument("--run-dir", default=str(ROOT / "runs"))
    report_p.add_argument("--out-dir", default=str(ROOT / "benchmarks"))
    report_p.add_argument("--eval-episodes", type=int, default=SWEEP_EVAL_EPISODES)
    report_p.add_argument("--eval-seed-base", type=int, default=SWEEP_EVAL_SEED_BASE)
    report_p.add_argument("--bootstrap-resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    report_p.add_argument("--no-plots", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "run":
        return run_sweeps(
            args.suite,
            Path(args.run_dir),
            jobs=args.jobs,
            dry_run=args.dry_run,
        )
    return report_sweeps(
        Path(args.run_dir),
        Path(args.out_dir),
        eval_episodes=args.eval_episodes,
        eval_seed_base=args.eval_seed_base,
        bootstrap_resamples=args.bootstrap_resamples,
        make_plots=not args.no_plots,
    )


if __name__ == "__main__":
    raise SystemExit(main())
