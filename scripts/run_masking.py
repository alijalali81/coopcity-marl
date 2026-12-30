#!/usr/bin/env python3
"""Action masking / legality study for CoopCity.

Compares three evaluation modes for MAPPO, IPPO and QMIX on the default
benchmark task:

``unmasked``
    Main-benchmark checkpoints (trained without a mask) evaluated without a
    mask.
``eval_masked``
    The same unmasked checkpoints evaluated with the conservative legality
    mask applied at act time (the network's logits/Q-values are masked before
    argmax, so the best legal action is taken).
``masked``
    Checkpoints trained *with* the mask (masked categorical sampling and
    masked PPO updates for MAPPO/IPPO; masked epsilon-greedy exploration and
    masked double-Q targets for QMIX), evaluated with the mask.

Baselines (random, greedy, reservation greedy) are evaluated both unmasked
and with a post-hoc mask that replaces illegal proposed actions with stay.

All learned policies use 1,500 updates x 256 rollout steps (384,000 steps per
seed) and 50 held-out deterministic episodes (seeds 1000..1049), matching the
main benchmark. Masked training adds 9 runs (3 algorithms x 3 seeds).

Examples::

    python3 scripts/run_masking.py run --jobs 8
    python3 scripts/run_masking.py report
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

from coopcity import (  # noqa: E402
    CityConfig,
    CoopCityEnv,
    action_mask,
    greedy_action,
    masked_actions,
    random_action,
    reservation_greedy_action,
)
from coopcity import stats as cstats  # noqa: E402
from coopcity.train import (  # noqa: E402
    _aggregate,
    _episode_eval_record,
)
from scripts.run_sweeps import (  # noqa: E402
    _json_safe,
    _load_checkpoint_agent,
)

UPDATES = 1500
ROLLOUT_STEPS = 256
EVAL_EPISODES = 50
EVAL_SEED_BASE = 1000
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0

ALGOS = ("mappo", "ippo", "qmix")
SEEDS = (0, 1, 2)
MODES = ("unmasked", "eval_masked", "masked")
BASELINES = ("random", "greedy", "reservation_greedy")
BASELINE_MODES = ("unmasked", "masked")
MODE_LABELS = {
    "unmasked": "unmasked",
    "eval_masked": "eval mask only",
    "masked": "masked training",
}
BASELINE_LABELS = {
    "random": "Random",
    "greedy": "Greedy",
    "reservation_greedy": "Reservation greedy",
}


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


def masked_run_dir(run_root: Path, algo: str, seed: int) -> Path:
    return run_root / "masking" / f"{algo}_seed{seed}"


def main_run_dir(run_root: Path, algo: str, seed: int) -> Path:
    return run_root / f"{algo}_seed{seed}"


def train_args(algo: str, seed: int, save_dir: Path) -> list[str]:
    return [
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
        "--mask-actions",
    ]


def collect_missing_jobs(
    run_root: Path, log_dir: Path
) -> list[tuple[str, int, Path, Path]]:
    jobs = []
    for algo in ALGOS:
        for seed in SEEDS:
            run_dir = masked_run_dir(run_root, algo, seed)
            if (run_dir / "checkpoint.pt").exists():
                continue
            jobs.append(
                (
                    algo,
                    seed,
                    run_dir,
                    log_dir / f"{algo}_seed{seed}.log",
                )
            )
    return jobs


def run_masking_training(
    run_root: Path, jobs: int = 8, dry_run: bool = False
) -> int:
    log_dir = run_root / "masking" / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    missing = collect_missing_jobs(run_root, log_dir)
    total = len(ALGOS) * len(SEEDS)
    if dry_run:
        for algo, seed, run_dir, log_path in missing:
            print(" ".join(train_args(algo, seed, run_dir)) + f" > {log_path} 2>&1")
        print(f"{len(missing)} missing / {total} masked-training jobs")
        return 0
    if not missing:
        print(f"All {total} masked-training runs already have checkpoints.")
        return 0
    print(
        f"Launching {len(missing)} masked-training jobs (of {total}) "
        f"with {jobs} workers",
        flush=True,
    )
    env = _thread_env()
    failures: list[tuple[str, int, int]] = []

    def execute(job):
        algo, seed, run_dir, log_path = job
        run_dir.mkdir(parents=True, exist_ok=True)
        start = time.time()
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.run(
                train_args(algo, seed, run_dir),
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=str(ROOT),
            )
        return algo, seed, proc.returncode, time.time() - start, log_path

    started = time.time()
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = {pool.submit(execute, job): job for job in missing}
        for future in as_completed(futures):
            algo, seed, rc, elapsed, log_path = future.result()
            status = "ok" if rc == 0 else f"rc={rc}"
            print(
                f"[{time.strftime('%H:%M:%S')}] masking {algo} seed{seed} "
                f"{status} in {elapsed:.0f}s ({log_path})",
                flush=True,
            )
            if rc != 0:
                failures.append((algo, seed, rc))
    print(
        f"Masked training finished in {time.time() - started:.0f}s; "
        f"{len(missing) - len(failures)} ok, {len(failures)} failed.",
        flush=True,
    )
    return 1 if failures else 0


def evaluate_agent_detailed(
    agent,
    env: CoopCityEnv,
    episodes: int,
    seed_base: int = EVAL_SEED_BASE,
    apply_mask: bool = False,
) -> tuple[dict[str, float], dict[str, float]]:
    """Evaluate a trained agent and count legality interventions.

    Returns ``(metrics, interventions)``. ``interventions`` contains the mean
    number of raw unmasked-argmax illegal proposals per episode and the mean
    number of actions changed by the mask (zero when ``apply_mask`` is False).
    """
    records: list[dict[str, float]] = []
    raw_illegal = 0
    replacements = 0
    for ep in range(episodes):
        obs, state = env.reset(seed=seed_base + ep)
        total = 0.0
        done = False
        info: dict = {}
        while not done:
            proposed, _, _ = agent.act(obs, state, deterministic=True)
            mask = action_mask(env)
            illegal = ~mask[np.arange(env.num_agents), proposed]
            raw_illegal += int(illegal.sum())
            if apply_mask:
                actions, _, _ = agent.act(
                    obs, state, deterministic=True, action_mask=mask
                )
                replacements += int(np.sum(actions != proposed))
            else:
                actions = proposed
            obs, state, rewards, dones, info = env.step(actions)
            total += float(rewards[0])
            done = bool(dones[0])
        records.append(_episode_eval_record(total, info))
    metrics = _aggregate(records)
    interventions = {
        "raw_illegal_actions_per_episode": raw_illegal / max(episodes, 1),
        "masked_replacements_per_episode": replacements / max(episodes, 1),
    }
    return metrics, interventions


def evaluate_baseline_detailed(
    name: str,
    env: CoopCityEnv,
    episodes: int,
    seed_base: int = EVAL_SEED_BASE,
    apply_mask: bool = False,
    rng: np.random.Generator | None = None,
) -> tuple[list[dict[str, float]], dict[str, float]]:
    """Evaluate a baseline with optional stay-fallback mask.

    Returns ``(per_episode_records, interventions)``. With ``apply_mask`` an
    illegal proposed action is replaced by stay, so a single proposal per step
    is used (this matches wrapping the policy in the mask wrapper).
    """
    if name == "random":
        if rng is None:
            rng = np.random.default_rng(seed_base)

        def policy(e: CoopCityEnv) -> np.ndarray:
            return random_action(e, rng)
    elif name == "greedy":
        def policy(e: CoopCityEnv) -> np.ndarray:
            return greedy_action(e)
    elif name == "reservation_greedy":
        def policy(e: CoopCityEnv) -> np.ndarray:
            return reservation_greedy_action(e)
    else:
        raise ValueError(f"unknown baseline {name!r}")

    records: list[dict[str, float]] = []
    raw_illegal = 0
    replacements = 0
    for ep in range(episodes):
        obs, state = env.reset(seed=seed_base + ep)
        total = 0.0
        done = False
        info: dict = {}
        while not done:
            mask = action_mask(env)
            proposed = np.asarray(policy(env), dtype=np.int64).reshape(-1)
            illegal = ~mask[np.arange(env.num_agents), proposed]
            raw_illegal += int(illegal.sum())
            if apply_mask:
                actions, _ = masked_actions(proposed, mask)
            else:
                actions = proposed
            replacements += int(np.sum(actions != proposed))
            obs, state, rewards, dones, info = env.step(actions)
            total += float(rewards[0])
            done = bool(dones[0])
        records.append(_episode_eval_record(total, info))
    interventions = {
        "raw_illegal_actions_per_episode": raw_illegal / max(episodes, 1),
        "masked_replacements_per_episode": replacements / max(episodes, 1),
    }
    return records, interventions


def _summarize_seed_runs(
    runs: list[dict],
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    scores = [float(run["metrics"]["return_mean"]) for run in runs]
    summary = cstats.summarize(scores, n_boot=n_boot, seed=seed)
    for key in (
        "delivered_fraction_mean",
        "success_mean",
        "steps_mean",
        "blocked_moves_mean",
        "invalid_actions_mean",
        "redundant_shop_visits_mean",
        "delivery_imbalance_mean",
    ):
        summary[key] = float(
            np.mean([float(run["metrics"][key]) for run in runs])
        )
    for key in (
        "raw_illegal_actions_per_episode",
        "masked_replacements_per_episode",
    ):
        summary[key] = float(
            np.mean([float(run["interventions"][key]) for run in runs])
        )
    wall = [
        float(run["wall_time_sec"])
        for run in runs
        if run.get("wall_time_sec") is not None
    ]
    summary["wall_time_sec_mean"] = float(np.mean(wall)) if wall else float("nan")
    summary["scores"] = scores
    return summary


def _load_metrics(run_dir: Path) -> dict:
    path = run_dir / "metrics.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def collect_results(
    run_root: Path,
    eval_episodes: int = EVAL_EPISODES,
    eval_seed_base: int = EVAL_SEED_BASE,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Evaluate all learned modes and baselines, returning the result payload."""
    env = CoopCityEnv(CityConfig(seed=eval_seed_base))
    learned: dict[str, dict] = {}
    for algo in ALGOS:
        modes: dict[str, dict] = {}
        for mode in MODES:
            if mode == "masked":
                run_dirs = [
                    masked_run_dir(run_root, algo, s) for s in SEEDS
                ]
                apply_mask = True
            else:
                run_dirs = [main_run_dir(run_root, algo, s) for s in SEEDS]
                apply_mask = mode == "eval_masked"
            runs = []
            for seed_value, run_dir in zip(SEEDS, run_dirs):
                checkpoint = run_dir / "checkpoint.pt"
                if not checkpoint.exists():
                    raise FileNotFoundError(
                        f"Missing {checkpoint}; run scripts/run_masking.py run "
                        "and the main benchmark first"
                    )
                agent, _ = _load_checkpoint_agent(checkpoint)
                metrics, interventions = evaluate_agent_detailed(
                    agent,
                    env,
                    eval_episodes,
                    seed_base=eval_seed_base,
                    apply_mask=apply_mask,
                )
                train_metrics = _load_metrics(run_dir)
                runs.append(
                    {
                        "seed": int(seed_value),
                        "checkpoint": str(checkpoint),
                        "metrics": metrics,
                        "interventions": interventions,
                        "wall_time_sec": train_metrics.get("wall_time_sec"),
                    }
                )
            modes[mode] = {
                "mode": mode,
                "apply_mask": apply_mask,
                "summary": _summarize_seed_runs(runs, n_boot=n_boot, seed=seed),
                "runs": runs,
                "eval_episodes": eval_episodes,
                "eval_seed_base": eval_seed_base,
            }
            print(
                f"Masking: {algo} {mode}: "
                f"return={modes[mode]['summary']['mean']:.2f} "
                f"success={modes[mode]['summary']['success_mean']:.0%}",
                flush=True,
            )
        learned[algo] = modes

    baselines: dict[str, dict] = {}
    for name in BASELINES:
        modes = {}
        for mode in BASELINE_MODES:
            apply_mask = mode == "masked"
            base_env = CoopCityEnv(CityConfig(seed=eval_seed_base))
            records, interventions = evaluate_baseline_detailed(
                name,
                base_env,
                eval_episodes,
                seed_base=eval_seed_base,
                apply_mask=apply_mask,
                rng=np.random.default_rng(eval_seed_base)
                if name == "random"
                else None,
            )
            scores = [float(record["return"]) for record in records]
            summary = cstats.summarize(scores, n_boot=n_boot, seed=seed)
            for key in (
                "delivered_fraction",
                "success",
                "steps",
                "blocked_moves",
                "invalid_actions",
                "redundant_shop_visits",
                "delivery_imbalance",
            ):
                summary[f"{key}_mean"] = float(
                    np.mean([float(r[key]) for r in records])
                )
            summary["raw_illegal_actions_per_episode"] = float(
                interventions["raw_illegal_actions_per_episode"]
            )
            summary["masked_replacements_per_episode"] = float(
                interventions["masked_replacements_per_episode"]
            )
            summary["scores"] = scores
            modes[mode] = {
                "mode": mode,
                "apply_mask": apply_mask,
                "summary": summary,
                "eval_episodes": eval_episodes,
                "eval_seed_base": eval_seed_base,
            }
            print(
                f"Masking baseline: {name} {mode}: "
                f"return={summary['mean']:.2f} success={summary['success_mean']:.0%}",
                flush=True,
            )
        baselines[name] = modes

    protocol = {
        "updates": UPDATES,
        "rollout_steps": ROLLOUT_STEPS,
        "env_steps": UPDATES * ROLLOUT_STEPS,
        "seeds": list(SEEDS),
        "algos": list(ALGOS),
        "modes": list(MODES),
        "baseline_modes": list(BASELINE_MODES),
        "eval_episodes": int(eval_episodes),
        "eval_seed_base": int(eval_seed_base),
        "confidence": 0.95,
        "bootstrap": {
            "n_boot": int(n_boot),
            "rng_seed": int(seed),
        },
        "mask": {
            "type": "conservative product-set legality mask",
            "rules": [
                "stay (0) always legal",
                "move (1-4) legal only into in-bounds walkable cells not "
                "currently occupied by another truck",
                "if several trucks could enter the same currently-empty cell, "
                "only the lowest-index truck keeps that move",
                "interact (5) legal at a factory with cargo below capacity or "
                "at a shop with cargo > 0 and remaining demand > 0",
            ],
            "agent_masking": "masked logits / Q-values before argmax or sampling",
            "baseline_post_hoc_masking": "illegal proposed action replaced by stay",
        },
    }
    return {"protocol": protocol, "learned": learned, "baselines": baselines}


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


def _fmt_ci(lo, hi, digits: int = 2) -> str:
    if lo is None or hi is None:
        return "-"
    lo_f, hi_f = float(lo), float(hi)
    if not (math.isfinite(lo_f) and math.isfinite(hi_f)):
        return "-"
    return f"[{lo_f:.{digits}f}, {hi_f:.{digits}f}]"


def _write_masking_markdown(results: dict, path: Path) -> None:
    protocol = results["protocol"]
    lines: list[str] = [
        "# CoopCity action masking / legality study",
        "",
        "Generated by `scripts/run_masking.py report`.",
        "",
        "## Protocol",
        "",
        f"- Training budget: {protocol['updates']} updates x "
        f"{protocol['rollout_steps']} rollout steps = "
        f"**{protocol['env_steps']:,} environment steps per seed** "
        "(same as the main benchmark), seeds 0-2.",
        f"- Deterministic evaluation: {protocol['eval_episodes']} held-out "
        f"episodes (reset seeds {protocol['eval_seed_base']}.."
        f"{protocol['eval_seed_base'] + protocol['eval_episodes'] - 1}), final "
        "checkpoint.",
        "- `unmasked`: main-benchmark checkpoint, no mask. `eval mask only`: "
        "same checkpoint with the mask applied before argmax. `masked "
        "training`: checkpoint trained with the mask (masked PPO sampling / "
        "updates for MAPPO and IPPO; masked epsilon-greedy exploration and "
        "double-Q targets for QMIX), evaluated with the mask.",
        "- Conservative legality mask: stay is always legal; moves must enter "
        "in-bounds walkable cells not occupied at decision time; when several "
        "trucks could enter the same empty cell only the lowest-index truck "
        "keeps that move; interact is legal only at a factory with spare "
        "capacity or at a shop with cargo and remaining demand. If every "
        "truck samples from its mask, blocked moves and invalid interactions "
        "are zero.",
        "- Baselines use post-hoc stay-fallback masking (illegal proposed "
        "action replaced by stay). Learned agents use logit/Q masking (best "
        "legal action).",
        "- Intervention counts are per-episode averages of individual truck "
        "actions: `raw illegal` = unmasked argmax proposals that fail the "
        "mask; `replacements` = actions changed by the mask.",
        "",
        "## Learned policies",
        "",
        "| Policy | Mode | n | Return mean ± std | Mean 95% CI | Success | "
        "Steps | Blocked / ep | Invalid / ep | Raw illegal / ep | "
        "Replacements / ep |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for algo in protocol["algos"]:
        for mode in protocol["modes"]:
            summary = results["learned"][algo][mode]["summary"]
            lines.append(
                f"| {algo.upper()} | {MODE_LABELS[mode]} | {summary['n']} | "
                f"{_fmt(summary['mean'])} ± {_fmt(summary['std'])} | "
                f"{_fmt_ci(summary['mean_ci95_lo'], summary['mean_ci95_hi'])} | "
                f"{_fmt(summary['success_mean'] * 100.0, 1)}% | "
                f"{_fmt(summary['steps_mean'], 1)} | "
                f"{_fmt(summary['blocked_moves_mean'])} | "
                f"{_fmt(summary['invalid_actions_mean'])} | "
                f"{_fmt(summary['raw_illegal_actions_per_episode'])} | "
                f"{_fmt(summary['masked_replacements_per_episode'])} |"
            )

    lines += [
        "",
        "## Baselines",
        "",
        "| Policy | Mode | n | Return mean ± std | Mean 95% CI | Success | "
        "Steps | Blocked / ep | Invalid / ep | Raw illegal / ep | "
        "Replacements / ep |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in results["baselines"]:
        for mode in protocol["baseline_modes"]:
            summary = results["baselines"][name][mode]["summary"]
            lines.append(
                f"| {BASELINE_LABELS.get(name, name)} | "
                f"{'masked' if mode == 'masked' else 'unmasked'} | "
                f"{summary['n']} | "
                f"{_fmt(summary['mean'])} ± {_fmt(summary['std'])} | "
                f"{_fmt_ci(summary['mean_ci95_lo'], summary['mean_ci95_hi'])} | "
                f"{_fmt(summary['success_mean'] * 100.0, 1)}% | "
                f"{_fmt(summary['steps_mean'], 1)} | "
                f"{_fmt(summary['blocked_moves_mean'])} | "
                f"{_fmt(summary['invalid_actions_mean'])} | "
                f"{_fmt(summary['raw_illegal_actions_per_episode'])} | "
                f"{_fmt(summary['masked_replacements_per_episode'])} |"
            )

    lines += [
        "",
        "## Notes",
        "",
        "- Returns include the `invalid_penalty`, so unmasked policies pay "
        "directly for blocked moves (walls, borders, occupied cells and "
        "collisions) and invalid interactions (interacting on a road, at a "
        "full factory, or at a satisfied/empty shop).",
        "- `eval mask only` isolates the value of test-time legality filtering; "
        "`masked training` also removes penalty feedback from exploration and "
        "PPO/QMIX updates.",
        "- The mask is a conservative product-set guarantee: every contested "
        "empty cell is cleared for all but the lowest-index adjacent truck, "
        "regardless of which action that truck actually chooses. This "
        "guarantees zero penalty events when every truck samples from its "
        "mask, but it can also reject jointly legal moves of a coordinated "
        "planner (for example when a lower-index truck could have entered a "
        "cell but chose to stay). Post-hoc stay-fallback masking is therefore "
        "not automatically an improvement for `reservation_greedy_action`, "
        "whose own joint plan is already collision-free: in this run it drops "
        "from return 14.03 / 100% success to 11.72 / 62%, while greedy is "
        "nearly unchanged (10.58 -> 10.27) and random only avoids penalties "
        "(-4.67 -> -1.33).",
        "- For `masked training` checkpoints, `raw illegal` and `replacements` "
        "are large because masked logits/Q-values receive no gradient during "
        "training, so their unmasked argmax is not a meaningful behaviour; "
        "execution always applies the mask and actual blocked/invalid events "
        "are zero. `eval mask only` keeps the original unmasked checkpoint, "
        "so its `raw illegal` count is the policy's own preference and its "
        "return/success change reflects conservative over-masking directly.",
        "",
        "## Files",
        "",
        "- `benchmarks/masking_results.json` - protocol, per-seed metrics, "
        "interventions and summaries.",
        "- `benchmarks/MASKING.md` - this report.",
        "- `benchmarks/python_masking.png` - learned return/penalties and "
        "baseline comparisons.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _plot_masking(results: dict, path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - plotting is optional
        return

    protocol = results["protocol"]
    algos = protocol["algos"]
    modes = protocol["modes"]
    colors = {
        "unmasked": "#8c8c8c",
        "eval_masked": "#1f77b4",
        "masked": "#2ca02c",
    }
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # (a) learned returns.
    ax = axes[0, 0]
    width = 0.8 / len(modes)
    x = np.arange(len(algos))
    for mi, mode in enumerate(modes):
        values, errors_lo, errors_hi = [], [], []
        for algo in algos:
            summary = results["learned"][algo][mode]["summary"]
            values.append(summary["mean"])
            lo, hi = summary["mean_ci95_lo"], summary["mean_ci95_hi"]
            errors_lo.append(
                max(0.0, summary["mean"] - lo) if math.isfinite(lo) else 0.0
            )
            errors_hi.append(
                max(0.0, hi - summary["mean"]) if math.isfinite(hi) else 0.0
            )
        ax.bar(
            x + (mi - (len(modes) - 1) / 2) * width,
            values,
            width=width,
            yerr=[errors_lo, errors_hi],
            capsize=3,
            label=MODE_LABELS[mode],
            color=colors.get(mode, "#333333"),
            alpha=0.9,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([a.upper() for a in algos])
    ax.set_ylabel("mean held-out return")
    ax.set_title("(a) Learned policies: return by legality mode")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # (b) learned penalties.
    ax = axes[0, 1]
    for mi, mode in enumerate(modes):
        penalty = [
            results["learned"][algo][mode]["summary"]["blocked_moves_mean"]
            + results["learned"][algo][mode]["summary"]["invalid_actions_mean"]
            for algo in algos
        ]
        ax.bar(
            x + (mi - (len(modes) - 1) / 2) * width,
            penalty,
            width=width,
            label=MODE_LABELS[mode],
            color=colors.get(mode, "#333333"),
            alpha=0.9,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([a.upper() for a in algos])
    ax.set_ylabel("blocked + invalid actions per episode")
    ax.set_title("(b) Learned policies: penalty events")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    baselines = list(results["baselines"])
    bx = np.arange(len(baselines))
    bwidth = 0.8 / 2
    # (c) baseline returns.
    ax = axes[1, 0]
    for mi, mode in enumerate(protocol["baseline_modes"]):
        vals, slo, shi = [], [], []
        for name in baselines:
            summary = results["baselines"][name][mode]["summary"]
            vals.append(summary["mean"])
            lo, hi = summary["mean_ci95_lo"], summary["mean_ci95_hi"]
            slo.append(max(0.0, summary["mean"] - lo) if math.isfinite(lo) else 0.0)
            shi.append(max(0.0, hi - summary["mean"]) if math.isfinite(hi) else 0.0)
        ax.bar(
            bx + (mi - (2 - 1) / 2) * bwidth,
            vals,
            width=bwidth,
            yerr=[slo, shi],
            capsize=3,
            label="masked" if mode == "masked" else "unmasked",
            color=colors["masked" if mode == "masked" else "unmasked"],
            alpha=0.9,
        )
    ax.set_xticks(bx)
    ax.set_xticklabels([BASELINE_LABELS.get(n, n) for n in baselines])
    ax.set_ylabel("mean held-out return")
    ax.set_title("(c) Baselines: return with/without stay-fallback mask")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # (d) baseline penalties.
    ax = axes[1, 1]
    for mi, mode in enumerate(protocol["baseline_modes"]):
        vals = [
            results["baselines"][name][mode]["summary"]["blocked_moves_mean"]
            + results["baselines"][name][mode]["summary"]["invalid_actions_mean"]
            for name in baselines
        ]
        ax.bar(
            bx + (mi - (2 - 1) / 2) * bwidth,
            vals,
            width=bwidth,
            label="masked" if mode == "masked" else "unmasked",
            color=colors["masked" if mode == "masked" else "unmasked"],
            alpha=0.9,
        )
    ax.set_xticks(bx)
    ax.set_xticklabels([BASELINE_LABELS.get(n, n) for n in baselines])
    ax.set_ylabel("blocked + invalid actions per episode")
    ax.set_title("(d) Baselines: penalty events")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle(
        "CoopCity action masking / legality study "
        f"({protocol['eval_episodes']} held-out episodes; seeds 0-2)"
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report_masking(
    run_root: Path,
    out_dir: Path,
    eval_episodes: int = EVAL_EPISODES,
    eval_seed_base: int = EVAL_SEED_BASE,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    make_plots: bool = True,
) -> int:
    results = collect_results(
        run_root,
        eval_episodes=eval_episodes,
        eval_seed_base=eval_seed_base,
        n_boot=n_boot,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "masking_results.json").write_text(
        json.dumps(_json_safe(results), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _write_masking_markdown(results, out_dir / "MASKING.md")
    if make_plots:
        _plot_masking(results, out_dir / "python_masking.png")
    print(f"Wrote masking results to {out_dir}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="train missing masked checkpoints")
    run_p.add_argument("--run-dir", default=str(ROOT / "runs"))
    run_p.add_argument("--jobs", type=int, default=8)
    run_p.add_argument("--dry-run", action="store_true")
    report_p = sub.add_parser("report", help="evaluate and write masking report")
    report_p.add_argument("--run-dir", default=str(ROOT / "runs"))
    report_p.add_argument("--out-dir", default=str(ROOT / "benchmarks"))
    report_p.add_argument("--eval-episodes", type=int, default=EVAL_EPISODES)
    report_p.add_argument("--eval-seed-base", type=int, default=EVAL_SEED_BASE)
    report_p.add_argument(
        "--bootstrap-resamples", type=int, default=BOOTSTRAP_RESAMPLES
    )
    report_p.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "run":
        return run_masking_training(
            Path(args.run_dir), jobs=args.jobs, dry_run=args.dry_run
        )
    return report_masking(
        Path(args.run_dir),
        Path(args.out_dir),
        eval_episodes=args.eval_episodes,
        eval_seed_base=args.eval_seed_base,
        n_boot=args.bootstrap_resamples,
        make_plots=not args.no_plots,
    )


if __name__ == "__main__":
    raise SystemExit(main())
