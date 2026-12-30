"""Tests for the action-masking study script and report."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coopcity.train import parse_args, train  # noqa: E402
from scripts import run_masking  # noqa: E402
from scripts.run_masking import (  # noqa: E402
    _plot_masking,
    _write_masking_markdown,
    collect_missing_jobs,
    evaluate_baseline_detailed,
    report_masking,
    train_args,
)
from coopcity import CityConfig, CoopCityEnv  # noqa: E402
from coopcity.masking import action_mask  # noqa: E402


def _tiny_mappo_args(save_dir: Path, masked: bool) -> list[str]:
    flags = [
        "--algo", "mappo",
        "--updates", "1",
        "--rollout-steps", "8",
        "--minibatch-size", "8",
        "--ppo-epochs", "1",
        "--hidden", "8",
        "--eval-every", "1",
        "--eval-episodes", "1",
        "--seed", "0",
        "--save-dir", str(save_dir),
        "--no-plot",
    ]
    if masked:
        flags.append("--mask-actions")
    return flags


class TestMaskingStudy(unittest.TestCase):
    def test_train_args_and_missing_jobs(self) -> None:
        args = train_args("qmix", 2, Path("/tmp/x"))
        self.assertIn("--mask-actions", args)
        self.assertIn("qmix", args)
        self.assertIn("2", args)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = collect_missing_jobs(root, root / "logs")
            self.assertEqual(len(missing), 9)
            for algo, seed, run_dir, log_path in missing:
                self.assertTrue(log_path.name == f"{algo}_seed{seed}.log")
                self.assertEqual(run_dir, root / "masking" / f"{algo}_seed{seed}")
            make = root / "masking" / "mappo_seed0"
            make.mkdir(parents=True)
            (make / "checkpoint.pt").write_bytes(b"x")
            self.assertEqual(len(collect_missing_jobs(root, root / "logs")), 8)

    def test_baseline_detailed_masking_counts(self) -> None:
        env = CoopCityEnv(CityConfig(seed=1000))
        raw_records, raw_stats = evaluate_baseline_detailed(
            "random", env, episodes=2, seed_base=1000, apply_mask=False,
            rng=np.random.default_rng(1000),
        )
        masked_records, masked_stats = evaluate_baseline_detailed(
            "random", env, episodes=2, seed_base=1000, apply_mask=True,
            rng=np.random.default_rng(1000),
        )
        self.assertEqual(len(raw_records), 2)
        self.assertEqual(len(masked_records), 2)
        self.assertEqual(masked_stats["masked_replacements_per_episode"],
                         raw_stats["raw_illegal_actions_per_episode"])
        self.assertEqual(raw_stats["masked_replacements_per_episode"], 0.0)
        self.assertGreater(raw_stats["raw_illegal_actions_per_episode"], 0.0)
        for record in masked_records:
            self.assertEqual(record["blocked_moves"], 0.0)
            self.assertEqual(record["invalid_actions"], 0.0)
        # Greedy/reservation operate close to legal; evaluate still works.
        for name in ("greedy", "reservation_greedy"):
            records, stats = evaluate_baseline_detailed(
                name, env, episodes=2, seed_base=1000, apply_mask=True
            )
            self.assertEqual(len(records), 2)
            self.assertGreaterEqual(
                stats["raw_illegal_actions_per_episode"], 0.0
            )
            for record in records:
                self.assertEqual(record["blocked_moves"], 0.0)
                self.assertEqual(record["invalid_actions"], 0.0)

    def test_report_with_tiny_real_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            unmasked_dir = root / "runs" / "mappo_seed0"
            masked_dir = root / "runs" / "masking" / "mappo_seed0"
            train(parse_args(_tiny_mappo_args(unmasked_dir, masked=False)))
            train(parse_args(_tiny_mappo_args(masked_dir, masked=True)))
            with mock.patch.object(run_masking, "ALGOS", ("mappo",)), \
                 mock.patch.object(run_masking, "SEEDS", (0,)):
                results = run_masking.collect_results(
                    root / "runs", eval_episodes=2, n_boot=50, seed=0
                )
            self.assertEqual(set(results["learned"]), {"mappo"})
            modes = results["learned"]["mappo"]
            self.assertEqual(set(modes), set(run_masking.MODES))
            masked = modes["masked"]["summary"]
            self.assertEqual(masked["blocked_moves_mean"], 0.0)
            self.assertEqual(masked["invalid_actions_mean"], 0.0)
            self.assertEqual(modes["unmasked"]["summary"]["masked_replacements_per_episode"], 0.0)
            for mode in run_masking.MODES:
                for key in (
                    "mean", "std", "mean_ci95_lo", "mean_ci95_hi",
                    "success_mean", "steps_mean",
                    "raw_illegal_actions_per_episode",
                    "masked_replacements_per_episode",
                ):
                    self.assertIn(key, modes[mode]["summary"])
            for name in ("random", "greedy", "reservation_greedy"):
                self.assertEqual(set(results["baselines"][name]),
                                 {"unmasked", "masked"})
                self.assertEqual(
                    results["baselines"][name]["masked"]["summary"]["blocked_moves_mean"],
                    0.0,
                )
                self.assertEqual(
                    results["baselines"][name]["masked"]["summary"]["invalid_actions_mean"],
                    0.0,
                )
            out_dir = root / "benchmarks"
            md_path = root / "MASKING.md"
            _write_masking_markdown(results, md_path)
            text = md_path.read_text(encoding="utf-8")
            for heading in (
                "# CoopCity action masking / legality study",
                "## Protocol",
                "## Learned policies",
                "## Baselines",
            ):
                self.assertIn(heading, text)
            self.assertNotIn("nan", text.lower())
            png_path = root / "python_masking.png"
            _plot_masking(results, png_path)
            if png_path.exists():
                self.assertGreater(png_path.stat().st_size, 0)

            # Full report path with tiny settings and synthetic-safe JSON.
            with mock.patch.object(run_masking, "ALGOS", ("mappo",)), \
                 mock.patch.object(run_masking, "SEEDS", (0,)):
                rc = report_masking(
                    root / "runs",
                    out_dir,
                    eval_episodes=2,
                    n_boot=50,
                    make_plots=True,
                )
            self.assertEqual(rc, 0)
            payload = json.loads((out_dir / "masking_results.json").read_text())
            self.assertIn("mappo", payload["learned"])
            self.assertIn("protocol", payload)


if __name__ == "__main__":
    unittest.main()
