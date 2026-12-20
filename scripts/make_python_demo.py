#!/usr/bin/env python3
"""Render a polished demo video of the CoopCity Python digital twin.

The animation shows a full deterministic episode: three trucks leave their
depots, load crates at factories, deliver them to demanding shops and end on
the shared team reward. Frames are drawn with Matplotlib and piped straight to
``ffmpeg`` (H.264 MP4). A poster PNG and an optional GIF are derived with
``ffmpeg`` as well, so no Unity installation is needed.

Examples (from the repository root)::

    # Uses runs/mappo_seed0/checkpoint.pt when present, else the greedy rule.
    python3 scripts/make_python_demo.py

    # Explicitly use the trained policy on another held-out episode seed.
    python3 scripts/make_python_demo.py --policy mappo --seed 1000

    # No checkpoint required.
    python3 scripts/make_python_demo.py --policy greedy --seed 1004
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coopcity import CityConfig, CoopCityEnv, greedy_action, make_env  # noqa: E402
from coopcity.env import ACTION_NAMES  # noqa: E402
from coopcity.mappo import MAPPO  # noqa: E402

# ----------------------------------------------------------------------------
# Palette
# ----------------------------------------------------------------------------
BG = "#0b1120"
PANEL = "#111a2e"
PANEL_EDGE = "#1f2d45"
DIVIDER = "#1e293b"
ROAD = "#18233a"
ROAD_EDGE = "#24324d"
BUILDINGS = ("#24324c", "#2b2f4a", "#23384c", "#30354f", "#283550")
TEXT = "#f8fafc"
MUTED = "#94a3b8"
FAINT = "#64748b"
ACCENT = "#7dd3fc"
FACTORY = "#f59e0b"
FACTORY_EDGE = "#fcd34d"
FACTORY_TEXT = "#2b1a02"
SHOP = "#2563eb"
SHOP_EDGE = "#93c5fd"
SHOP_EMPTY = "#17304f"
GREEN = "#22c55e"
GREEN_LIGHT = "#86efac"
GOLD = "#facc15"
BADGE = "#fde047"
TRUCK_COLORS = ("#22d3ee", "#a3e635", "#f472b6")


# ----------------------------------------------------------------------------
# Episode trace
# ----------------------------------------------------------------------------
@dataclass
class StepRecord:
    step: int
    actions: tuple[int, ...]
    prev_pos: np.ndarray
    pos: np.ndarray
    prev_cargo: np.ndarray
    cargo: np.ndarray
    prev_demand: np.ndarray
    demand: np.ndarray
    reward: float
    total_return: float
    delivered: int
    events: list[dict] = field(default_factory=list)


@dataclass
class Trace:
    policy: str
    policy_label: str
    policy_info: dict
    seed: int
    capacity: int
    max_steps: int
    factories: tuple[tuple[int, int], ...]
    shops: tuple[tuple[int, int], ...]
    init_pos: np.ndarray
    init_cargo: np.ndarray
    init_demand: np.ndarray
    steps: list[StepRecord]
    success: bool
    final_return: float


def _shop_index(shops: tuple[tuple[int, int], ...], cell: tuple[int, int]) -> int:
    try:
        return shops.index(cell)
    except ValueError:
        return -1


def _factory_index(
    factories: tuple[tuple[int, int], ...], cell: tuple[int, int]
) -> int:
    try:
        return factories.index(cell)
    except ValueError:
        return -1


def collect_trace(
    policy: str,
    seed: int,
    checkpoint: Path,
    max_steps: int = 120,
) -> Trace:
    env = CoopCityEnv(CityConfig(seed=seed))
    obs, state = env.reset(seed=seed)

    agent: Optional[MAPPO] = None
    if policy == "mappo":
        if not checkpoint.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint}. Train first with "
                "scripts/run_all.sh or use --policy greedy."
            )
        agent = MAPPO.from_checkpoint(checkpoint, device="cpu")

    init_pos = env.agent_pos.copy()
    init_cargo = env.cargo.copy()
    init_demand = env.demand.copy()

    steps: list[StepRecord] = []
    total_return = 0.0

    while True:
        prev_pos = env.agent_pos.copy()
        prev_cargo = env.cargo.copy()
        prev_demand = env.demand.copy()

        if agent is not None:
            actions, _, _ = agent.act(obs, state, deterministic=True)
        else:
            actions = greedy_action(env)
        actions = np.asarray(actions, dtype=np.int64)

        obs, state, rewards, dones, info = env.step(actions)
        reward = float(rewards[0])
        total_return += reward

        events: list[dict] = []
        for i in range(env.num_agents):
            cell = (int(env.agent_pos[i][0]), int(env.agent_pos[i][1]))
            delta = int(info["cargo"][i] - prev_cargo[i])
            if delta > 0:
                events.append(
                    {
                        "kind": "pickup",
                        "agent": i,
                        "cell": cell,
                        "amount": delta,
                        "cargo": int(info["cargo"][i]),
                        "factory": _factory_index(env.factories, cell),
                    }
                )
            elif delta < 0:
                sidx = _shop_index(env.shops, cell)
                events.append(
                    {
                        "kind": "delivery",
                        "agent": i,
                        "cell": cell,
                        "amount": -delta,
                        "shop": sidx,
                        "shop_remaining": int(info["demand"][sidx]),
                    }
                )

        steps.append(
            StepRecord(
                step=int(info["step"]),
                actions=tuple(int(a) for a in actions),
                prev_pos=prev_pos,
                pos=env.agent_pos.copy(),
                prev_cargo=prev_cargo,
                cargo=env.cargo.copy(),
                prev_demand=prev_demand,
                demand=env.demand.copy(),
                reward=reward,
                total_return=total_return,
                delivered=int(info["delivered"]),
                events=events,
            )
        )
        if bool(dones[0]):
            break

    if policy == "mappo":
        policy_label = "MAPPO (centralised critic)"
    else:
        policy_label = "Greedy heuristic (not learned)"

    return Trace(
        policy=policy,
        policy_label=policy_label,
        policy_info=policy_metadata(policy, checkpoint),
        seed=seed,
        capacity=env.cfg.capacity,
        max_steps=max_steps,
        factories=env.factories,
        shops=env.shops,
        init_pos=init_pos,
        init_cargo=init_cargo,
        init_demand=init_demand,
        steps=steps,
        success=bool(info["success"]),
        final_return=total_return,
    )


def policy_metadata(policy: str, checkpoint: Path) -> dict:
    if policy != "mappo":
        return {
            "line1": "Nearest-target rule with a blocked-move fallback",
            "line2": "Same rule as DeliveryAgent.Heuristic in the Unity scene",
        }

    meta: dict = {"line1": "Per-agent actors + global-state critic", "line2": ""}
    metrics_path = checkpoint.parent / "metrics.json"
    if not metrics_path.exists():
        return meta
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    seed = int(metrics.get("seed", 0))
    cfg = metrics.get("config", {})
    update = seed
    history = metrics.get("eval_history") or []
    if history:
        update = int(history[-1].get("update", update))
    meta["line1"] = (
        f"seed {seed}  •  {update:,} PPO updates × "
        f"{int(cfg.get('rollout_steps', 256))} steps"
    )

    # Prefer the 50-seed benchmark number when the committed results exist.
    results_path = ROOT / "benchmarks" / "python_results.json"
    delivered: Optional[float] = None
    success: Optional[float] = None
    eval_episodes: Optional[int] = None
    if results_path.exists():
        try:
            results = json.loads(results_path.read_text(encoding="utf-8"))
            eval_episodes = int(results["protocol"]["eval_episodes"])
            for run in results.get("algorithms", {}).get(policy, {}).get("runs", []):
                if int(run.get("seed", -1)) == seed:
                    delivered = float(run["eval"]["delivered_fraction_mean"])
                    success = float(run["eval"]["success_mean"])
                    break
        except Exception:
            delivered = success = None
    if delivered is None:
        final_eval = metrics.get("final_eval") or {}
        if "delivered_fraction_mean" in final_eval:
            delivered = float(final_eval["delivered_fraction_mean"])
            success = float(final_eval["success_mean"])
    if delivered is not None and success is not None:
        prefix = (
            f"{eval_episodes}-episode held-out eval" if eval_episodes else "Held-out eval"
        )
        meta["line2"] = f"{prefix}: {delivered:.1%} delivered, {success:.0%} success"
    return meta


# ----------------------------------------------------------------------------
# Events
# ----------------------------------------------------------------------------
def event_texts(event: dict) -> tuple[str, str, str]:
    """Return (card title, card detail, on-map callout)."""
    agent = event["agent"] + 1
    if event["kind"] == "pickup":
        amount = event["amount"]
        crate = "a crate" if amount == 1 else f"{amount} crates"
        title = f"Truck {agent} picked up {crate}"
        detail = (
            f"Factory {event['factory'] + 1}  •  +{0.1 * amount:.1f} reward  •  "
            f"cargo {event['cargo']}"
        )
        callout = f"+{amount} picked up"
        return title, detail, callout
    amount = event["amount"]
    crate = "crate" if amount == 1 else "crates"
    title = f"Truck {agent} delivered {amount} {crate}"
    detail = (
        f"Shop {event['shop'] + 1}  •  +{1.0 * amount:.1f} reward  •  "
        f"shop demand left {event['shop_remaining']}"
    )
    callout = f"+{amount} delivered"
    return title, detail, callout


# ----------------------------------------------------------------------------
# Renderer
# ----------------------------------------------------------------------------
class DemoRenderer:
    WIDTH = 1280
    HEIGHT = 720
    DPI = 100
    STEP_FRAMES = 10
    FPS = 30

    def __init__(self, trace: Trace) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

        self.plt = plt
        self.Line2D = Line2D
        self.Circle = Circle
        self.FancyBboxPatch = FancyBboxPatch
        self.Rectangle = Rectangle
        self.trace = trace
        self.cfg = CityConfig()
        self.n_agents = len(trace.init_pos)
        self.n_shops = len(trace.shops)
        self.initial_demand = int(trace.init_demand.sum())

        self.fig = plt.figure(
            figsize=(self.WIDTH / self.DPI, self.HEIGHT / self.DPI),
            dpi=self.DPI,
            facecolor=BG,
        )
        self._build_header()
        self._build_city()
        self._build_panel()
        self._build_intro()

    # ------------------------------------------------------------- primitives
    def _card(self, ax, x: float, y: float, w: float, h: float) -> None:
        patch = self.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.035",
            transform=ax.transAxes,
            facecolor=PANEL,
            edgecolor=PANEL_EDGE,
            linewidth=1.0,
            zorder=1,
            clip_on=False,
        )
        ax.add_patch(patch)

    # ------------------------------------------------------------------ header
    def _build_header(self) -> None:
        fig = self.fig
        fig.text(
            0.032,
            0.952,
            "CoopCity",
            fontsize=23,
            fontweight="bold",
            color=TEXT,
            va="center",
        )
        fig.text(
            0.162,
            0.950,
            "Python Digital Twin",
            fontsize=17,
            color=ACCENT,
            va="center",
        )
        fig.text(
            0.032,
            0.910,
            "Cooperative city logistics  •  3 trucks, 3 factories, 4 shops  •  "
            "shared team reward  •  deterministic held-out episode",
            fontsize=9.3,
            color=MUTED,
            va="center",
        )
        fig.add_artist(
            self.Line2D(
                [0.032, 0.968],
                [0.887, 0.887],
                transform=fig.transFigure,
                color=DIVIDER,
                linewidth=1.2,
            )
        )
        fig.text(
            0.968,
            0.952,
            "reference twin  •  no Unity runtime",
            fontsize=8.3,
            color=FAINT,
            ha="right",
            va="center",
        )
        fig.text(
            0.032,
            0.022,
            "Generated by scripts/make_python_demo.py  •  same observation, action, "
            "reward and episode contract as the Unity ML-Agents project",
            fontsize=7.3,
            color=FAINT,
            va="center",
        )

    # -------------------------------------------------------------------- city
    def _build_city(self) -> None:
        fig = self.fig
        self.ax_city = fig.add_axes([0.032, 0.060, 0.4609, 0.8194])
        ax = self.ax_city
        rows = len(self.cfg.map_rows)
        cols = len(self.cfg.map_rows[0])
        ax.set_xlim(-0.5, cols - 0.5)
        ax.set_ylim(rows - 0.5, -0.5)
        ax.set_aspect("equal")
        ax.set_facecolor(BG)
        ax.axis("off")

        # Static tiles: roads and buildings.
        for r in range(rows):
            for c in range(cols):
                walkable = self.cfg.map_rows[r][c] != "#"
                if walkable:
                    ax.add_patch(
                        self.FancyBboxPatch(
                            (c - 0.44, r - 0.44),
                            0.88,
                            0.88,
                            boxstyle="round,pad=0,rounding_size=0.11",
                            facecolor=ROAD,
                            edgecolor=ROAD_EDGE,
                            linewidth=0.6,
                            zorder=1,
                        )
                    )
                else:
                    color = BUILDINGS[(r * 7 + c * 13) % len(BUILDINGS)]
                    ax.add_patch(
                        self.FancyBboxPatch(
                            (c - 0.46, r - 0.46),
                            0.92,
                            0.92,
                            boxstyle="round,pad=0,rounding_size=0.12",
                            facecolor=color,
                            edgecolor="#3a4a68",
                            linewidth=0.5,
                            zorder=1,
                        )
                    )
                    # Subtle roof highlight.
                    ax.add_patch(
                        self.Rectangle(
                            (c - 0.30, r - 0.36),
                            0.60,
                            0.07,
                            facecolor="#ffffff",
                            alpha=0.06,
                            edgecolor="none",
                            zorder=2,
                        )
                    )

        # Factories.
        for i, (r, c) in enumerate(self.trace.factories):
            ax.add_patch(
                self.FancyBboxPatch(
                    (c - 0.33, r - 0.33),
                    0.66,
                    0.66,
                    boxstyle="round,pad=0,rounding_size=0.13",
                    facecolor=FACTORY,
                    edgecolor=FACTORY_EDGE,
                    linewidth=1.2,
                    zorder=3,
                )
            )
            ax.text(
                c,
                r,
                f"F{i + 1}",
                ha="center",
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color=FACTORY_TEXT,
                zorder=4,
            )

        # Shops with demand badges.
        self.shop_pads: list = []
        self.shop_labels: list = []
        self.shop_badges: list = []
        self.shop_badge_texts: list = []
        for i, (r, c) in enumerate(self.trace.shops):
            pad = self.FancyBboxPatch(
                (c - 0.33, r - 0.33),
                0.66,
                0.66,
                boxstyle="round,pad=0,rounding_size=0.13",
                facecolor=SHOP,
                edgecolor=SHOP_EDGE,
                linewidth=1.1,
                zorder=3,
            )
            ax.add_patch(pad)
            self.shop_pads.append(pad)
            self.shop_labels.append(
                ax.text(
                    c - 0.08,
                    r + 0.04,
                    f"S{i + 1}",
                    ha="center",
                    va="center",
                    fontsize=8.0,
                    fontweight="bold",
                    color="#e0f2fe",
                    zorder=4,
                )
            )
            badge = self.Circle(
                (c + 0.28, r - 0.28),
                0.20,
                facecolor=BADGE,
                edgecolor=BG,
                linewidth=1.1,
                zorder=6,
            )
            ax.add_patch(badge)
            self.shop_badges.append(badge)
            self.shop_badge_texts.append(
                ax.text(
                    c + 0.28,
                    r - 0.285,
                    "0",
                    ha="center",
                    va="center",
                    fontsize=8.6,
                    fontweight="bold",
                    color="#1f2937",
                    zorder=7,
                )
            )

        # Event highlight pool.
        self.highlights: list = []
        for _ in range(4):
            patch = self.FancyBboxPatch(
                (0, 0),
                0,
                0,
                boxstyle="round,pad=0,rounding_size=0.14",
                facecolor=GREEN,
                edgecolor=GREEN,
                linewidth=2.2,
                alpha=0.0,
                zorder=8,
            )
            ax.add_patch(patch)
            self.highlights.append(patch)

        # Callout pool.
        self.callouts: list = []
        for _ in range(4):
            self.callouts.append(
                ax.text(
                    0,
                    0,
                    "",
                    ha="center",
                    va="center",
                    fontsize=8.0,
                    fontweight="bold",
                    color=GOLD,
                    zorder=22,
                    bbox={
                        "boxstyle": "round,pad=0.32",
                        "facecolor": "#0b1120",
                        "edgecolor": "#334155",
                        "linewidth": 0.8,
                        "alpha": 0.94,
                    },
                    visible=False,
                )
            )

        # Trucks.
        self.truck_shadows: list = []
        self.truck_bodies: list = []
        self.truck_labels: list = []
        self.cargo_tiles: list = []
        for i in range(self.n_agents):
            color = TRUCK_COLORS[i % len(TRUCK_COLORS)]
            r, c = self.trace.init_pos[i]
            self.truck_shadows.append(
                self.Circle(
                    (c + 0.055, r + 0.06),
                    0.33,
                    facecolor="#000000",
                    alpha=0.35,
                    edgecolor="none",
                    zorder=9,
                )
            )
            ax.add_patch(self.truck_shadows[-1])
            body = self.Circle(
                (c, r),
                0.30,
                facecolor=color,
                edgecolor="#ffffff",
                linewidth=1.5,
                zorder=10,
            )
            ax.add_patch(body)
            self.truck_bodies.append(body)
            self.truck_labels.append(
                ax.text(
                    c,
                    r,
                    f"T{i + 1}",
                    ha="center",
                    va="center",
                    fontsize=7.6,
                    fontweight="bold",
                    color="#0b1120",
                    zorder=13,
                )
            )
            tiles = []
            for _ in range(self.trace.capacity):
                tile = self.Rectangle(
                    (0, 0),
                    0.15,
                    0.15,
                    facecolor=GOLD,
                    edgecolor="#78350f",
                    linewidth=0.8,
                    zorder=12,
                    visible=False,
                )
                ax.add_patch(tile)
                tiles.append(tile)
            self.cargo_tiles.append(tiles)

        # Completion banner.
        self.banner = ax.text(
            5.5,
            10.95,
            "",
            ha="center",
            va="center",
            fontsize=9.4,
            fontweight="bold",
            color="#bbf7d0",
            zorder=30,
            visible=False,
            bbox={
                "boxstyle": "round,pad=0.5",
                "facecolor": "#052e16",
                "edgecolor": GREEN,
                "linewidth": 1.4,
                "alpha": 0.97,
            },
        )

    # ------------------------------------------------------------- side panel
    def _build_panel(self) -> None:
        fig = self.fig
        self.ax = ax = fig.add_axes([0.535, 0.060, 0.433, 0.8194])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.set_facecolor(BG)

        # ---- Episode card
        self._card(ax, 0.01, 0.60, 0.98, 0.39)
        ax.text(
            0.055, 0.955, "EPISODE", fontsize=8.2, fontweight="bold",
            color=ACCENT, va="center",
        )
        ax.text(
            0.945, 0.955, f"held-out seed {self.trace.seed}", fontsize=8.2,
            color=MUTED, ha="right", va="center",
        )
        self.step_text = ax.text(
            0.055, 0.885, "Step 0 / 120", fontsize=15.5, fontweight="bold",
            color=TEXT, va="center",
        )
        self.delivered_text = ax.text(
            0.055, 0.805, "Delivered 0 / 0 crates", fontsize=9.8, color=TEXT,
            va="center",
        )
        self.pct_text = ax.text(
            0.945, 0.805, "0%", fontsize=9.8, fontweight="bold", color=GREEN,
            ha="right", va="center",
        )
        ax.add_patch(
            self.FancyBboxPatch(
                (0.055, 0.748), 0.89, 0.044,
                boxstyle="round,pad=0,rounding_size=0.03",
                transform=ax.transAxes, facecolor="#1e293b",
                edgecolor="none", zorder=2,
            )
        )
        self.progress_fill = self.Rectangle(
            (0.055, 0.748), 0.0, 0.044, transform=ax.transAxes,
            facecolor=GREEN, edgecolor="none", zorder=3,
        )
        ax.add_patch(self.progress_fill)
        ax.text(
            0.055, 0.688, "TEAM RETURN", fontsize=8.2, fontweight="bold",
            color=ACCENT, va="center",
        )
        ax.text(
            0.945, 0.688, "shared by all trucks", fontsize=8.3, color=MUTED,
            ha="right", va="center",
        )
        self.return_text = ax.text(
            0.055, 0.637, "+0.00", fontsize=17.5, fontweight="bold",
            color=GOLD, va="center",
        )
        ax.text(
            0.945, 0.637, "delivery +1.0  •  pickup +0.1", fontsize=8.0,
            color=MUTED, ha="right", va="center",
        )

        # ---- Latest event card
        self._card(ax, 0.01, 0.358, 0.98, 0.227)
        ax.text(
            0.055, 0.553, "LATEST EVENT", fontsize=8.2, fontweight="bold",
            color=ACCENT, va="center",
        )
        self.event_tag = ax.text(
            0.945, 0.553, "", fontsize=8.0, color=MUTED, ha="right", va="center",
        )
        self.event_title = ax.text(
            0.055, 0.492, "Episode started", fontsize=12.2, fontweight="bold",
            color=TEXT, va="center",
        )
        self.event_detail = ax.text(
            0.055, 0.418,
            "All trucks leave the depot for the nearest factories",
            fontsize=8.8, color=MUTED, va="center",
        )

        # ---- Policy card
        self._card(ax, 0.01, 0.14, 0.98, 0.203)
        ax.text(
            0.055, 0.310, "POLICY", fontsize=8.2, fontweight="bold",
            color=ACCENT, va="center",
        )
        ax.text(
            0.055, 0.260, self.trace.policy_label, fontsize=11.4,
            fontweight="bold", color=TEXT, va="center",
        )
        ax.text(
            0.055, 0.207, self.trace.policy_info.get("line1", ""), fontsize=8.5,
            color=MUTED, va="center",
        )
        line2 = self.trace.policy_info.get("line2", "")
        ax.text(
            0.055, 0.162, line2 or "Held-out deterministic evaluation",
            fontsize=8.5, color=GREEN_LIGHT, va="center",
        )

        # ---- Legend card
        self._card(ax, 0.01, 0.0, 0.98, 0.125)
        legend_y = 0.096
        items = [
            (0.055, "square", FACTORY, "Factory"),
            (0.205, "square", SHOP, "Shop"),
            (0.315, "square", GOLD, "Cargo"),
            (0.430, "dot", TRUCK_COLORS[0], "T1"),
            (0.530, "dot", TRUCK_COLORS[1], "T2"),
            (0.630, "dot", TRUCK_COLORS[2], "T3"),
        ]
        for x, kind, color, label in items:
            if kind == "square":
                ax.add_patch(
                    self.FancyBboxPatch(
                        (x, legend_y - 0.014), 0.026, 0.034,
                        boxstyle="round,pad=0,rounding_size=0.008",
                        transform=ax.transAxes, facecolor=color,
                        edgecolor="none", zorder=3,
                    )
                )
            else:
                ax.add_patch(
                    self.Circle(
                        (x + 0.013, legend_y + 0.003), 0.015,
                        transform=ax.transAxes, facecolor=color,
                        edgecolor="none", zorder=3,
                    )
                )
            ax.text(
                x + 0.036, legend_y + 0.001, label, fontsize=7.8, color=TEXT,
                va="center",
            )
        ax.text(
            0.055, 0.060,
            "Shared reward:  +1.0 delivered crate  •  +0.1 pickup  •  "
            "+2.0 completion bonus",
            fontsize=7.1, color=MUTED, va="center",
        )
        ax.text(
            0.055, 0.030,
            "Penalties:  −0.005 per truck per step  •  "
            "−0.02 invalid interaction or blocked move",
            fontsize=7.1, color=MUTED, va="center",
        )

    # ------------------------------------------------------------------- intro
    def _build_intro(self) -> None:
        overlay = self.fig.add_axes([0.032, 0.060, 0.4609, 0.8194], zorder=60)
        overlay.set_xlim(0, 1)
        overlay.set_ylim(0, 1)
        overlay.set_facecolor(BG)
        overlay.patch.set_alpha(0.97)
        overlay.set_xticks([])
        overlay.set_yticks([])
        for spine in overlay.spines.values():
            spine.set_visible(False)
        self.intro_ax = overlay
        self.intro_artists: list = []

        def add(artist):
            self.intro_artists.append(artist)
            return artist

        add(
            overlay.text(
                0.5, 0.775, "REFERENCE TWIN  •  PYTHON", ha="center", va="center",
                fontsize=8.8, fontweight="bold", color=ACCENT,
            )
        )
        add(
            overlay.text(
                0.5, 0.645, "CoopCity", ha="center", va="center",
                fontsize=38, fontweight="bold", color=TEXT,
            )
        )
        add(
            overlay.text(
                0.5, 0.545, "Cooperative city logistics", ha="center",
                va="center", fontsize=14.5, color="#cbd5e1",
            )
        )
        add(
            overlay.plot([0.30, 0.70], [0.475, 0.475], color=PANEL_EDGE, lw=1.3)[0]
        )
        add(
            overlay.text(
                0.5, 0.395,
                "3 trucks  •  3 factories  •  4 shops  •  one shared team reward",
                ha="center", va="center", fontsize=10.0, color=MUTED,
            )
        )
        add(
            overlay.text(
                0.5, 0.315,
                f"{self.trace.policy_label}  •  held-out seed {self.trace.seed}",
                ha="center", va="center", fontsize=10.3, color=GOLD,
            )
        )
        add(
            overlay.text(
                0.5, 0.255,
                "Deterministic evaluation episode  •  rendered from the Python env",
                ha="center", va="center", fontsize=8.8, color=FAINT,
            )
        )

    def set_intro_alpha(self, alpha: float) -> None:
        self.intro_ax.patch.set_alpha(alpha * 0.97)
        for artist in self.intro_artists:
            artist.set_alpha(alpha)
        self.intro_ax.set_visible(alpha > 0.001)

    # ------------------------------------------------------------ frame update
    def update(
        self,
        *,
        positions: np.ndarray,
        cargo: np.ndarray,
        demand: np.ndarray,
        step: int,
        total_return: float,
        events: Optional[list[dict]] = None,
        show_banner: bool = False,
    ) -> None:
        events = events or []
        capacity = self.trace.capacity

        # Shops: demand badges and pad state.
        for i in range(self.n_shops):
            remaining = int(demand[i])
            if remaining > 0:
                self.shop_pads[i].set_facecolor(SHOP)
                self.shop_pads[i].set_edgecolor(SHOP_EDGE)
                self.shop_labels[i].set_color("#e0f2fe")
                self.shop_badges[i].set_facecolor(BADGE)
                self.shop_badge_texts[i].set_text(str(remaining))
                self.shop_badge_texts[i].set_color("#1f2937")
                self.shop_badge_texts[i].set_fontsize(8.6)
            else:
                self.shop_pads[i].set_facecolor(SHOP_EMPTY)
                self.shop_pads[i].set_edgecolor(GREEN)
                self.shop_labels[i].set_color("#64748b")
                self.shop_badges[i].set_facecolor(GREEN)
                self.shop_badge_texts[i].set_text("✓")
                self.shop_badge_texts[i].set_color("#ffffff")
                self.shop_badge_texts[i].set_fontsize(7.8)

        # Event highlights + map callouts.
        for pool in (self.highlights, self.callouts):
            for artist in pool:
                if isinstance(artist, self.FancyBboxPatch):
                    artist.set_alpha(0.0)
                else:
                    artist.set_visible(False)
        for k, event in enumerate(events[:4]):
            r, c = event["cell"]
            if event["kind"] == "pickup":
                color, edge = GOLD, GOLD
            else:
                color, edge = GREEN, GREEN_LIGHT
            patch = self.highlights[k]
            patch.set_bounds(c - 0.43, r - 0.43, 0.86, 0.86)
            patch.set_facecolor(color)
            patch.set_edgecolor(edge)
            patch.set_alpha(0.22)

            _, _, callout = event_texts(event)
            text = self.callouts[k]
            text.set_position((c, r - 0.80))
            text.set_text(callout)
            text.set_color(GOLD if event["kind"] == "pickup" else GREEN_LIGHT)
            text.set_visible(True)

        # Trucks + cargo tiles.
        for i in range(self.n_agents):
            x, y = float(positions[i, 0]), float(positions[i, 1])
            self.truck_shadows[i].center = (x + 0.055, y + 0.06)
            self.truck_bodies[i].center = (x, y)
            self.truck_labels[i].set_position((x, y))
            carried = int(cargo[i])
            for k, tile in enumerate(self.cargo_tiles[i]):
                if k < carried:
                    tile.set_visible(True)
                    tile.set_xy((x - 0.165 + k * 0.18, y + 0.305))
                else:
                    tile.set_visible(False)

        # HUD texts.
        initial = max(self.initial_demand, 1)
        delivered = self.initial_demand - int(demand.sum())
        fraction = min(max(delivered / initial, 0.0), 1.0)
        self.step_text.set_text(f"Step {step} / {self.trace.max_steps}")
        self.delivered_text.set_text(
            f"Delivered {delivered} / {self.initial_demand} crates"
        )
        self.pct_text.set_text(f"{fraction:.0%}")
        self.progress_fill.set_width(0.89 * fraction)
        self.return_text.set_text(f"{total_return:+.2f}")

        # Completion banner.
        if show_banner:
            if self.trace.success:
                self.banner.set_text(
                    f"✓  All demand delivered in {step} steps  •  "
                    f"team return {total_return:+.2f}"
                )
            else:
                self.banner.set_text(
                    f"Episode ended at step {step}  •  {delivered} / "
                    f"{self.initial_demand} crates delivered"
                )
            self.banner.set_visible(True)
        else:
            self.banner.set_visible(False)

    def set_event_card(
        self, title: str, detail: str, tag: str, accent: Optional[str] = None
    ) -> None:
        self.event_title.set_text(title)
        self.event_title.set_color(accent or TEXT)
        self.event_detail.set_text(textwrap.shorten(detail, width=58, placeholder="…"))
        self.event_tag.set_text(tag)

    # ------------------------------------------------------------------ frames
    def render(self, out_dir: Path, make_gif: bool, poster_only: bool = False) -> None:
        trace = self.trace
        out_dir.mkdir(parents=True, exist_ok=True)
        mp4_path = out_dir / "python_twin_demo.mp4"
        poster_path = out_dir / "python_twin_demo_poster.png"
        gif_path = out_dir / "python_twin_demo.gif"

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None and not poster_only:
            raise RuntimeError("ffmpeg is required to encode the video")
        proc = None
        if not poster_only:
            cmd = [
                ffmpeg, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{self.WIDTH}x{self.HEIGHT}", "-pix_fmt", "rgb24",
                "-r", str(self.FPS), "-i", "-",
                "-an", "-c:v", "libx264", "-preset", "medium",
                "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(mp4_path),
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

        frame_count = 0
        poster_saved = False

        def emit(save_poster: bool = False) -> None:
            nonlocal frame_count, poster_saved
            self.fig.canvas.draw()
            buf = np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3]
            if buf.shape[0] != self.HEIGHT or buf.shape[1] != self.WIDTH:
                raise RuntimeError(f"unexpected canvas size {buf.shape}")
            if proc is not None and proc.stdin is not None:
                proc.stdin.write(np.ascontiguousarray(buf).tobytes())
            frame_count += 1
            if save_poster and not poster_saved:
                self.fig.savefig(poster_path, dpi=self.DPI, facecolor=BG)
                poster_saved = True

        # Pick a visually informative step for the poster (a delivery or pickup
        # in the middle of the episode).
        poster_step_idx = 0
        for idx, rec in enumerate(trace.steps):
            if rec.events and idx >= len(trace.steps) * 0.40:
                poster_step_idx = idx
                break

        # ---- Initial state + intro.
        self.update(
            positions=np.asarray(trace.init_pos, dtype=float),
            cargo=trace.init_cargo,
            demand=trace.init_demand,
            step=0,
            total_return=0.0,
        )
        self.set_event_card(
            "Episode started",
            "All trucks leave the depot for the nearest factories",
            "",
        )
        self.set_intro_alpha(1.0)

        intro_hold = 30
        intro_fade = 15
        if poster_only:
            # Skip the intro overlay and draw the poster frame directly.
            self.set_intro_alpha(0.0)
            rec = trace.steps[poster_step_idx]
            prev_return = (
                trace.steps[poster_step_idx - 1].total_return
                if poster_step_idx > 0
                else 0.0
            )
            for event in rec.events:
                title, detail, _ = event_texts(event)
                self.set_event_card(title, detail, "pickup" if event["kind"] == "pickup" else "delivery", GREEN_LIGHT if event["kind"] == "delivery" else GOLD)
            self.update(
                positions=rec.pos.astype(float),
                cargo=rec.cargo,
                demand=rec.demand,
                step=rec.step,
                total_return=rec.total_return,
                events=rec.events,
            )
            emit(save_poster=True)
            print(f"Saved poster to {poster_path}")
            return

        for f in range(intro_hold):
            emit()
        # Fade the overlay out over the initial state.
        for f in range(intro_fade):
            alpha = 1.0 - (f + 1) / intro_fade
            self.set_intro_alpha(max(alpha, 0.0))
            emit()
        self.set_intro_alpha(0.0)

        latest_title = "Episode started"
        latest_detail = "All trucks leave the depot for the nearest factories"
        latest_tag = ""

        total_steps = len(trace.steps)
        for idx, rec in enumerate(trace.steps):
            prev_return = trace.steps[idx - 1].total_return if idx > 0 else 0.0
            if rec.events:
                # Show the first event in the card; there is at most one per
                # step in the default layout, but handle multiple gracefully.
                title, detail, _ = event_texts(rec.events[0])
                tag = "pickup" if rec.events[0]["kind"] == "pickup" else "delivery"
                accent = GOLD if rec.events[0]["kind"] == "pickup" else GREEN_LIGHT
                latest_title, latest_detail, latest_tag = title, detail, tag
                self.set_event_card(title, detail, tag, accent)
            else:
                self.set_event_card(
                    latest_title, latest_detail, latest_tag,
                    GOLD if latest_tag == "pickup" else (GREEN_LIGHT if latest_tag == "delivery" else TEXT),
                )

            for f in range(self.STEP_FRAMES):
                u = (f + 1) / self.STEP_FRAMES
                eased = u * u * (3.0 - 2.0 * u)
                positions = rec.prev_pos + eased * (rec.pos - rec.prev_pos)
                if f == self.STEP_FRAMES - 1:
                    cargo = rec.cargo
                    demand = rec.demand
                    total_return = rec.total_return
                else:
                    cargo = rec.prev_cargo
                    demand = rec.prev_demand
                    total_return = prev_return
                is_last = (idx == total_steps - 1) and (f == self.STEP_FRAMES - 1)
                self.update(
                    positions=positions.astype(float),
                    cargo=cargo,
                    demand=demand,
                    step=rec.step,
                    total_return=total_return,
                    events=rec.events,
                    show_banner=is_last,
                )
                emit(save_poster=(idx == poster_step_idx and f == self.STEP_FRAMES - 1))

        # ---- Outro hold on the final frame.
        last = trace.steps[-1]
        outro_frames = self.FPS * 3
        for _ in range(outro_frames):
            emit()

        if proc is not None:
            if proc.stdin is not None:
                proc.stdin.close()
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg failed with exit code {rc}")

        print(
            f"Wrote {mp4_path} ({frame_count} frames, {frame_count / self.FPS:.1f}s)"
        )

        if make_gif and ffmpeg is not None:
            # 720 px wide, 15 fps GIF built from the encoded MP4 (drop the
            # first 1.3 s title fade-in and keep roughly the episode body).
            gif_cmd = [
                ffmpeg, "-y", "-loglevel", "error",
                "-ss", "1.2", "-i", str(mp4_path),
                "-vf",
                "fps=14,scale=720:-1:flags=lanczos,split[s0][s1];"
                "[s0]palettegen=max_colors=128:stats_mode=diff[p];"
                "[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                "-loop", "0", str(gif_path),
            ]
            subprocess.run(gif_cmd, check=True)
            size_mb = gif_path.stat().st_size / (1024 * 1024)
            print(f"Wrote {gif_path} ({size_mb:.1f} MB)")


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", choices=["auto", "mappo", "greedy"], default="auto")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument(
        "--checkpoint", default="runs/mappo_seed0/checkpoint.pt",
        help="MAPPO checkpoint used when --policy is mappo or auto finds it",
    )
    p.add_argument("--out-dir", default="docs/media")
    p.add_argument("--no-gif", action="store_true")
    p.add_argument("--poster-only", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    checkpoint = (ROOT / args.checkpoint).resolve()
    policy = args.policy
    if policy == "auto":
        policy = "mappo" if checkpoint.exists() else "greedy"

    trace = collect_trace(policy, args.seed, checkpoint)
    delivered = len(trace.steps)
    print(
        f"Episode seed {args.seed}: policy={policy}, steps={delivered}, "
        f"success={trace.success}, return={trace.final_return:+.2f}, "
        f"events={sum(len(s.events) for s in trace.steps)}"
    )
    renderer = DemoRenderer(trace)
    out_dir = (ROOT / args.out_dir).resolve()
    renderer.render(
        out_dir,
        make_gif=not args.no_gif,
        poster_only=args.poster_only,
    )


if __name__ == "__main__":
    main()
