# CoopCity: Cooperative Multi-Agent RL in a Unity City-Logistics Simulation

[![Tests](https://github.com/alijalali81/coopcity-marl/actions/workflows/tests.yml/badge.svg)](https://github.com/alijalali81/coopcity-marl/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776ab?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c?logo=pytorch&logoColor=white)
![Unity](https://img.shields.io/badge/Unity-2023.2-111111?logo=unity&logoColor=white)
![ML-Agents](https://img.shields.io/badge/ML--Agents-3.0.0-4b5563)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A research sandbox and portfolio project for **cooperative multi-agent
reinforcement learning (MARL)** in a game-like **city logistics / manufacturing
supply chain**. Trucks pick up crates at factories and deliver them to shops
across a small city grid; all trucks share a team reward, limited capacity and
narrow roads, so they must coordinate routes and deliveries.

The repository contains two implementations of the same task:

1. **Unity ML-Agents project** (`unity/CoopCity/`) — a 3D city built
   procedurally from primitives, C# truck agents, shared group rewards, HUD,
   standalone build path and ML-Agents PPO configuration. This is the
   game-development / agent-deployment side.
2. **Python digital twin** (`coopcity/`) — a fast, deterministic, unit-tested
   reimplementation of the exact observation, action, reward and episode
   contract, plus from-scratch PyTorch **MAPPO**, **IPPO**, **QMIX** and **VDN**
   trainers and reference baselines. This is the reproducible research side; it
   runs on a CPU laptop without Unity.

> **Project status.** The Python twin, tests, training and benchmarks are
> implemented and runnable. The Unity project source is complete but was
> authored without a local Unity installation; the first editor open (compile,
> build scene, manual play, short ML-Agents training run) is the next milestone.
> See [First Unity verification checklist](#first-unity-verification-checklist)
> and the honest [limitations](#limitations).

<p align="center">
  <img src="benchmarks/python_learning_curves.png" alt="Training and evaluation curves for MAPPO, IPPO, QMIX and VDN" width="900">
</p>

## Demo video: Python digital twin

<p align="center">
  <a href="docs/media/python_twin_demo.mp4"><img src="docs/media/python_twin_demo.gif" alt="Animated demo of the CoopCity Python digital twin: three trucks deliver eight crates to four shops" width="820"></a>
</p>

A 23-second, 720p / 30 fps animation of one full deterministic episode of the
Python twin: trained **MAPPO** (seed 0) serves held-out evaluation seed 1000,
delivering all 8 crates to the 4 shops in 57 steps for a team return of
`+12.69`. The HUD tracks delivered crates, shared team return, the latest
pickup/delivery event and per-shop demand badges. FFmpeg-compressed H.264 MP4
(~0.5 MB), GIF preview (~0.9 MB) and poster frame live in [`docs/media/`](docs/media/).

This is a rendering of the **Python reference twin**, not a capture of the
Unity scene (which still awaits its first editor verification). Re-render it
with `python3 scripts/make_python_demo.py` (Matplotlib → FFmpeg); see
[Quick start: Python twin](#quick-start-python-twin).

<p align="center">
  <img src="benchmarks/python_learning_curves.png" alt="Training and evaluation curves for MAPPO, IPPO, QMIX and VDN" width="900">
</p>

## Contents

- [Why this project](#why-this-project)
- [Demo video: Python digital twin](#demo-video-python-digital-twin)
- [What is in the box](#what-is-in-the-box)
- [Repository layout](#repository-layout)
- [Quick start: Python twin](#quick-start-python-twin)
- [Quick start: Unity project](#quick-start-unity-project)
- [The CoopCity task](#the-coopcity-task)
- [Algorithms and baselines](#algorithms-and-baselines)
- [Benchmark protocol and results](#benchmark-protocol-and-results)
- [Unity ML-Agents training](#unity-ml-agents-training)
- [First Unity verification checklist](#first-unity-verification-checklist)
- [Parity between Unity and Python](#parity-between-unity-and-python)
- [Tests](#tests)
- [Research notes and references](#research-notes-and-references)
- [Limitations and future work](#limitations-and-future-work)
- [Portfolio / resume notes](#portfolio--resume-notes)

## Why this project

Most cooperative MARL benchmarks are 2D grids, robotics simulators or abstract
games. Most visually rich Unity city sims are single-agent. CoopCity sits in the
gap:

- **Game development:** a small city built in Unity from procedural primitives,
  editor tooling to generate the scene, ML-Agents integration, a HUD for manual
  play, and a standalone build path for `mlagents-learn --env`.
- **Genuine cooperation:** shared team reward, capacity constraints, multiple
  demand sites, contention for one-cell roads, and stochastic shop demand.
- **Research discipline:** an explicit observation/action/reward contract,
  deterministic seeding, a fast reference twin, baselines (random, greedy and a
  centralised reservation heuristic), held-out deterministic evaluation,
  committed 10-seed results with t and bootstrap confidence intervals, IQM,
  performance profiles and tests.
- **Extensible design:** discrete actions support both PPO variants and
  value-factorisation baselines (QMIX/VDN); heterogeneous factories/trucks,
  warehouses, continuous steering and visual sensors are on the roadmap.

Further reading: [`docs/research.md`](docs/research.md) (landscape and idea
exploration), [`docs/design.md`](docs/design.md) (exact specification and
parity contract), [`docs/roadmap.md`](docs/roadmap.md) (milestones and resume
talking points).

## What is in the box

**Unity project (`unity/CoopCity/`)**

- `CityConfig` / `CityGrid`: serialized hyperparameters and 12×12 map parsing.
- `DeliveryAgent`: ML-Agents `Agent` with 35-float vector observations, 6
  discrete actions, heuristic manual-play policy, cargo visuals and reward
  computation.
- `CityEnvController`: demand sampling, step counter, `SimpleMultiAgentGroup`
  shared rewards, completion bonus and episode resets.
- `CoopCityHUD`: on-screen episode/step/demand/reward overlay.
- `CoopCitySceneBuilder`: editor menu `CoopCity > Build Demo Scene` that
  creates the entire scene, materials, camera, light, HUD and trucks at once;
  plus `CoopCity > Build Standalone Player`.
- `config/coopcity_ppo.yaml`: ML-Agents PPO configuration for behavior
  `CoopCityTruck`.

**Python digital twin (`coopcity/`)**

- `CoopCityEnv`: pure-NumPy batched environment with seeded resets, ASCII
  renderer, exact parity with the Unity specification and read-only coordination
  telemetry (deliveries per truck, blocked moves, invalid actions, redundant
  shop visits). Also exposes lattice-map city presets (`small`, `default`,
  `large`, `xlarge`) and an observation-only context-feature ablation for
  scaling and shaping studies.
- `baselines.py`: random policy, nearest-target greedy heuristic, and a
  centralised reservation-aware greedy planner.
- `mappo.py`: compact PyTorch MAPPO/IPPO with categorical actors, centralised
  or local critics, GAE, PPO clipping, entropy bonus, checkpointing.
- `happo.py`: compact PyTorch HAPPO (Heterogeneous-Agent PPO) with per-agent
  actors, a global state-value critic, sequential multi-agent PPO updates and
  checkpointing.
- `qmix.py`: compact PyTorch QMIX/VDN with per-agent Q-networks, monotonic
  hyper-network mixer (or additive VDN mixer), replay buffer, double-Q targets
  and target networks.
- `masking.py`: read-only legality masks for the 6-action space
  (`action_mask`, `masked_actions`, `mask_diagnostics`, `masked_policy`). The
  conservative product-set mask guarantees zero blocked/invalid penalties when
  every truck samples a legal action.
- `train.py`: training and evaluation loop for MAPPO, IPPO, QMIX and VDN with
  deterministic held-out evaluation, logging, checkpoints and learning curves;
  `--mask-actions` enables masked training for PPO and QMIX/VDN.
- `diagnostics.py`: read-only coordination diagnostics 2.0 — congestion
  heatmaps, deadlock/stall detection, per-shop service times, hoarding and
  delivery Gini, plus per-step telemetry export.
- `stats.py`: dependency-free robust evaluation statistics — interquartile mean
  (IQM), percentile bootstrap CIs, probability of improvement, pairwise
  bootstrap differences, single-task performance profiles and
  steps-to-threshold sample efficiency.
- `scripts/run_benchmarks.py`: evaluates baselines and trained checkpoints,
  writes JSON/markdown/plots, including coordination metrics, 95% t and
  bootstrap CIs, per-seed distributions and compute-matched comparisons.
- `scripts/run_sweeps.py`: resumable parallel runner and evaluator for the
  shaping, capacity/demand and grid/agent scaling suites; writes
  `benchmarks/SWEEPS.md`, `benchmarks/sweep_results.json` and
  `benchmarks/python_sweeps.png`.
- `scripts/run_masking.py`: trains masked variants (9 runs) and compares
  unmasked vs test-time mask vs masked training plus masked/unmasked
  baselines; writes `benchmarks/MASKING.md`, `benchmarks/masking_results.json`
  and `benchmarks/python_masking.png`.
- `scripts/analyze_runs.py`: evaluates trained runs and baselines with
  diagnostics 2.0 and writes `benchmarks/DIAGNOSTICS.md`,
  `benchmarks/diagnostics.json` and `benchmarks/python_diagnostics.png`;
  `--telemetry-dir DIR` exports per-episode per-step JSON telemetry.
- `scripts/run_m4_lite.py`: resumable runner and reporter for the M4-lite
  heterogeneous-fleet and dynamic-demand study; writes
  `benchmarks/M4_LITE.md`, `benchmarks/m4_results.json` and
  `benchmarks/python_m4.png`.
- `scripts/run_happo.py`: resumable runner (12 HAPPO runs) and reporter for
  the M5 HAPPO study against MAPPO/IPPO/QMIX and baselines; writes
  `benchmarks/HAPPO.md`, `benchmarks/happo_results.json` and
  `benchmarks/python_happo.png`.
- `tests/`: unit tests (environment, city presets and context ablation,
  MAPPO/IPPO, HAPPO, QMIX/VDN, action masking and the legality study,
  coordination diagnostics, M4-lite heterogeneous fleets/dynamic demand,
  statistics, benchmark and sweep reporting, Python↔Unity spec parity).

**Committed research artifacts**

- `benchmarks/RESULTS.md`, `benchmarks/python_results.json`,
  `benchmarks/python_learning_curves.png`, `benchmarks/python_eval_summary.png`,
  `benchmarks/python_coordination.png`, `benchmarks/python_reliability.png`.
- `benchmarks/SWEEPS.md`, `benchmarks/sweep_results.json`,
  `benchmarks/python_sweeps.png` — staged shaping, capacity/demand and
  grid/agent scaling sweeps.
- `benchmarks/MASKING.md`, `benchmarks/masking_results.json`,
  `benchmarks/python_masking.png` — action-masking / legality study.
- `benchmarks/DIAGNOSTICS.md`, `benchmarks/diagnostics.json`,
  `benchmarks/python_diagnostics.png` — coordination diagnostics 2.0
  (deadlocks, congestion, per-shop service time, hoarding, Gini, telemetry).
- `benchmarks/M4_LITE.md`, `benchmarks/m4_results.json`,
  `benchmarks/python_m4.png` — M4-lite heterogeneous fleet and dynamic demand
  study.
- `benchmarks/HAPPO.md`, `benchmarks/happo_results.json`,
  `benchmarks/python_happo.png` — M5 HAPPO study on homogeneous and
  heterogeneous tasks.

## Repository layout

```text
.
├── README.md
├── requirements.txt
├── LICENSE
├── coopcity/                      # Python digital twin
│   ├── __init__.py
│   ├── env.py                     # CoopCityEnv, CityConfig, presets, rewards
│   ├── baselines.py               # random, greedy and reservation-greedy policies
│   ├── mappo.py                   # MAPPO/IPPO implementation
│   ├── qmix.py                    # QMIX/VDN implementation
│   ├── stats.py                   # IQM, bootstrap CIs, profiles, thresholds
│   └── train.py                   # training + evaluation CLI
├── scripts/
│   ├── run_benchmarks.py          # evaluate baselines/checkpoints, write results
│   ├── run_sweeps.py              # train/evaluate shaping, capacity, scaling sweeps
│   ├── run_all.sh                 # train all runs + rebuild benchmarks
│   └── make_python_demo.py        # render demo MP4/GIF/poster (Matplotlib+ffmpeg)
├── tests/
│   ├── test_env.py                # environment, rewards, collisions, baselines
│   ├── test_mappo.py              # GAE, MAPPO/IPPO, checkpoint, training smoke
│   ├── test_qmix.py               # QMIX/VDN mixer, buffer, update, trainer smoke
│   ├── test_stats.py              # IQM, bootstrap CIs, profiles, thresholds
│   ├── test_benchmarks.py         # reporting: reliability, compute, markdown
│   ├── test_sweeps.py             # presets, context ablation, sweep reporting
│   └── test_parity.py             # Unity C# constants/config vs Python twin
├── config/
│   └── coopcity_ppo.yaml          # Unity ML-Agents PPO config
├── benchmarks/                    # committed results, JSON and plots
├── docs/
│   ├── research.md                # related work, idea options, research questions
│   ├── design.md                  # exact environment/unity/python spec & parity
│   ├── roadmap.md                 # milestones and resume framing
│   └── media/                     # demo video, GIF preview and poster PNG
└── unity/
    └── CoopCity/
        ├── Assets/Scripts/        # C# runtime scripts
        ├── Assets/Editor/         # procedural scene builder
        ├── Packages/manifest.json # ML-Agents 3.0.0 + Unity modules
        └── ProjectSettings/ProjectVersion.txt
```

`runs/` (training outputs) and Unity `Library/`, `Builds/`, `Temp/` are
git-ignored.

## Quick start: Python twin

Tested with Python 3.12, NumPy 1.26, PyTorch 2.11 and Matplotlib 3.10 on macOS
CPU. A CUDA or Apple MPS device is optional; the benchmark runs on CPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt

# Run the test suite (101 tests, ~8 s on CPU).
python3 -m unittest discover -s tests -v

# Evaluate the random, greedy and reservation-greedy baselines.
python3 - <<'PY'
from coopcity import (
    make_env, greedy_action, random_action, reservation_greedy_action,
)
from coopcity.train import evaluate_policy
import numpy as np
env = make_env(seed=0)
rng = np.random.default_rng(0)
print("greedy", evaluate_policy(greedy_action, env, 20, 1000))
print("reservation", evaluate_policy(reservation_greedy_action, env, 20, 1000))
print("random", evaluate_policy(lambda e: random_action(e, rng), env, 20, 1000))
PY

# Train one MAPPO run (1500 updates ~ 3-4 min CPU; writes runs/mappo_seed0/).
python3 -m coopcity.train --algo mappo --updates 1500 --seed 0 \
  --save-dir runs/mappo_seed0

# Train one QMIX run with the same 384k environment-step budget.
python3 -m coopcity.train --algo qmix --updates 1500 --seed 0 \
  --save-dir runs/qmix_seed0

# Train one HAPPO run (per-agent actors, sequential multi-agent updates).
python3 -m coopcity.train --algo happo --updates 1500 --seed 0 \
  --save-dir runs/happo_seed0

# Train all benchmark runs and rebuild benchmarks/ (serial, longer).
bash scripts/run_all.sh

# Train sweep conditions (resumable; 8 parallel jobs) and rebuild sweep report.
python3 scripts/run_sweeps.py run --suite all --jobs 8
python3 scripts/run_sweeps.py report

# Train masked variants (resumable; 8 parallel jobs) and rebuild masking report.
python3 scripts/run_masking.py run --jobs 8
python3 scripts/run_masking.py report

# Train M4-lite heterogeneous/dynamic variants (resumable; 6 parallel jobs;
# reuses the main default checkpoints) and rebuild the M4-lite report.
python3 scripts/run_m4_lite.py run --jobs 6
python3 scripts/run_m4_lite.py report

# Train HAPPO on the four M4-lite conditions (resumable; 12 jobs) and rebuild
# the M5 HAPPO comparison report (reuses MAPPO/IPPO/QMIX checkpoints).
python3 scripts/run_happo.py run --jobs 6
python3 scripts/run_happo.py report

# Coordination diagnostics 2.0 over the 10-seed runs and baselines; optionally
# export per-episode per-step telemetry JSON.
python3 scripts/analyze_runs.py --algos mappo ippo qmix vdn \
  --seeds 0 1 2 3 4 5 6 7 8 9 --eval-episodes 50 --deadlock-window 20 \
  --telemetry-dir runs/telemetry

# Render the demo video/GIF/poster into docs/media/ (needs ffmpeg; ~30 s).
# Uses runs/mappo_seed0/checkpoint.pt when present, else the greedy rule.
python3 scripts/make_python_demo.py

# Without a trained checkpoint, e.g. the greedy baseline on seed 1004:
python3 scripts/make_python_demo.py --policy greedy --seed 1004 \
  --out-dir docs/media_greedy --no-gif
```

A single training run writes `checkpoint.pt`, `metrics.json` and
`learning_curve.png` to `--save-dir`. `--no-plot` skips the plot.
`make_python_demo.py` writes `python_twin_demo.mp4`, `python_twin_demo.gif`
(unless `--no-gif`) and `python_twin_demo_poster.png`; `--poster-only` skips
encoding the video.

### Research knobs: presets, shaping and context ablation

The default benchmark configuration is unchanged, but `coopcity.train` accepts
knobs used by the sweep studies:

| Knob | Values | Effect |
|---|---|---|
| `--preset` | `small`, `default`, `large`, `xlarge` | lattice city size, agents, factories, shops and step limit; observations resize automatically |
| `--shaping-coef` / `--no-shaping` | `0.0`, `0.01`, `0.03`, `0.05` | target-set distance shaping weight |
| `--no-context-features` | flag | zero observation indices 3–8 (four context flags + nearest-target offset) without changing dynamics or reward |
| `--capacity` | `1`, `2`, `3` | homogeneous truck capacity |
| `--shop-demand-min` / `--shop-demand-max` | `1`–`2`, `1`–`3`, `1`–`5` | per-shop demand range |
| `--agent-capacities` | e.g. `1,2,3` | per-agent capacities (empty = homogeneous `--capacity`); adds fleet observation features |
| `--agent-speeds` | e.g. `2,1,1` | per-agent cells moved per move action (empty = all 1); adds fleet observation features |
| `--demand-arrival-interval` / `--demand-arrival-waves` | e.g. `30` / `2` | step interval and number of extra demand waves (0 waves = static) |
| `--demand-arrival-min` / `--demand-arrival-max` | e.g. `1` / `2` | crates added per dynamic-demand wave |

| Preset | Grid | Agents | Factories | Shops | Max steps |
|---|---:|---:|---:|---:|---:|
| `small` | 9x9 | 2 | 2 | 2 | 100 |
| `default` | 12x12 | 3 | 3 | 4 | 120 |
| `large` | 15x15 | 4 | 4 | 5 | 180 |
| `xlarge` | 18x18 | 5 | 5 | 6 | 240 |

See [`docs/design.md`](docs/design.md#city-presets-and-sweep-knobs) for the
exact preset layouts and sweep protocol.

## Quick start: Unity project

**Requirements**

- Unity **2023.2** (ML-Agents 3.0.0 requires Unity 2023.2 or newer; the
  project header names the toolkit's verified editor, `2023.2.13f1`). Unity 6
  LTS should upgrade the project cleanly but is not the version ML-Agents 3.0.0
  was tested against. Use the **Built-in Render Pipeline**; the scene builder
  uses the `Standard` shader.
- ML-Agents package **`com.unity.ml-agents` 3.0.0**, already listed in
  `unity/CoopCity/Packages/manifest.json` (it pulls in `com.unity.sentis`
  2.1.0 automatically). Unity resolves both on first open.
- To train: the matching Python trainer, **`mlagents==1.1.0`** (pulls in
  `mlagents-envs==1.1.0`). It requires **Python 3.10** (3.10.1–3.10.12), so keep
  it in a separate environment from the Python 3.12 twin:
  `python3.10 -m venv .venv-unity && source .venv-unity/bin/activate && pip install mlagents==1.1.0`.

**Open and play**

1. In Unity Hub, add/open `unity/CoopCity` with Unity 2023.2 and wait for
   package resolution and script compilation.
2. Run the menu **`CoopCity > Build Demo Scene`**. This creates
   `Assets/Scenes/CoopCity.unity` and generated materials under
   `Assets/Materials/`.
3. Press **Play**. With no trained model the trucks use `DeliveryAgent.Heuristic`
   (nearest-factory/shop greedy). If they do not move, select `Truck_0..2` and
   set **Behavior Type** to `Heuristic Only` in the Inspector.
4. The HUD shows episode, step, remaining demand and accumulated team reward.

**Train with ML-Agents**

From the repository root, in the ML-Agents Python environment:

```bash
mlagents-learn config/coopcity_ppo.yaml --run-id=coopcity-ppo
```

Then press Play in the Unity editor. TensorBoard logs are written to
`results/coopcity-ppo/`; run `tensorboard --logdir results` to monitor them.

To train against a standalone player instead of the editor:

1. In Unity run **`CoopCity > Build Standalone Player`**; the macOS build is
   `unity/CoopCity/Builds/CoopCity.app`.
2. Run:

```bash
mlagents-learn config/coopcity_ppo.yaml --run-id=coopcity-ppo \
  --env=unity/CoopCity/Builds/CoopCity
```

See [Unity ML-Agents training](#unity-ml-agents-training) for what to expect.

## The CoopCity task

### City and entities

```text
############
#..........#
#.##.##.##.#
#.##.##.##.#
#..........#
#.##.##.##.#
#.##.##.##.#
#..........#
#.##.##.##.#
#.##.##.##.#
#..........#
############
```

- `#` building block, `.` road.
- 3 factories at `(1,4)`, `(1,7)`, `(4,1)` with unlimited supply.
- 4 shops at `(10,4)`, `(10,7)`, `(7,10)`, `(4,10)`; each gets random demand
  `1..3` every episode.
- 3 trucks starting at `(1,1)`, `(1,10)`, `(10,1)`, capacity 2.
- 120 environment steps per episode; all demand starts at 6–12 crates.

### Actions (6 discrete)

`0 stay`, `1 north`, `2 south`, `3 west`, `4 east`, `5 interact`.

Move actions step one cell if walkable and unoccupied. `interact` loads one
crate on a factory or delivers `min(cargo, demand)` crates on a shop; invalid
uses are penalised. Every move is checked against all trucks' current cells, so
two trucks never share a cell. Python resolves moves one at a time in a seeded
random order; Unity resolves agents sequentially in execution order (documented
parity difference).

### Observations (35 floats per truck)

| Index | Feature |
|---|---|
| 0–2 | own row/11, col/11, cargo/capacity |
| 3–6 | at_factory, at_shop, can_pickup, can_deliver |
| 7–8 | nearest-target offset `(dr/11, dc/11)` |
| 9–14 | factory offsets (3 × dr,dc) |
| 15–26 | shop offsets + demand/3 (4 × dr,dc,demand) |
| 27–32 | teammate offsets + cargo/capacity (2 × dr,dc,cargo) |
| 33–34 | step/120, remaining_demand/initial_demand |

Global state for centralised critics: concatenate all 3 observations (105) +
4 normalized shop demands + step fraction = **110 floats**.

### Reward (shared team reward)

| Event | Value |
|---|---:|
| Deliver one crate | `+1.0` |
| Pick up one crate | `+0.1` |
| Each step (time cost) | `−0.005 × 3 = −0.015` |
| Invalid interact or blocked move | `−0.02` |
| Distance shaping | `0.03 × (old − new nearest-target-set distance)` per agent |
| All demand delivered | `+2.0` completion bonus |

The shaping target set is all factories while empty, or all shops with positive
demand while carrying; distance is Manhattan to the nearest cell in that set.
The set is captured before the action so pickups and deliveries do not create a
spurious jump. Full specification and rationale:
[`docs/design.md`](docs/design.md).

## Algorithms and baselines

### Random and greedy baselines

- **Random:** uniform over the 6 actions. Useful floor: it occasionally picks
  up or delivers by chance.
- **Greedy heuristic:** if empty, head to the nearest factory; if carrying,
  head to the nearest demanding shop; interact when on target; move one
  Manhattan step at a time and try the other axis if blocked. It has no
  reservation system and no global assignment, so trucks can deadlock head-on.
  This is the same rule as `DeliveryAgent.Heuristic` for manual play in Unity.
- **Reservation greedy (centralised, not learned):** a stronger hand-coded
  planner that
  1. reserves shop demand for loaded trucks closest-first (trucks already on a
     demanding shop claim it first) and reserves distinct factories for empty
     trucks;
  2. plans moves in priority order (loaded first, then closer to target, then
     lower index), never entering a cell occupied at the start of the step or
     claimed by a higher-priority mover; and
  3. makes a lower-priority truck that blocks a higher-priority route step
     aside to a free neighbour, cascading the obligation down a blocked
     corridor.

  It sees global state and is Python-twin-only. It delivers 100% of demand with
  0 blocked moves across all 50 evaluation seeds (see results below), making it
  a demanding classical baseline for learned decentralised policies.

### MAPPO (Multi-Agent PPO)

- Per-agent categorical actors `35 → 128 → 128 → 6` (tanh, orthogonal init).
  Optional `--share-actor` uses one actor for all trucks.
- One **centralised critic** `V(s)`: `110 → 128 → 128 → 1`, shared by all
  agents, used only during training.
- **GAE** per agent: `δ_t = r_t + γ(1−d_t)V(s_{t+1}) − V(s_t)`,
  `A_t = δ_t + γλ(1−d_t)A_{t+1}`; advantages normalised over the rollout.
- **Clipped PPO objective** with entropy bonus; value loss with `vf_coef=0.5`;
  gradient norm clipping.
- Defaults: `lr=3e-4`, `γ=0.99`, `λ=0.95`, clip `0.2`, entropy `0.01`, 4 PPO
  epochs, minibatch 256, rollout 256 steps.

### IPPO (Independent PPO)

Same PPO/GAE machinery with **local critics** (one per agent on its 35-float
observation), per-agent actors and no global state. It isolates the value of
centralised training.

### QMIX and VDN (value factorisation)

- Per-agent Q-networks `35 → 128 → 128 → 6` over local observations (ReLU,
  orthogonal init).
- **QMIX:** a monotonic hyper-network mixer conditioned on the global state
  (110-dim) combines per-agent Q-values into `Q_tot`. Mixing weights are
  positive and normalised by softmax (over agents, then over mixer units), so
  `∂Q_tot/∂Q_i ≥ 0` and `Q_tot` stays at the scale of agent utilities instead
  of diverging through multiplicative weight growth.
- **VDN:** the same agents with an additive mixer `Q_tot = Σ_i Q_i`.
- Off-policy training: circular replay buffer (50k transitions), batch 64,
  double-Q targets (online agents select next actions, target networks
  evaluate), target networks synced every 200 gradient steps, linear
  ε-greedy annealed from 1.0 to 0.05 over the first 50,000 environment steps,
  one gradient step every 4 environment steps after a 2,000-step warmup.
  QMIX uses a 64-unit mixer.
- Defaults: Adam `lr=1e-4` for both value-based methods (the learning rate is
  registered in each checkpoint's `config`).

### Why PPO first, then QMIX/VDN?

The task is discrete, cooperative and CPU-friendly, and MAPPO/IPPO have clean,
reproducible implementations with few moving parts. They also expose the central
research question directly: does a global-state critic help when the reward is
shared and coordination matters? QMIX/VDN add the value-factorisation view:
does a monotonic mixer beat a linear sum when agents share a reward and must
coordinate? Unity ML-Agents ships PPO and MA-POCA, giving a natural bridge on
the Unity side. HAPPO for heterogeneous fleets and MADDPG/MATD3 for continuous
steering remain planned in [`docs/roadmap.md`](docs/roadmap.md).

### Design note: fixing the "stay still" local optimum

An earlier 29-float observation with weaker shaping (`0.01`) and pickup reward
`0.02` collapsed to staying: random wandering had about the same expected
shaping as idling and paid invalid-action penalties. Adding the four context
flags, the nearest-target offset, pickup reward `0.1` and target-set shaping
`0.03` made the task reliably learnable with the same MLP size. That diagnostic
story and the exact before/after are documented in [`docs/design.md`](docs/design.md).

## Benchmark protocol and results

All reported numbers evaluate the **final checkpoint deterministically**
(argmax actions) on **50 held-out reset seeds** `1000..1049` in the Python
digital twin.

- Algorithms: MAPPO and IPPO (on-policy PPO) plus QMIX and VDN (off-policy
  value factorisation with a replay buffer and target networks).
- Seeds: `0..9` (10 seeds); 1,500 outer updates × 256 rollout steps =
  **384,000 environment steps per seed** (3.84M across all seeds; each
  environment step includes 3 agent actions). PPO takes one update per outer
  step; QMIX/VDN take up to 64 gradient steps per outer step after warmup.
  Hidden size 128, CPU.
- Monitoring during training used `--eval-every 100 --eval-episodes 20`; final
  benchmark re-evaluation uses 50 episodes.
- Baselines: random, greedy and reservation greedy evaluated on the same 50
  reset seeds.
- Std for learned policies is across the 10 training seeds; std for baselines
  is across the 50 evaluation episodes. The report gives two-sided Student-t
  intervals plus percentile bootstrap 95% CIs (10,000 resamples), IQM,
  median/IQR, min–max, pairwise seed-level comparisons, single-task performance
  profiles and a compute-matched comparison; all tables are in
  [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).
- Checkpoints, logs and `runs/` are git-ignored (training is CPU-only and
  deterministic per seed). Re-run `bash scripts/run_all.sh` to regenerate the
  checkpoints and rebuild the committed files under `benchmarks/`.

| Policy | Eval return | Demand delivered | Success rate | Mean steps |
|---|---:|---:|---:|---:|
| Random policy | −4.67 ± 0.74 | 1.6% ± 5.1% | 0.0% ± 0.0% | 120.0 ± 0.0 |
| Greedy heuristic (not learned) | 10.58 ± 2.86 | 85.7% ± 16.3% | 46.0% ± 49.8% | 98.9 ± 28.5 |
| Reservation greedy (not learned, centralised) | 14.03 ± 2.19 | 100.0% ± 0.0% | 100.0% ± 0.0% | 57.7 ± 13.2 |
| MAPPO (learned, 10 seeds) | 11.97 ± 1.94 | 97.9% ± 5.5% | 92.4% ± 18.4% | 54.1 ± 16.0 |
| IPPO (learned, 10 seeds) | 11.74 ± 1.38 | 97.0% ± 5.2% | 93.8% ± 13.7% | 68.5 ± 22.1 |
| **QMIX** (learned, 10 seeds) | **13.06 ± 0.24** | **99.8% ± 0.4%** | **99.2% ± 1.8%** | **45.9 ± 4.3** |
| VDN (learned, 10 seeds) | 12.58 ± 0.43 | 99.6% ± 0.5% | 97.4% ± 3.7% | 50.7 ± 4.3 |

Return 95% Student-t confidence intervals: MAPPO `[10.51, 13.44]`, IPPO
`[10.70, 12.78]`, QMIX `[12.87, 13.24]`, VDN `[12.25, 12.91]`, reservation
greedy `[13.40, 14.66]`, greedy `[9.76, 11.40]`, random `[−4.88, −4.45]`.
Robust summaries tell a clearer story than the raw mean: IQM (with 95%
bootstrap CI) is QMIX `13.09 [13.04, 13.21]`, VDN `12.75 [12.15, 12.90]`,
MAPPO `12.64 [12.18, 12.84]`, IPPO `12.18 [10.84, 12.81]`, reservation greedy
`14.00 [13.31, 14.72]`, greedy `11.40 [10.18, 11.98]`.

**Reading the results**

- **QMIX is the strongest learned policy across 10 seeds.** It has the highest
  mean return (`13.06`) and IQM (`13.09`), 99.2% success, and the shortest
  episodes (`45.9` steps). Its pairwise bootstrap difference vs MAPPO is
  `+1.08` mean (`95% CI [0.28, 2.45]`; `P(QMIX > MAPPO) = 0.93`) and `+0.44`
  IQM (`[0.23, 0.93]`); vs IPPO it is `+1.32` mean (`[0.56, 2.27]`,
  `P(QMIX > IPPO) = 0.95`) and `+0.91` IQM (`[0.27, 2.25]`). It also beats VDN
  by `+0.48` mean (`[0.18, 0.79]`) and `+0.34` IQM (`[0.17, 0.94]`). Per-seed
  QMIX returns are `13.03, 13.07, 13.12, 12.38, 13.13, 13.08, 13.34, 13.28,
  13.08, 13.05`: all ten seeds reach at least 12.38 with success ≥94%.
- **The centralised critic does not separate MAPPO from IPPO at 10 seeds.**
  MAPPO's mean (`11.97 ± 1.94`) is dragged down by one seed (`seed 8`: return
  `6.21`, 38% success); its median and IQM are `12.64`. IPPO (`11.74 ± 1.38`)
  has two weaker seeds (`seed 1`: `8.35`, 54% success; `seed 5`: `10.50`, 90%)
  and a median of `12.35` (IQM `12.18`). The pairwise difference is `+0.23`
  mean (`95% CI [−1.35, +1.56]`, `P(MAPPO > IPPO) = 0.61`) and `+0.47` IQM
  (`[−0.41, +1.76]`). Both still beat random and the plain greedy heuristic on
  mean return and success (`92.4%` and `93.8%` vs `46.0%`), but seed
  sensitivity is the dominant remaining failure mode for PPO here.
- **Reservation greedy still wins on return and completion.** The centralised
  planner delivers 100% of demand with 100% success on all 50 evaluation seeds
  (return `14.03`, IQM `14.00`), above QMIX's return CI `[12.87, 13.24]`.
  QMIX is faster per episode (`45.9` vs `57.7` steps) and uses per-agent
  decentralised actors, while reservation greedy uses hand-coded global state
  and reservations. On a small, static, fully observed grid, strong classical
  planning is still a hard baseline.
- **Value factorisation is much cheaper in environment steps, not wall-clock.**
  All policies train for 384,000 environment steps per seed, but QMIX reaches
  eval return ≥12 in a median 179.2k steps (10/10 seeds) vs MAPPO 281.6k
  (9/10), VDN 256.0k (8/10) and IPPO 307.2k (6/10). QMIX also has the best mean
  evaluation return over training (`9.53` vs `6.98` for VDN and `4.45`/`4.50`
  for PPO). That sample efficiency costs wall-clock: QMIX takes `739.7 ± 266.7`
  s per seed (median `731.4`) vs `259.0 ± 22.3` s for MAPPO and `267.5 ± 58.6`
  s for IPPO, with VDN noisy (`519.1 ± 236.9`, median `337.4`). QMIX uses
  95,500 recorded gradient steps per seed vs 24,000 derived optimizer steps for
  MAPPO and 36,000 for IPPO.
- **VDN is solid but below QMIX.** Mean `12.58 ± 0.43`, IQM `12.75`, 97.4%
  success; three seeds (5, 7, 9) have returns `11.95`, `11.79` and `12.13`
  with 90–94% success. Its pairwise difference vs MAPPO is not resolved
  (`MAPPO − VDN`: `−0.61` mean, `95% CI [−2.03, +0.27]`, `P(MAPPO > VDN) = 0.42`).
- **Coordination costs** (per episode, held-out evaluation): the hand-coded
  policies make fewer blocked moves (reservation greedy `0.00`, greedy `0.80`)
  than the learned policies (QMIX `4.10`, VDN `11.97`, IPPO `13.24`, MAPPO
  `18.45` — the last inflated by MAPPO's failing seed 8). QMIX and VDN produce
  much more balanced delivery across trucks (delivery imbalance `2.37` and
  `1.93` crates) than MAPPO (`4.02`) or IPPO (`5.71`), close to reservation
  greedy (`0.88`), but spend `0.74` and `2.96` invalid interactions and `4.30`
  and `3.88` redundant shop visits per episode. MAPPO and IPPO make no invalid
  interactions, and QMIX has the lowest blocked-move count among learned
  policies.
- **Reliability reporting.** The 10-seed results also include bootstrap CIs,
  IQM, per-seed distributions, a performance profile and a compute-matched
  table in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md). With 10 seeds the
  bootstrap intervals are still approximate, and a single poor seed remains
  visible in the PPO spread; the strong QMIX-vs-PPO contrast is specific to
  this map and reward design.

![Learning curves](benchmarks/python_learning_curves.png)

![Evaluation summary](benchmarks/python_eval_summary.png)

![Coordination metrics](benchmarks/python_coordination.png)

![Reliability and bootstrap statistics](benchmarks/python_reliability.png)

Full per-seed numbers and JSON: [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md),
[`benchmarks/python_results.json`](benchmarks/python_results.json).

### Environment sweeps: shaping, capacity/demand and scaling

`scripts/run_sweeps.py` re-runs the main protocol (1,500 updates × 256 rollout
steps, 50 held-out episodes) over 19 conditions (112 trained seed-condition
jobs plus 25 reused main-benchmark default checkpoints), using 5 seeds for
shaping and 3 seeds for capacity/demand and scaling. Full tables, per-seed JSON
and protocol notes are in [`benchmarks/SWEEPS.md`](benchmarks/SWEEPS.md) and
[`benchmarks/sweep_results.json`](benchmarks/sweep_results.json). (With 3 seeds
the IQM is undefined and shown as `-`; in JSON it is `null`.)

![Environment sweeps](benchmarks/python_sweeps.png)

- **Context features are essential.** At shaping `0.03`, MAPPO scores
  `12.64 ± 0.21` (99.6% success) with the four context flags and two
  nearest-target offsets, but `−2.89 ± 1.56` (0% success, every episode times
  out) when observation indices 3–8 are zeroed; at `0.01` the no-context run is
  also stuck (`−1.21`, 0% success). Without them PPO collapses back to staying.
- **Shaping strength.** Zero shaping leaves PPO weak (`2.46`/`2.31` returns,
  33.2%/30.8% success for MAPPO/IPPO). `0.03` is the best success-first setting
  (MAPPO 99.6%, IPPO 90.8%); `0.05` yields higher returns (`14.16`/`13.97`)
  but returns include the larger shaping term and success slips to 95.2%/92.0%.
  Because returns are not comparable across shaping coefficients, the sweep is
  also reported on success, delivered fraction and steps.
- **Capacity/demand.** Capacity 2 is the best default at demand `1–3` (MAPPO
  99.3%, IPPO 84.7% success). Capacity 1 collapses under demand `1–5` (IPPO 0%,
  MAPPO 35.3% success); capacity 3 rescues demand `1–5` (MAPPO 78.0%, IPPO
  58.0%) but is less sample-efficient at lower demand (MAPPO `10.34 ± 3.23` at
  capacity 3 vs `12.70 ± 0.25` at capacity 2, demand `1–3`). Both hand-coded
  baselines deliver after a single pickup, so their behaviour is identical
  across capacities; reservation greedy reaches 100% success except at
  capacity 1 with demand `1–5` (90.0%).
- **Grid/agent scaling.** On `small` (9×9, 2 agents) all three learned methods
  reach 100% success. On `large` (15×15, 4 agents) QMIX still solves the task
  (97.3% success, return `15.52`) while MAPPO collapses (`−2.66`, 1.3%) and
  IPPO reaches only 12.7% success. On `xlarge` (18×18, 5 agents) MAPPO succeeds
  on 31.3% and IPPO on 10.0% of episodes (high 3-seed variance), far below the
  reservation planner (100%, return `22.27`). QMIX was not trained at `xlarge`.

### Action masking and legality study

`coopcity/masking.py` builds a conservative product-set legality mask from the
read-only environment state: stay is always legal; moves are legal only into
in-bounds walkable cells not currently occupied; if several trucks could enter
the same empty cell only the lowest-index truck keeps that move; interact is
legal only at a factory with spare capacity or at a shop with cargo and
remaining demand. If every truck samples a legal action, blocked-move and
invalid-interaction penalties are zero regardless of random move-resolution
order. The mask is Python-only and does not change dynamics, rewards or the
Unity contract.

`scripts/run_masking.py` compares three modes for MAPPO/IPPO/QMIX on the
default task (1,500 updates × 256 steps, 3 seeds, 50 held-out episodes):
unmasked main checkpoints, the same checkpoints with test-time masking, and
checkpoints **trained** with masked sampling/updates (`--mask-actions`). Full
tables are in [`benchmarks/MASKING.md`](benchmarks/MASKING.md) and
[`benchmarks/masking_results.json`](benchmarks/masking_results.json).

![Action masking study](benchmarks/python_masking.png)

| Policy | Unmasked return / success | Test-time mask only | Masked training | Blocked / invalid (masked) |
|---|---:|---:|---:|---:|
| MAPPO | `12.70` / 99.3% | `12.70` / 96.0% | **`13.12 ± 0.01` / 100%** | 0.00 / 0.00 |
| IPPO | `11.12` / 84.7% | `10.44` / 58.0% | **`13.34 ± 0.06` / 100%** | 0.00 / 0.00 |
| QMIX | `13.07` / 99.3% | `13.09` / 97.3% | **`13.59 ± 0.19` / 99.3%** | 0.00 / 0.00 |

- **Train with the mask, don't just bolt it on.** Test-time masking alone is
  not a free win: it preserves MAPPO's return but drops success from 99.3% to
  96.0% (IPPO 84.7% → 58.0%) because the conservative mask overrides some good
  moves, while QMIX is nearly unchanged. Masked training improves every method:
  IPPO gains `+2.22` return and `+15.3` points of success, MAPPO gains `+0.42`
  return and reaches 100% success in fewer steps (50.6 → 37.5), and QMIX gains
  `+0.52` return with zero penalty events. All masked-training runs record
  zero blocked moves and zero invalid interactions.
- **The mask over-masks joint planners.** Post-hoc stay-fallback masking hurts
  `reservation_greedy_action` badly (return `14.03` / 100% → `11.72` / 62%)
  because its globally collision-free plan is broken when a move into a cell
  that a lower-index truck *could* have entered is rejected while that truck
  stays. Greedy is almost unchanged (`10.58` → `10.27`); random avoids
  penalties (`−4.67` → `−1.33`) but still never succeeds. This is the cost of a
  distributed product-set guarantee versus a centralised joint plan.
- **Three seeds.** Learned masking comparisons use seeds 0–2, so the intervals
  in `MASKING.md` are wide; run `--seeds`-extended variants before making
  fine-grained significance claims.

### Coordination diagnostics 2.0

`coopcity/diagnostics.py` and `scripts/analyze_runs.py` re-evaluate the 10-seed
main checkpoints plus baselines on 50 held-out episodes per seed and report
diagnostics beyond aggregate return: deadlock/stall flags, congestion heatmaps,
per-shop service times, hoarding, delivery Gini and optional per-step telemetry
export. Full tables, JSON and protocol are in
[`benchmarks/DIAGNOSTICS.md`](benchmarks/DIAGNOSTICS.md) and
[`benchmarks/diagnostics.json`](benchmarks/diagnostics.json).

![Coordination diagnostics](benchmarks/python_diagnostics.png)

| Policy | Deadlock flag (stalled / frozen / cycle) | Gini ± std | End cargo / ep | Pickup utilisation | Top blocked cell |
|---|---:|---:|---:|---:|---|
| MAPPO | 36.6% (36.6 / 1.6 / 9.4) | 0.346 ± 0.079 | 3.15 | 71.6% | (9,2), 18.8% |
| IPPO | 62.0% (62.0 / 3.2 / 8.2) | 0.498 ± 0.130 | 2.93 | 72.7% | (11,1), 27.2% |
| QMIX | 29.8% (26.2 / 1.0 / 9.8) | 0.203 ± 0.020 | 3.97 | 66.8% | (4,0), 7.8% |
| VDN | 51.4% (39.6 / 3.4 / 36.2) | 0.164 ± 0.031 | 3.62 | 68.6% | (0,7), 7.5% |
| Reservation greedy | 0.0% (0 / 0 / 0) | 0.077 ± 0.059 | 0.92 | 89.8% | none (0 blocked) |
| Greedy | 50.0% (50.0 / 34.0 / 34.0) | 0.254 ± 0.151 | 1.26 | 84.1% | (2,4), 57.5% |
| Random | 100.0% (94.0 / 0.0 / 100.0) | 0.067 ± 0.200 | 1.92 | 4.3% | (2,2), 3.4% |

- **Stalls and cycles concentrate in PPO and VDN, not QMIX or the planner.**
  No reservation-greedy episode flags a deadlock; QMIX flags 29.8%, MAPPO
  36.6%, VDN 51.4% and IPPO 62.0% (greedy 50%, random 100%). State cycles are
  especially common in VDN (36.2%) and greedy/random (34%/100%) while QMIX is
  9.8%. These flags are heuristic: a ≥20-step delivery gap can simply be grid
  travel, and a single stay step can mark a repeated state; they are diagnostic
  signals, not proofs of deadlock.
- **Congestion.** Blocked-move attempts cluster at a few chokepoints: MAPPO
  repeatedly pushes into `(9,2)`, `(6,8)` and `(3,8)`; IPPO into `(11,1)`,
  `(2,2)` and `(9,9)`; greedy into `(2,4)` (57.5% of its few blocked attempts);
  QMIX and VDN are far more spatially spread (top cells 7.5–7.8%) and QMIX has
  the fewest blocked attempts (4.10/ep).
- **Per-shop service time.** Shops 0 `(10,4)` and 3 `(4,10)` are served first
  by every policy (QMIX means 18.1 and 16.6 steps), while shops 1 `(10,7)` and
  2 `(7,10)` are the bottlenecks (mean service 31–54 steps for learned
  policies, each shop fulfilled in 92.6–100% of episodes). The reservation
  planner serves every shop in 50/50 episodes.
- **Hoarding and delivery balance.** Every policy often ends with crates still
  aboard (hoarding flag 80% for reservation greedy, 93–99% for learned
  policies), because capacity 2 leaves over-picked crates when the last shop is
  filled. End-of-episode cargo and pickup utilisation separate them better:
  reservation greedy leaves `0.92` crates/ep and uses `89.8%` of pickups, while
  learned policies leave `2.93–3.97` crates and use `67–73%`. Delivery Gini is
  lowest for VDN (`0.164 ± 0.031`) and QMIX (`0.203 ± 0.020`), highest for IPPO
  (`0.498 ± 0.130`) and MAPPO (`0.346 ± 0.079`), confirming the 10-seed
  imbalance ranking (per-truck mean deliveries: IPPO `5.3, 1.6, 0.8` vs
  reservation greedy `2.7, 3.0, 2.2`).

### M4-lite: heterogeneous fleets and dynamic demand

`scripts/run_m4_lite.py` extends the Python twin with two research knobs while
keeping the default 12×12 configuration bit-identical (same map, 35-float
observation, 110-float global state, rewards and RNG consumption):

- **Heterogeneous fleet** (`--agent-capacities`, `--agent-speeds`): each truck
  has its own pickup capacity and straight-line speed. A speed-s truck advances
  up to `s` cells per move action and stops before the first wall or occupied
  cell; only a move that enters no cell is penalised as blocked. Cargo is
  normalised by each truck's own capacity, and two fleet features are appended
  to observations (`own_capacity / max_capacity`, `own_speed / max_speed`), so
  a heterogeneous 3-truck fleet has `obs_dim=37` and `state_dim=116`. The
  legality mask handles mixed speeds conservatively (zero-penalty guarantee
  preserved), and `greedy_action` is unchanged for Unity parity;
  `reservation_greedy_action` uses per-agent capacities.
- **Dynamic demand** (`--demand-arrival-interval`, `--demand-arrival-waves`,
  `--demand-arrival-min`/`--max`): additional waves of crates arrive after
  interactions on fixed steps. Wave totals are pre-sampled at reset and
  distributed uniformly across shops; `initial_demand` and `remaining_demand`
  include pending crates, and the episode completes only after all waves have
  arrived and every crate is delivered. Diagnostics consume per-step
  `delivered_by_shop` telemetry so arrivals are not mistaken for negative
  deliveries.

The study compares four conditions with 1,500 updates × 256 steps (384k
environment steps), 3 seeds and 50 held-out episodes: `default` (reused main
checkpoints), `hetero` (capacities `1/2/3`, speeds `2/1/1`), `dynamic` (waves
of 1–2 crates at steps 30 and 60) and `hetero_dynamic` (both). Full tables and
plots are in [`benchmarks/M4_LITE.md`](benchmarks/M4_LITE.md),
[`benchmarks/m4_results.json`](benchmarks/m4_results.json) and
`benchmarks/python_m4.png`.

| Condition | MAPPO success / return | IPPO success / return | QMIX success / return | Reservation greedy success / return |
|---|---:|---:|---:|---:|
| `default` | 99.3% / `12.70` | 84.7% / `11.12` | 99.3% / `13.07` | 100% / `14.03` |
| `hetero` | 33.3% / `8.67 ± 3.34` | 33.3% / `6.44 ± 5.69` | **100% / `13.41 ± 0.19`** | 100% / `13.64` |
| `dynamic` | 48.0% / `11.30` | 15.3% / `8.58` | **96.0% / `16.15 ± 0.37`** | 100% / `18.48` |
| `hetero_dynamic` | 0.0% / `1.94` | 0.0% / `4.80` | **94.0% / `16.31 ± 0.68`** | 74.0% / `16.88` |

- **QMIX handles both shifts; PPO does not.** QMIX keeps 100% success with a
  heterogeneous fleet and 94% on the combined task, with low seed variance
  (`±0.19` to `±0.68`), while MAPPO and IPPO collapse to 0% success on
  `hetero_dynamic`. Per-agent Q-networks specialize to the truck identities;
  a shared-parameter PPO actor must resolve heterogeneous capacities/speeds
  from local features alone and fails to coordinate them. Dynamic demand alone
  already drops MAPPO to 48% and IPPO to 15% success.
- **Dynamic waves break the simple greedy rule.** Greedy success falls from
  46% to 12% on `dynamic` and 44% on `hetero_dynamic` because it commits to
  nearest-target routes that ignore re-opened shops; reservation greedy keeps
  100% on `dynamic` and 74% on the combined task (timeouts, not deadlocks).
- **Early task-difficulty signal.** On `hetero_dynamic`, QMIX reaches higher
  completion than reservation greedy (94% vs 74%) and does so faster (75 vs
  106 steps), while returning slightly less (`16.31` vs `16.88`) because
  delivery rewards are dominated by completion time. Returns are not directly
  comparable across static and dynamic conditions (dynamic episodes contain
  more crates).
- **Three seeds.** All M4-lite intervals are wide; the PPO failure is clear,
  but fine-grained ordering among QMIX variants should be confirmed with more
  seeds.

### M5: HAPPO on homogeneous and heterogeneous tasks

`coopcity/happo.py` implements Heterogeneous-Agent PPO (`--algo happo`):
per-agent categorical actors and one global state-value critic; each update
draws a random permutation of agents, updates them sequentially with the
PPO-clip surrogate using a multi-agent factor `M`, and multiplies `M` by the
just-updated agent's new/old policy ratio before moving to the next agent.
`scripts/run_happo.py` trains 12 HAPPO runs on the four M4-lite conditions
(seeds 0–2, 1,500 × 256 steps, 50 held-out episodes) and compares them against
the reused MAPPO/IPPO/QMIX checkpoints and baselines. Full tables and plots are
in [`benchmarks/HAPPO.md`](benchmarks/HAPPO.md),
[`benchmarks/happo_results.json`](benchmarks/happo_results.json) and
`benchmarks/python_happo.png`.

| Condition | HAPPO success / return | MAPPO | IPPO | QMIX |
|---|---:|---:|---:|---:|
| `default` | **100.0% / `12.80 ± 0.05`** | 99.3% / `12.70` | 84.7% / `11.12` | 99.3% / `13.07` |
| `hetero` | 18.7% / `3.28 ± 3.76` | 33.3% / `8.67` | 33.3% / `6.44` | **100% / `13.41`** |
| `dynamic` | **92.0% / `15.41 ± 0.40`** | 48.0% / `11.30` | 15.3% / `8.58` | 96.0% / `16.15` |
| `hetero_dynamic` | 6.7% / `5.48 ± 1.57` | 0.0% / `1.94` | 0.0% / `4.80` | **94.0% / `16.31`** |

- **HAPPO fixes the PPO dynamic-demand failure.** On `default` it matches
  MAPPO/QMIX with 100% success and the lowest variance (`±0.05`). With dynamic
  demand it keeps 92% success and 99.2% delivered (`15.41 ± 0.40`), far above
  MAPPO’s 48% and IPPO’s 15.3% and within reach of QMIX (96% / `16.15`).
  Sequential per-agent updates let later agents react to earlier policy
  changes, which appears to matter most when shops re-open mid-episode.
- **Per-agent actors alone do not solve fleet heterogeneity.** HAPPO is worse
  than MAPPO/IPPO on `hetero` (18.7% success vs 33.3%) and only slightly
  better on `hetero_dynamic` (6.7% vs 0%), still far below QMIX’s 94%. The
  heterogeneous capacities/speeds create distinct per-agent dynamics that the
  on-policy PPO family struggles to coordinate even with independent actors;
  value factorization remains the only learned method that solves `hetero`.
- **Reservation greedy remains the strongest non-learned planner** (100% on
  `default`/`hetero`/`dynamic`, 74% on `hetero_dynamic`), while QMIX is the
  only learned method that completes the combined task reliably.
- **Three seeds.** All M5 intervals use seeds 0–2 and are broad; the dynamic
  gain and heterogeneous failure are clear, but fine-grained ranking among
  QMIX/HAPPO variants needs more seeds.

## Unity ML-Agents training

`config/coopcity_ppo.yaml` trains the `CoopCityTruck` behavior with PPO:

| Setting | Value |
|---|---:|
| Batch size / buffer | 1024 / 10,240 |
| Learning rate | `3e-4` (linear schedule) |
| Gamma / lambda | 0.99 / 0.95 |
| PPO epochs / clip | 3 / 0.2 |
| Network | 2 layers × 128 hidden, input normalisation |
| Time horizon | 64 |
| Max steps | 2,000,000 |

Because rewards go through `SimpleMultiAgentGroup`, ML-Agents PPO treats the
trucks as a cooperative group with shared reward. The Unity environment has not
yet been benchmarked in this repository (no Unity installation in the authoring
environment); the YAML and scripts are ready for the first M2 run. If you train
it, commit TensorBoard curves and an `.onnx` evaluation under
`benchmarks/unity_*` and add a section here.

## First Unity verification checklist

Do these in order on the first open; fix any compile or API mismatches before
claiming a Unity benchmark.

1. Open `unity/CoopCity` in Unity 2023.2; confirm Package Manager installs
   `com.unity.ml-agents` 3.0.0 and there are **no C# compile errors**.
2. Run `CoopCity > Build Demo Scene`; confirm `Assets/Scenes/CoopCity.unity` is
   created and opens with a populated city, 3 trucks, camera and HUD.
3. Press Play with `Behavior Type = Heuristic Only` on the trucks; confirm
   trucks move, load at factories, deliver to shops, and the HUD updates.
4. Check the Inspector on a truck: observation size **35**, discrete action
   branch **6**, behavior name `CoopCityTruck`. Confirm the console does not
   report observation-size mismatch.
5. Run `mlagents-learn config/coopcity_ppo.yaml --run-id=coopcity-smoke` for
   ~100k steps and confirm reward rises and trucks deliver. Record wall-clock
   steps/sec and any Unity version differences.
6. Build the standalone player and verify `mlagents-learn --env` connects.
7. Optional parity check: record a deterministic action sequence in Unity and
   replay it in the Python twin to compare rewards (expect differences only when
   two trucks contend for cells, because the movement-resolution order differs
   between the fixed Unity order and the seeded random Python order).

## Parity between Unity and Python

| Aspect | Python twin | Unity project |
|---|---|---|
| Map, entities, starts | constants in `env.py` | same constants in `CityConfig.cs` |
| Observation | 35 floats | same order and normalisation |
| Actions | 0–5 | same discrete branch |
| Reward terms | shared scalar | `SimpleMultiAgentGroup.AddGroupReward` |
| Episode end | 120 steps or all demand | controller-managed after all agents act |
| Demand RNG | NumPy `default_rng(seed)` | `System.Random(seed*1009+17)` |
| Movement conflicts | sequential in seeded random order; no overlap | sequential in agent execution order; no overlap |
| Manual play | simple greedy (`greedy_action`) | `DeliveryAgent.Heuristic` | same simple greedy rule |

The Python-only `reservation_greedy_action` baseline is not mirrored in Unity;
it is a centralised benchmark planner, not the manual-play heuristic. The
Python-only legality mask (`coopcity/masking.py`, `--mask-actions`) is a
training/evaluation wrapper and is not part of the Unity action branch;
`greedy_action` is unchanged so `DeliveryAgent.Heuristic` parity holds.

The Python twin is the executable specification and is covered by tests. The
Unity project follows the same contract but could not be compiled or run in the
authoring environment; treat first-open verification as part of the work.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

Current status: **101 tests pass** (~10 s on CPU).

- `tests/test_env.py` — reset shapes and determinism, map/entity validity,
  blocked moves into buildings, pickup/capacity/delivery rewards, invalid
  interactions, collision blocking (including a regression test that a blocked
  mover's cell cannot be entered and a following-move test that never allows
  shared cells), timeout, completion bonus and reset, ASCII render, random and
  greedy baseline behaviour, and reservation-greedy determinism plus deadlock
  regression cases with zero blocked moves.
- `tests/test_mappo.py` — hand-calculated GAE check, action/value shapes and
  deterministic argmax, parameter updates with finite losses, shared-actor/local
  critic configuration, checkpoint round-trip, end-to-end 2-update smoke tests
  for both MAPPO and IPPO including JSON metrics and final evaluation keys.
- `tests/test_happo.py` — per-agent actor/global critic shapes, masked acting,
  finite sequential updates, agent-order sensitivity and validation,
  checkpoint round-trip through the shared loader, HAPPO trainer smoke tests
  with and without masking, resumable study jobs and a real-checkpoint report
  test.
- `tests/test_qmix.py` — VDN sum and QMIX monotonicity, replay-buffer wrap and
  sampling shapes, deterministic argmax, finite update loss/parameter changes
  and target sync, checkpoint round-trip, epsilon schedule, and end-to-end
  QMIX/VDN trainer smoke tests with coordination metrics.
- `tests/test_stats.py` — IQM (central-half mean, outlier robustness, small
  samples), deterministic bootstrap CIs for mean and IQM, pairwise bootstrap
  differences, probability of improvement, performance profiles,
  steps-to-threshold, summary fields and per-episode evaluation consistency.
- `tests/test_benchmarks.py` — derived PPO optimizer-step counts, synthetic
  10-seed reliability and compute blocks (bootstrap summaries, pairwise
  matrices, threshold medians), and markdown report generation.
- `tests/test_sweeps.py` — lattice-map presets and validation, context-feature
  ablation equivalence and zeros, sweep condition definitions/reuse/paths, CLI
  args reaching the environment config, strict JSON sanitising, markdown/plot
  reporting and a real-checkpoint sweep evaluation on the `small` preset.
- `tests/test_masking.py` — conservative mask legality under all-random
  masked play (zero blocked/invalid events), mask helpers and diagnostics,
  masked MAPPO/IPPO/QMIX buffer/update paths (including shared actor and mixed
  masked/unmasked buffer validation), masked epsilon-greedy and double-Q
  targets, and `--mask-actions` trainer smoke tests.
- `tests/test_masking_study.py` — masking study evaluation helper, baseline
  masking interventions, strict JSON and report/plot generation.
- `tests/test_diagnostics.py` — Gini edge cases, cargo conservation
  (`pickups == delivered + end_cargo`), deadlock/stall/frozen/state-cycle
  detection, shop service times, hoarding, heatmaps, telemetry export, strict
  JSON and report/plot generation.
- `tests/test_m4_lite.py` — heterogeneous capacity/speed config, fleet
  observation features, multi-cell movement and partial-progress rules,
  dynamic-demand scheduling/completion, mixed-speed mask legality, M4 CLI
  parsing, resumable job collection and a real-checkpoint M4 report test.
- `tests/test_env.py` also covers coordination telemetry accounting (per-agent
  deliveries, blocked moves, invalid actions, redundant shop visits).
- `tests/test_parity.py` — static checks that the C# `CityConfig` defaults, map,
  entity cells, observation-size formula, behavior name and PPO YAML match the
  Python twin, and that the Unity scripts use `SimpleMultiAgentGroup` and one
  6-action discrete branch. These catch drift without a Unity install; they do
  not replace compiling the project in Unity.

## Research notes and references

- [`docs/research.md`](docs/research.md): landscape (ML-Agents examples,
  Smarthood, SmartCity, TrafficSim-MARL, RWARE, TA-RWARE, OFCOURSE, POGEMA),
  design options, research questions and links.
- [`docs/roadmap.md`](docs/roadmap.md): milestones M0–M7 and portfolio framing.
- [`docs/design.md`](docs/design.md): full environment contract and parity notes.

Core references:

- Unity ML-Agents Toolkit — <https://github.com/Unity-Technologies/ml-agents>
- `SimpleMultiAgentGroup` API —
  <https://docs.unity3d.com/Packages/com.unity.ml-agents@3.0/api/Unity.MLAgents.SimpleMultiAgentGroup.html>
- MAPPO — Yu et al., *The Surprising Effectiveness of PPO in Cooperative
  Multi-Agent Games*, NeurIPS 2022 Datasets & Benchmarks,
  [arXiv:2103.01955](https://arxiv.org/abs/2103.01955)
- IPPO — de Witt et al., *Is Independent Learning All You Need in the
  StarCraft Multi-Agent Challenge?*, 2020,
  [arXiv:2011.09533](https://arxiv.org/abs/2011.09533)
- HAPPO / HARL — Kuba et al., *Trust Region Policy Optimisation in Multi-Agent
  Reinforcement Learning*, ICLR 2022,
  [arXiv:2109.11251](https://arxiv.org/abs/2109.11251);
  [arXiv:2304.09870](https://arxiv.org/abs/2304.09870)
- QMIX — Rashid et al., ICML 2018,
  [arXiv:1803.11485](https://arxiv.org/abs/1803.11485)
- RWARE — <https://github.com/uoe-agents/robotic-warehouse>
- OFCOURSE — NeurIPS 2023 Datasets & Benchmarks,
  <https://proceedings.neurips.cc/paper_files/paper/2023/file/6d0cfc5db3feeabf6762129ba91bd3a1-Paper-Datasets_and_Benchmarks.pdf>
- POGEMA — <https://arxiv.org/abs/2407.14931>
- Smarthood — <https://github.com/sapsari/smarthood>
- City-wide RL traffic flow optimisation — <https://arxiv.org/abs/2506.03161>

## Limitations and future work

- **Unity not run yet.** The C# project, scene builder and YAML are untested
  against a live Unity editor in this environment. First-open verification is
  required before treating Unity training as a result.
- **Scope.** The default map is 12×12 with 3 trucks and 4 shops; it is designed
  as a clean testbed, not a realistic city economy.
- **Statistical strength.** Ten seeds with t and bootstrap intervals separate
  QMIX from MAPPO/IPPO/VDN on both mean and IQM (e.g. `QMIX − MAPPO` mean
  `+1.08`, 95% bootstrap CI `[0.28, 2.45]`), but MAPPO and IPPO are not
  separated (`+0.23`, CI `[−1.35, +1.56]`), and each PPO method has one or two
  weak seeds (MAPPO seed 8 `6.21`; IPPO seeds 1 `8.35` and 5 `10.50`). These
  rankings are specific to the default map, reward and budget; the sweeps show
  that the QMIX-over-PPO gap grows with map size (at `large`, QMIX 97.3%
  success vs MAPPO 1.3% and IPPO 12.7%), while PPO's success depends strongly on
  context features and shaping. Sweep conditions use 3–5 seeds, so their
  confidence intervals are wide.
- **Strong centralised heuristic.** All four learned policies beat the simple
  greedy heuristic on mean return and success, but the reservation-aware planner
  reaches 100% success on all 50 evaluation seeds and a higher return (`14.03`,
  t-CI `[13.40, 14.66]`) than QMIX (`13.06`, `[12.87, 13.24]`), the best learned
  policy — while using global state and hand-coded coordination. The learned
  policies are faster (QMIX 45.9, VDN 50.7 and MAPPO 54.1 steps vs 57.7) and
  execute decentrally with per-agent actors. Testing the learned policies
  against the reservation heuristic on larger, partially observed and
  heterogeneous maps is the right next comparison.
- **Discrete actions only.** Continuous steering and MADDPG/MATD3-style
  control are future work; discrete actions keep the first milestone small and
  support PPO and value-factorisation (QMIX/VDN) baselines.
- **QMIX mixer normalisation.** QMIX uses softmax-normalised positive mixing
  weights rather than unnormalised `abs` weights: unnormalised weights diverged
  on this task through multiplicative positive feedback, echoing the well-known
  QMIX stability sensitivity. This is a documented adaptation, not canonical
  QMIX, and should be compared with weight-scheme ablations on more tasks.
- **Coordination telemetry and diagnostics are Python-only.** Redundant-visit,
  blocked-move, delivery-imbalance, deadlock/cycle, hoarding and Gini
  diagnostics are computed in the Python twin; the Unity C# runtime does not
  yet emit matching counters. Deadlock flags are threshold-based heuristics
  (`window=20`), not formal deadlock proofs.
- **Action masking is conservative and Python-only.** The distributed
  product-set mask guarantees zero penalties but rejects some jointly legal
  moves (it hurts reservation greedy under post-hoc masking), and Unity does
  not apply it; its measured gains are on 3 training seeds in the Python twin.
- **M4-lite/M5 extensions are Python-only.** Heterogeneous capacities/speeds,
  dynamic demand arrivals and HAPPO are not implemented in the Unity scene
  yet; the M4-lite and HAPPO studies use 3 seeds and 50 held-out episodes per
  condition, so their confidence intervals are correspondingly wide.
- **Reward shaping.** Shaping and pickup rewards were chosen after diagnosing
  the stay-still local optimum. The shaping/context ablation in
  [`benchmarks/SWEEPS.md`](benchmarks/SWEEPS.md) shows the context features and
  shaping coefficient are both load-bearing (no context: 0% success), but it
  varies only the target-set distance weight, not the pickup/delivery terms
  individually.
- **Runtime difference.** Python resolves move conflicts in a seeded random
  order; Unity resolves them in agent execution order. Both forbid shared cells,
  but who wins a contested cell can differ. The effect should be small but must
  be measured before sim-to-sim transfer claims.

## Portfolio / resume notes

See [`docs/roadmap.md`](docs/roadmap.md#resume--interview-framing) for framing
and likely interview questions. A concise description you can adapt:

> Built **CoopCity**, a Unity ML-Agents cooperative city-logistics simulation
> with shared group rewards, a procedural C# scene builder and a matching
> Python digital twin. Implemented from-scratch PyTorch MAPPO/IPPO, HAPPO and
> QMIX/VDN with GAE, PPO clipping, replay and monotonic value mixing; diagnosed and fixed
> a policy-collapse local optimum through observation/reward design; added
> coordination telemetry (blocked moves, redundant shop visits, delivery
> imbalance); and built a reproducible 10-seed benchmark with t and bootstrap
> confidence intervals, IQM, performance profiles, compute-matched comparisons,
> random/greedy/reservation-greedy baselines, action-masking study,
> coordination diagnostics 2.0 (deadlocks, congestion, hoarding, Gini,
> telemetry), M4-lite heterogeneous-fleet/dynamic-demand study, 101 unit tests
> and plots.

## License

MIT — see [`LICENSE`](LICENSE).
