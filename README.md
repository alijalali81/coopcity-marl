# CoopCity: Cooperative Multi-Agent RL in a Unity City-Logistics Simulation

[![Tests](https://github.com/alijalali81/coopcity-marl/actions/workflows/tests.yml/badge.svg)](https://github.com/alijalali81/coopcity-marl/actions/workflows/tests.yml)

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
   contract, plus from-scratch PyTorch **MAPPO** and **IPPO** trainers and
   reference baselines. This is the reproducible research side; it runs on a
   CPU laptop without Unity.

> **Project status.** The Python twin, tests, training and benchmarks are
> implemented and runnable. The Unity project source is complete but was
> authored without a local Unity installation; the first editor open (compile,
> build scene, manual play, short ML-Agents training run) is the next milestone.
> See [First Unity verification checklist](#first-unity-verification-checklist)
> and the honest [limitations](#limitations).

<p align="center">
  <img src="benchmarks/python_learning_curves.png" alt="Training and evaluation curves for MAPPO and IPPO" width="900">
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
  <img src="benchmarks/python_learning_curves.png" alt="Training and evaluation curves for MAPPO and IPPO" width="900">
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
  deterministic seeding, a fast reference twin, baselines (random and greedy),
  held-out deterministic evaluation, committed multi-seed results and tests.
- **Extensible design:** discrete actions make QMIX/value factorisation a
  natural next step; heterogeneous factories/trucks, warehouses, continuous
  steering and visual sensors are on the roadmap.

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
  renderer and exact parity with the Unity specification.
- `baselines.py`: random policy and nearest-target greedy heuristic.
- `mappo.py`: compact PyTorch MAPPO/IPPO with categorical actors, centralised
  or local critics, GAE, PPO clipping, entropy bonus, checkpointing.
- `train.py`: training loop with deterministic held-out evaluation, logging,
  checkpoints and learning-curve plots.
- `scripts/run_benchmarks.py`: evaluates baselines and trained checkpoints,
  writes JSON/markdown/plots.
- `tests/`: 24 unit tests (environment, MAPPO/IPPO, Python↔Unity spec parity).

**Committed research artifacts**

- `benchmarks/RESULTS.md`, `benchmarks/python_results.json`,
  `benchmarks/python_learning_curves.png`, `benchmarks/python_eval_summary.png`.

## Repository layout

```text
.
├── README.md
├── requirements.txt
├── LICENSE
├── coopcity/                      # Python digital twin
│   ├── __init__.py
│   ├── env.py                     # CoopCityEnv, CityConfig, map, rewards
│   ├── baselines.py               # random + greedy policies
│   ├── mappo.py                   # MAPPO/IPPO implementation
│   └── train.py                   # training + evaluation CLI
├── scripts/
│   ├── run_benchmarks.py          # evaluate baselines/checkpoints, write results
│   ├── run_all.sh                 # train all runs + rebuild benchmarks
│   └── make_python_demo.py        # render demo MP4/GIF/poster (Matplotlib+ffmpeg)
├── tests/
│   ├── test_env.py                # environment, rewards, collisions, baselines
│   ├── test_mappo.py              # GAE, MAPPO/IPPO, checkpoint, training smoke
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

# Run the test suite (24 tests, ~1.5 s on CPU).
python3 -m unittest discover -s tests -v

# Evaluate the random and greedy baselines.
python3 - <<'PY'
from coopcity import make_env, greedy_action, random_action
from coopcity.train import evaluate_policy
import numpy as np
env = make_env(seed=0)
rng = np.random.default_rng(0)
print("greedy", evaluate_policy(greedy_action, env, 20, 1000))
print("random", evaluate_policy(lambda e: random_action(e, rng), env, 20, 1000))
PY

# Train one MAPPO run (1500 updates ~ 3-4 min CPU; writes runs/mappo_seed0/).
python3 -m coopcity.train --algo mappo --updates 1500 --seed 0 \
  --save-dir runs/mappo_seed0

# Train all benchmark runs and rebuild benchmarks/ (serial, longer).
bash scripts/run_all.sh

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
  reservation system and no global assignment, yet is a strong baseline on this
  small map.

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

### Why MAPPO/IPPO first?

The task is discrete, cooperative and CPU-friendly, and MAPPO/IPPO have clean,
reproducible implementations with few moving parts. They also expose the central
research question directly: does a global-state critic help when the reward is
shared and coordination matters? Unity ML-Agents ships PPO and MA-POCA, giving
a natural bridge on the Unity side. QMIX/VDN on the discrete twin, HAPPO for
heterogeneous fleets and MADDPG/MATD3 for continuous steering are planned in
[`docs/roadmap.md`](docs/roadmap.md).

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

- Algorithms: MAPPO (per-agent actors, centralised critic) and IPPO.
- Seeds: `0, 1, 2`; 1,500 PPO updates × 256 rollout steps = **384,000
  environment steps per seed** (each environment step includes 3 agent
  actions). Hidden size 128, CPU.
- Monitoring during training used `--eval-every 100 --eval-episodes 20`; final
  benchmark re-evaluation uses 50 episodes.
- Baselines: random and greedy evaluated on the same 50 reset seeds.
- Std for learned policies is across the 3 training seeds; std for baselines is
  across the 50 evaluation episodes.
- Checkpoints, TensorBoard-style logs and `runs/` are git-ignored (training is
  CPU-only and deterministic per seed). Re-run `bash scripts/run_all.sh` to
  regenerate the checkpoints and rebuild the committed files under
  `benchmarks/`.

| Policy | Eval return | Demand delivered | Success rate | Mean steps |
|---|---:|---:|---:|---:|
| Random policy | −4.67 ± 0.74 | 1.6% ± 5.1% | 0.0% ± 0.0% | 120.0 ± 0.0 |
| Greedy heuristic (not learned) | 10.58 ± 2.86 | 85.7% ± 16.3% | 46.0% ± 49.8% | 98.9 ± 28.5 |
| **MAPPO** (learned, 3 seeds) | **12.70 ± 0.25** | **99.8% ± 0.4%** | **99.3% ± 0.9%** | **50.6 ± 2.5** |
| IPPO (learned, 3 seeds) | 11.12 ± 1.96 | 94.5% ± 7.7% | 84.7% ± 21.7% | 70.1 ± 25.1 |

**Reading the results**

- Both learned methods clear the baselines by a wide margin: random wanders and
  almost never satisfies demand; the greedy heuristic is a strong hand-coded
  policy but still stalls or blocks on some layouts.
- MAPPO's centralised critic produces a higher mean and much lower seed
  variance (per-seed returns `12.35`, `12.86`, `12.90`) than IPPO (`12.70`,
  `8.35`, `12.29`). The IPPO gap is driven mainly by seed 1, which reaches only
  54% full-success episodes; seeds 0 and 2 match MAPPO. With only three seeds
  this is a sanity-check comparison, not a broad ranking of the two algorithms.
- Episodes end as soon as every shop is stocked, so mean steps is also an
  efficiency measure: MAPPO finishes in about 51 steps on average versus 99 for
  greedy and 120 (timeout) for random.
- Per-seed learned results are in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

![Learning curves](benchmarks/python_learning_curves.png)

![Evaluation summary](benchmarks/python_eval_summary.png)

Full per-seed numbers and JSON: [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md),
[`benchmarks/python_results.json`](benchmarks/python_results.json).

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
| Manual play | greedy baseline | `DeliveryAgent.Heuristic` |

The Python twin is the executable specification and is covered by tests. The
Unity project follows the same contract but could not be compiled or run in the
authoring environment; treat first-open verification as part of the work.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

Current status: **24 tests pass** (~1.5 s on CPU).

- `tests/test_env.py` — reset shapes and determinism, map/entity validity,
  blocked moves into buildings, pickup/capacity/delivery rewards, invalid
  interactions, collision blocking (including a regression test that a blocked
  mover's cell cannot be entered and a following-move test that never allows
  shared cells), timeout, completion bonus and reset, ASCII render, random and
  greedy baseline behaviour.
- `tests/test_mappo.py` — hand-calculated GAE check, action/value shapes and
  deterministic argmax, parameter updates with finite losses, shared-actor/local
  critic configuration, checkpoint round-trip, end-to-end 2-update smoke tests
  for both MAPPO and IPPO including JSON metrics and final evaluation keys.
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
- **Statistical strength.** Three training seeds are enough for a sanity check
  and clear effect sizes, not for narrow claims between methods. In particular,
  the MAPPO-vs-IPPO gap is largely one weaker IPPO seed. Extend to 5+ seeds and
  report confidence intervals before drawing strong conclusions.
- **Strong heuristic, learned improvement.** Greedy already delivers 85.7% of
  demand (46% full success), but both learned policies beat it here: MAPPO
  reaches 99.8% delivery (99.3% success) and IPPO 94.5% (84.7% success). A
  reservation-based greedy variant would be a stronger classical baseline and
  is future work.
- **Discrete actions only.** Continuous steering and MADDPG/MATD3-style
  control are future work; discrete actions keep the first milestone small and
  unlock QMIX later.
- **No QMIX yet.** Value factorisation is a natural fit for the discrete twin
  and is planned in M5.
- **Reward shaping.** Shaping and pickup rewards were chosen after diagnosing
  the stay-still local optimum; an ablation grid is needed to quantify each
  term's contribution.
- **Runtime difference.** Python resolves move conflicts in a seeded random
  order; Unity resolves them in agent execution order. Both forbid shared cells,
  but who wins a contested cell can differ. The effect should be small but must
  be measured before sim-to-sim transfer claims.

## Portfolio / resume notes

See [`docs/roadmap.md`](docs/roadmap.md#resume--interview-framing) for framing
and likely interview questions. A concise description you can adapt:

> Built **CoopCity**, a Unity ML-Agents cooperative city-logistics simulation
> with shared group rewards, a procedural C# scene builder and a matching
> Python digital twin. Implemented from-scratch PyTorch MAPPO/IPPO with GAE and
> PPO clipping, diagnosed and fixed a policy-collapse local optimum through
> observation/reward design, and built a reproducible multi-seed benchmark with
> random and greedy baselines, tests and plots.

## License

MIT — see [`LICENSE`](LICENSE).
