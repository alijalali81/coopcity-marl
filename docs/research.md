# Research notes: a cooperative city-logistics environment for Unity MARL

This document records the idea exploration behind **CoopCity**, related work,
the design options considered and the research questions the environment is
meant to support. It is deliberately separate from the API/spec document in
[`design.md`](design.md).

## Motivation

The goal is a Unity project that is both a genuine game-development artifact and
a useful multi-agent reinforcement learning (MARL) research testbed. The project
should:

- show deployable agents inside a Unity engine simulation, not only plots from a
  Python loop;
- give several agents a reason to coordinate (shared reward, limited capacity,
  contention for road cells, multiple demand sites);
- be cheap enough to iterate on a CPU laptop;
- be reproducible: deterministic seeds, fixed maps, a fast Python digital twin,
  unit tests and committed benchmark results;
- leave room for research extensions (heterogeneous agents, continuous control,
  value factorisation, hierarchical assignment, sim-to-sim transfer).

A city-building/manufacturing setting was chosen because it is visually legible
to a game audience and naturally creates supply-chain dependencies: goods are
produced at factories, transported over a road network and consumed at shops.

## Landscape

### Unity ML-Agents examples and projects

- **Unity ML-Agents Toolkit** provides `Agent`, vector/visual sensors, discrete and
  continuous action branches, PPO/SAC/MA-POCA trainers, and
  `SimpleMultiAgentGroup` for shared group rewards.
  <https://github.com/Unity-Technologies/ml-agents>
- **Cooperative Push Block** (ML-Agents examples) uses a `MultiAgentGroup` and
  group rewards so agents must push blocks of different sizes together. It
  demonstrates group rewards but is a small physics puzzle, not a persistent
  city/economy simulation.
- **Smarthood** (`sapsari/smarthood`) is a city-builder jam game where ML-Agents
  chooses building types/bonuses for neighbourhoods. It is closer to a
  macro-level city optimisation problem than embodied multi-agent logistics.
- **SmartCity** (`nastamid/SmartCity`) explores autonomous vehicles in a 3D
  Unity city with ray sensors and collective navigation.
- **TrafficSim-MARL** (`Yxy54321/TrafficSim-MARL`) couples a Unity traffic
  simulation with Python MARL algorithms over HTTP.
- City-scale RL traffic work exists, e.g. *Safety-Prioritized, Reinforcement
  Learning-Enabled Traffic Flow Optimization in a 3D City-Wide Simulation
  Environment* (arXiv:2506.03161), using Unity for collision modelling and
  PPO/MA-POCA for signal and speed control.

### Cooperative MARL benchmarks and warehouse simulators

- **RWARE** (`uoe-agents/robotic-warehouse`) is a grid warehouse where robots
  deliver requested shelves; it uses discrete actions (turn, forward,
  load/unload) and shared rewards.
- **TA-RWARE** extends RWARE with heterogeneous AGVs and pickers and
  task-assignment coordination.
- **OFCOURSE** (NeurIPS 2023 Datasets & Benchmarks) models end-to-end order
  fulfilment with multiple interacting agents (handling, packing, storage,
  pickup, delivery).
- **POGEMA** (arXiv:2407.14931) is a benchmark platform for cooperative
  multi-agent pathfinding with grid maps including city/warehouse layouts.
- **MAPF / MAPD** literature provides strong classical baselines for pickup and
  delivery (e.g., *The Multi-Agent Pickup and Delivery Problem*, arXiv:2203.07092).

The pattern is clear: cooperative logistics is a rich MARL problem, but most
benchmarks are 2D/grid-based or robotics-focused. A visually inspectable Unity
city version with a matching Python twin fills a useful gap between a game demo
and a rigorous benchmark.

### Algorithms relevant to the environment

- **MADDPG** — Lowe et al., NeurIPS 2017 (arXiv:1706.02275). CTDE actor-critic
  for mixed cooperative-competitive continuous tasks.
- **MATD3** — Ackermann et al., 2019 (arXiv:1910.01465). Twin centralised
  critics, delayed updates, target smoothing.
- **MAPPO** — Yu et al., NeurIPS 2022 (arXiv:2103.01955). PPO with centralised
  value function and shared rewards; strong cooperative baseline.
- **IPPO** — de Witt et al., 2020 (arXiv:2011.09533). Independent PPO; a
  necessary sanity-check baseline.
- **HAPPO / HARL** — Kuba et al., ICLR 2022 (arXiv:2109.11251); Zhong et al.,
  HARL (arXiv:2304.09870). Sequential trust-region updates via multi-agent
  advantage decomposition.
- **QMIX** — Rashid et al., ICML 2018 (arXiv:1803.11485). Monotonic value
  factorisation for discrete cooperative tasks.
- **MA-POCA** — Unity ML-Agents' multi-agent PPO variant using a centralised
  critic and posthumous credit assignment, available through the toolkit.

## Idea options considered

| Idea | Why it is attractive | Why it was not the first build |
|---|---|---|
| **District-planning city builder** — each agent zones/builds one district, shared city happiness/pollution reward | Strong city-builder feel; macro actions are easy for ML-Agents | Less embodied; actions change static buildings, harder to see continuous agent behaviour; reward tuning for a balanced economy is a project of its own |
| **Manufacturing floor** — AGVs move parts between machines, robot arms assemble | Direct industrial relevance; close to RWARE/OFCOURSE | Overlaps existing warehouse benchmarks; less obviously "city"; physics/kinematics would be needed to look good |
| **City logistics: factories → trucks → shops** (chosen) | Combines city and manufacturing; discrete actions; shared reward; easy to make visually readable; scales naturally | Needs a clear map and reward design; one more step than pure warehouse delivery |
| **Traffic signal / emergency routing** | Strong existing literature and Unity precedents | Crowded space; harder to distinguish from TrafficSim-MARL and city traffic papers |
| **Power/water utility grid operation** | Genuine shared-infrastructure coordination | Harder to make intuitive in 3D; reward is abstract |

The chosen **factory → truck → shop** loop is the smallest supply chain that
still creates cooperation: agents compete for narrow road cells, must decide
which shop demand to serve, and must choose between loading another crate or
delivering what they already carry.

## CoopCity design summary

- **City:** a 12×12 lattice map with 1-cell roads and 2×2 building blocks.
- **Entities:** 3 factories, 4 shops with random demand 1–3, 3 trucks with
  capacity 2.
- **Actions (discrete, 6):** stay, north, south, west, east, interact.
- **Observation (35 floats per agent):** own position/cargo, context flags
  (at factory/shop, can pick up/deliver), nearest-target offset, factory and
  shop offsets with demands, teammate offsets/cargo, step/remaining-demand
  fractions.
- **Reward:** shared team reward: +1 per delivered crate, +0.1 per pickup,
  −0.005 per agent per step, −0.02 for invalid/blocked actions, potential-based
  distance shaping (0.03 × distance reduction to the nearest relevant target),
  +2 when all demand is met.
- **Runtime versions:**
  - **Python digital twin** (`coopcity/`): fast, seedable, unit-tested,
    CPU-only, used for MAPPO/IPPO benchmarks.
  - **Unity project** (`unity/CoopCity/`): ML-Agents 3.0 on Unity 2023.2,
    procedural scene
    builder, group rewards via `SimpleMultiAgentGroup`, HUD, optional standalone
    build for `mlagents-learn --env`.

## Research questions

1. **Coordination under shared reward.** How much does a centralised critic
   (MAPPO) help over fully local learning (IPPO) as shop demand, capacity or
   map size grows?
2. **Credit assignment.** Does per-agent pickup shaping plus team delivery
   reward produce cooperative behaviour without reward hacking (e.g., hoarding
   crates)?
3. **Contention and routing.** How do collisions/chokepoints affect throughput,
   and do learned policies implicitly avoid congestion or mostly learn shortest
   paths?
4. **Value factorisation.** On the discrete version, does QMIX improve sample
   efficiency over MAPPO/IPPO, and does monotonic mixing hold up under this
   reward structure?
5. **Sim-to-sim parity.** Can a Unity-trained ML-Agents PPO policy be evaluated
   on the Python twin (and vice versa) with matching returns? This is a useful
   test of environment specification discipline.
6. **Heterogeneity.** If trucks have different capacities/speeds or factories
   produce different goods, do HAPPO/heterogeneous policies outperform shared
   policies?
7. **Visual generalisation (future).** Replace the vector observation with a
   local grid/ray sensor and compare sample efficiency against the structured
   vector observation.

## Why this is a good portfolio/resume project

- **Game development + RL:** Unity scene construction, C#, procedural materials
  and visuals, ML-Agents integration, playable heuristic mode.
- **Research engineering:** clean environment specification, exact observation
  layout, deterministic seeds, unit tests, benchmark protocol, published
  results and limitations.
- **ML depth:** PPO/MAPPO/IPPO implementations from scratch in PyTorch, GAE,
  categorical policies, centralised critics, multi-seed evaluation.
- **Reproducibility:** every benchmark number can be regenerated from scripts;
  the Python twin runs without Unity, so reviewers can verify results quickly.
- **Extensibility:** clear path to QMIX, continuous control, heterogeneous
  teams, hierarchical task assignment and visual sensors.

## References and links

- ML-Agents Toolkit: <https://github.com/Unity-Technologies/ml-agents>
- ML-Agents Learning Environment Examples: <https://github.com/Unity-Technologies/ml-agents/blob/main/docs/Learning-Environment-Examples.md>
- ML-Agents `SimpleMultiAgentGroup`: <https://docs.unity3d.com/Packages/com.unity.ml-agents@3.0/api/Unity.MLAgents.SimpleMultiAgentGroup.html>
- Smarthood city builder: <https://github.com/sapsari/smarthood>
- SmartCity autonomous vehicles: <https://github.com/nastamid/SmartCity>
- TrafficSim-MARL: <https://github.com/Yxy54321/TrafficSim-MARL>
- City-wide RL traffic flow optimisation: <https://arxiv.org/abs/2506.03161>
- RWARE robotic warehouse: <https://github.com/uoe-agents/robotic-warehouse>
- TA-RWARE: <https://github.com/uoe-agents/task-assignment-robotic-warehouse>
- OFCOURSE: <https://proceedings.neurips.cc/paper_files/paper/2023/file/6d0cfc5db3feeabf6762129ba91bd3a1-Paper-Datasets_and_Benchmarks.pdf>
- POGEMA: <https://arxiv.org/abs/2407.14931>
- Multi-Agent Pickup and Delivery: <https://arxiv.org/abs/2203.07092>
- MAPPO: <https://arxiv.org/abs/2103.01955>
- IPPO: <https://arxiv.org/abs/2011.09533>
- HAPPO / HARL: <https://arxiv.org/abs/2109.11251>, <https://arxiv.org/abs/2304.09870>
- QMIX: <https://arxiv.org/abs/1803.11485>
- MADDPG: <https://arxiv.org/abs/1706.02275>
- MATD3: <https://arxiv.org/abs/1910.01465>
