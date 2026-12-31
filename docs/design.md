# CoopCity design and environment specification

This document is the contract between the Python digital twin (`coopcity/`) and
the Unity ML-Agents project (`unity/CoopCity/`). Whenever a feature is added,
change both implementations and the parity tests.

## 1. City layout

The default 12×12 map is a lattice of one-cell roads around 2×2 building
blocks:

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

- `#` = building (not walkable), `.` = road (walkable).
- Coordinates are `(row, col)`; Unity maps them to `(x = col, z = row)`.
- Factories: `(1,4)`, `(1,7)`, `(4,1)`.
- Shops: `(10,4)`, `(10,7)`, `(7,10)`, `(4,10)`.
- Truck starts: `(1,1)`, `(1,10)`, `(10,1)`.

All entities stand on road cells. Factories have unlimited supply. Each shop
gets a random integer demand in `[1, 3]` at episode reset.

## 2. Episode dynamics

- 3 trucks, capacity 2 crates each, horizon 120 environment steps.
- One environment step consists of one action per truck.
- **Move** (north/south/west/east): one cell if the destination is walkable and
  not occupied by another truck; otherwise the truck stays and receives an
  invalid/blocked penalty.
  - Python resolves moves one at a time in a seeded random order. Every truck's
    current cell starts occupied; an accepted mover vacates its old cell and
    claims its target, while a blocked mover keeps its cell. Two trucks can
    therefore never share a cell, and a trailing truck can enter a cell only
    when the leading truck has already moved out this step.
  - Unity resolves moves sequentially in agent execution order against the
    other trucks' current positions, which has the same no-overlap rule but a
    fixed order. This is a documented runtime difference; the
    observation/reward semantics are otherwise identical.
- **Interact** (context-sensitive):
  - On a factory: load one crate if `cargo < capacity`.
  - On a shop with demand: deliver `min(cargo, demand)` crates, reducing cargo
    and shop demand. Reward is `deliveryReward` per delivered crate.
  - Anywhere else, on a full truck at a factory, or at a shop that cannot take
    cargo: invalid (`-invalidPenalty`).
- **Stay**: no movement or interaction.
- The episode ends when all shop demand is satisfied or after 120 steps.
  - Satisfying all demand gives a `+2.0` team completion bonus.
  - At step 120 the episode ends without the completion bonus.
- Resets sample new shop demand from the environment RNG and return every truck
  to its start cell with an empty cargo hold.

## 3. Action space

One discrete branch of size 6:

| Index | Name | Effect |
|---:|---|---|
| 0 | stay | do nothing |
| 1 | north | move `row - 1` |
| 2 | south | move `row + 1` |
| 3 | west | move `col - 1` |
| 4 | east | move `col + 1` |
| 5 | interact | load at factory / deliver at shop |

## 4. Observation vector (35 floats per truck)

All positions and offsets are normalized: rows by `rows - 1 = 11`, columns by
`cols - 1 = 11`, cargo by `capacity`, demand by `shopDemandMax = 3`.

| Index range | Feature |
|---|---|
| 0 | own row / 11 |
| 1 | own col / 11 |
| 2 | cargo / capacity |
| 3 | at factory (1/0) |
| 4 | at shop (1/0) |
| 5 | `can_pickup`: at factory and cargo < capacity |
| 6 | `can_deliver`: at shop with cargo > 0 and demand > 0 |
| 7–8 | nearest-target offset `(target.row - row)/11`, `(target.col - col)/11` |
| 9–14 | 3 factories × `(dr, dc)` |
| 15–26 | 4 shops × `(dr, dc, demand/3)` |
| 27–32 | 2 teammates × `(dr, dc, cargo/capacity)` |
| 33 | step / maxSteps |
| 34 | remainingDemand / max(initialDemand, 1) |

"Nearest target" is the nearest demanding shop if the truck carries cargo,
otherwise the nearest factory, with ties broken by list order.

The **global state** used only by centralised critics is

```text
concat(obs_0, obs_1, obs_2, demand / 3, step / maxSteps)
```

with dimension `3 × 35 + 4 + 1 = 110`.

### Observation layout history (why the extra features exist)

An initial 29-float observation exposed only positions, cargo and entity
offsets. MAPPO learned to stay still on Simple Spread-style shaping because
random movement was barely better than idling. Adding four explicit context
flags and the nearest-target offset, raising the pickup reward to `0.1`, and
using nearest-target-set distance shaping (`0.03`) made the task learnable with
the same small MLP. The layout above is the version used for all reported
results.

## 5. Reward (shared team reward)

Every truck receives the same scalar reward from the team's step:

| Event | Reward |
|---|---:|
| Deliver a crate to a demanding shop | `+1.0` per crate |
| Pick up a crate at a factory | `+0.1` per crate |
| Each environment step | `−0.005 × numAgents` (`−0.015`) |
| Invalid interact / blocked move | `−0.02` per event |
| Distance shaping | `+0.03 × (old nearest-target distance − new distance)` for each agent |
| All shop demand satisfied | `+2.0` once |

Shaping details:

- The target set is captured **before** the action: all factories if empty,
  otherwise all shops with positive demand.
- Distance is Manhattan distance to the nearest cell in that set. Using a set
  avoids arbitrary jumps when two factories are equidistant.
- The same set is used after the action, so picking up or delivering does not
  create a spurious potential jump. Shaping telescopes within a trip and is
  bounded by `0.03 × initial distance` per agent per trip.

In Unity, rewards are sent through `SimpleMultiAgentGroup.AddGroupReward`, so
each agent's experience receives the shared team reward. The Python twin
returns the same value for all agents.

### Collision invariant (fixed during development)

A trace of deterministic MAPPO evaluation once showed two trucks standing on the
same cell. Cause: all moving trucks were removed from the occupancy set before
moves were resolved, so a truck could enter another mover's cell before that
mover was found to be blocked and stayed put. The fix starts with every truck's
current cell occupied; an accepted mover removes its old cell and claims its
target, while a blocked mover simply leaves its cell occupied. Two unit tests in
`tests/test_env.py` pin this down: a blocked mover's cell cannot be entered, and
a following move never produces shared cells. All reported benchmark results
were produced after this fix.

## 6. Python digital twin (`coopcity/`)

| File | Role |
|---|---|
| `env.py` | `CityConfig`, `CoopCityEnv`, map parsing, dynamics, rewards, ASCII render |
| `baselines.py` | random policy, nearest-target greedy heuristic, and centralised reservation-greedy planner |
| `mappo.py` | compact PyTorch MAPPO/IPPO: categorical actors, critic(s), categorical PPO, GAE |
| `happo.py` | compact PyTorch HAPPO: per-agent categorical actors, global state critic, sequential multi-agent PPO updates |
| `qmix.py` | compact PyTorch QMIX/VDN: per-agent Q-networks, monotonic mixer, replay buffer, target networks |
| `train.py` | PPO and value-based training loops, deterministic evaluation, checkpointing, plots |
| `stats.py` | dependency-free robust evaluation statistics: IQM, bootstrap CIs, probability of improvement, performance profiles, thresholds |

API:

```python
from coopcity import CoopCityEnv, CityConfig

env = CoopCityEnv(CityConfig(seed=0))
obs, state = env.reset(seed=0)          # obs: (3, 35), state: (110,)
obs, state, rewards, dones, info = env.step(actions)
```

`info` contains `step`, `delivered`, `blocked`, `invalid`, `remaining_demand`,
`initial_demand`, `success`, `agent_positions`, `cargo` and `demand`, plus
episode-level coordination telemetry: per-step `redundant_shop_visits` and
`delivered_by_agent`, and cumulative `blocked_moves`, `invalid_actions`,
`episode_redundant_shop_visits` and `episode_delivered_by_agent`. A redundant
visit is a movement that ends on a shop with zero remaining demand before
interactions resolve; evaluation reports blocked moves, redundant visits and
delivery imbalance (max minus min crates delivered across trucks). These
telemetry fields do not alter dynamics or the Unity parity contract.

### MAPPO / IPPO trainer

- Categorical actor MLP: `35 → 128 → 128 → 6` with tanh activations and
  orthogonal initialization.
- MAPPO: one centralised critic `110 → 128 → 128 → 1` (V(s)) shared by all
  agents; per-agent actors by default (`--share-actor` uses one actor).
- IPPO: one local critic per agent on its 35-float observation, no global state
  or agent ID; per-agent actors.
- GAE with `gamma=0.99`, `lambda=0.95`, PPO clip `0.2`, `vf_coef=0.5`,
  `ent_coef=0.01`, 4 epochs, minibatch 256, rollout 256 steps, `lr=3e-4`,
  gradient norm clip `0.5`.
- Evaluation uses argmax actions (deterministic) on held-out reset seeds.

### HAPPO trainer (M5)

- `--algo happo` trains Heterogeneous-Agent PPO (Kuba et al., ICLR 2022) with
  the same rollout, evaluation and checkpoint contract as MAPPO/IPPO.
- Per-agent categorical actors (`35 → 128 → 128 → 6`; or `37` on heterogeneous
  fleets) and one global state-value critic (`state_dim → 128 → 128 → 1`).
  Actors are never parameter-shared.
- Shared team GAE advantages are computed from the global critic and
  normalised over the rollout. Each update draws a random permutation of
  agents and sets the multi-agent factor `M = A`. Agents are updated
  sequentially: agent `i_m` maximises the PPO-clip surrogate
  `min(ratio * M, clip(ratio, 1±eps) * M)` with its own Adam optimizer and
  entropy bonus; after the update, the factor is multiplied by that agent's
  new/old policy ratio over the whole rollout before moving to agent `i_{m+1}`.
- Optional conservative action masking (`--mask-actions`,
  `HAPPOConfig.mask_actions`) masks logits during acting, minibatch updates
  and the prefix-ratio recomputation used to propagate `M`.
- The global critic is updated after all actor updates with the same PPO epochs
  and minibatches. `HAPPO.update(..., order=...)` accepts an explicit agent
  permutation for tests and diagnostics; production training draws one
  permutation uniformly at random per update.
- Checkpoints store `agent_type="happo"`, actors and critic state dicts and
  `HAPPOConfig`; `HAPPO.from_checkpoint` mirrors the other agents.

### QMIX / VDN trainer

- Per-agent Q-networks: `35 → 128 → 128 → 6` with ReLU activations and
  orthogonal initialization; `--algo vdn` uses an additive mixer
  `Q_tot = Σ_i Q_i`, `--algo qmix` uses a state-conditioned monotonic
  hyper-network mixer.
- QMIX mixing weights are positive and normalised by softmax (over agents in
  the first layer, over mixer units in the second), preserving
  `∂Q_tot/∂Q_i ≥ 0` while bounding `Q_tot` to the scale of agent utilities.
  Unnormalised `abs` weights diverged on this task during pilots.
- Off-policy training: circular replay buffer (50k), batch 64, double-Q targets,
  hard target syncs every 200 gradient steps, linear epsilon anneal 1.0 → 0.05
  over 50k environment steps, one gradient step every 4 env steps after a 2k
  warmup, Adam `lr=1e-4`, gradient norm clip 10.
- Shared evaluation and checkpointing path with MAPPO: public `act(obs, state,
  deterministic)` and `QMIX.from_checkpoint(...)`.

### City presets and sweep knobs

`make_lattice_map(blocks)` builds the square lattice family behind the default
map: side `3 * blocks`, road rows/columns `1, 4, 7, ...`, border and 2x2
building blocks as walls. `blocks=4` is byte-identical to `DEFAULT_MAP`.
`CITY_PRESETS` places entities and starts on road intersections:

| Preset | Grid | Agents | Factories | Shops | Max steps | Obs dim (default config) |
|---|---:|---:|---:|---:|---:|---:|
| `small` | 9x9 | 2 | 2 | 2 | 100 | 24 |
| `default` | 12x12 | 3 | 3 | 4 | 120 | 35 |
| `large` | 15x15 | 4 | 4 | 5 | 180 | 43 |
| `xlarge` | 18x18 | 5 | 5 | 6 | 240 | 51 |

- `--preset {small,default,large,xlarge}` in `coopcity.train` selects a preset;
  observation size, global-state size and network input layers follow the
  preset automatically.
- `--no-context-features` sets `CityConfig.context_features=False`, which
  zeroes the four context flags and two nearest-target offset entries (indices
  3–8 for the default config). This matches the information content of the
  earlier 29-float observation while keeping the network input width fixed; it
  is an observation-only ablation (dynamics and rewards are unchanged).
- `--shaping-coef`, `--capacity`, `--shop-demand-min` and `--shop-demand-max`
  expose reward shaping and task pressure without code changes.
- Presets, context ablation and sweeps are Python-twin research knobs; the
  Unity project stays on the default 12x12 map/3-agent configuration and the
  Unity-facing `greedy_action` heuristic is unchanged.

`scripts/run_sweeps.py` runs and reports three suites with the same 1,500
updates x 256 steps = 384,000 environment steps per seed and 50 held-out
deterministic evaluation episodes as the main benchmark:

| Suite | Conditions | Algorithms | Seeds |
|---|---|---|---|
| Shaping | coefficient `{0.0, 0.01, 0.03, 0.05}`; context ablation (MAPPO, `0.01`/`0.03`) | MAPPO, IPPO | 0–4 |
| Capacity/demand | capacity `{1, 2, 3}` x demand `{1–2, 1–3, 1–5}` | MAPPO, IPPO | 0–2 |
| Scaling | presets `small`, `default`, `large`, `xlarge` | MAPPO, IPPO, QMIX (`xlarge`: MAPPO, IPPO) | 0–2 |

Default points reuse the main-benchmark checkpoints. Because rewards include
shaping and larger/harder settings change the achievable total return,
sweep conditions are compared on success, delivered fraction and steps as well
as return. Reports are written to `benchmarks/SWEEPS.md`,
`benchmarks/sweep_results.json` and `benchmarks/python_sweeps.png`.

### Heterogeneous fleets and dynamic demand (M4-lite)

Two Python-twin research knobs extend the task beyond the static homogeneous
fleet while keeping the default 12x12 configuration bit-identical (same
`DEFAULT_MAP`, 35-float observation, 110-float global state, rewards, and
Unity contract):

- **Heterogeneous fleet** (`CityConfig.agent_capacities`,
  `CityConfig.agent_speeds`; CLI `--agent-capacities`, `--agent-speeds`):
  empty tuples preserve the homogeneous defaults (every truck has
  `capacity` and speed 1). Supplying per-agent tuples enables a fleet where
  each truck has its own pickup capacity and straight-line speed. A move
  action advances a truck up to its speed in the chosen direction; it stops
  before the first wall, out-of-bounds cell, or currently occupied cell.
  Only a move that enters no cell at all is penalised as blocked (identical
  to the one-cell rule when all speeds are 1). Cargo observations normalise
  each truck's load by its own capacity. Two observation features are
  appended: `own_capacity / max_capacity` and `own_speed / max_speed`, so a
  heterogeneous default-layout fleet has a 37-float observation per truck
  and a 116-float global state (for 3 trucks). The conservative
  `action_mask` is extended accordingly: a higher-index truck's move is
  masked if its first target lies anywhere on a lower-index truck's possible
  straight-line path, or if its own possible path crosses a lower-index
  truck's first target. This keeps the zero-penalty product-set guarantee for
  mixed speeds while staying conservative.
- **Dynamic demand** (`CityConfig.demand_arrival_interval`,
  `demand_arrival_waves`, `demand_arrival_min`, `demand_arrival_max`; CLI
  `--demand-arrival-*`): zero waves preserves static demand. With waves > 0,
  the total crates for each additional wave are pre-sampled at reset,
  uniformly between min and max, and distributed uniformly at random across
  shops. A wave arrives after the interactions of step
  `wave_index * interval` (the last arrival must occur before `max_steps`).
  `initial_demand` and `remaining_demand` include not-yet-arrived crates
  (`pending_demand`, exposed in `info` along with `active_demand`, `arrived`
  and `arrival_waves_seen`); an episode can finish only when all waves have
  arrived and all demand is delivered. Demand observations are normalised by
  the worst-case per-shop demand
  `shop_demand_max + waves * demand_arrival_max`. Diagnostics use the
  per-step `delivered_by_shop` telemetry so demand arrivals are not mistaken
  for negative deliveries, and reset a shop's service time when a wave
  re-opens it.

`greedy_action` is deliberately unchanged and remains the Unity
`DeliveryAgent.Heuristic` reference; `reservation_greedy_action` uses each
truck's own capacity. These knobs are Python-only research additions and do
not alter the Unity scene or its default parity contract.
`scripts/run_m4_lite.py` trains and compares MAPPO/IPPO/QMIX (seeds 0-2,
1,500 updates x 256 steps, 50 held-out deterministic episodes) on four
conditions: `default` (reusing main checkpoints), `hetero` (capacities
1/2/3, speeds 2/1/1), `dynamic` (two waves at steps 30 and 60 adding 1-2
crates each) and `hetero_dynamic` (both), plus random, greedy and
reservation-greedy baselines. Reports are written to `benchmarks/M4_LITE.md`,
`benchmarks/m4_results.json` and `benchmarks/python_m4.png`.

`scripts/run_happo.py` reuses those conditions and non-HAPPO checkpoints to
evaluate HAPPO alongside MAPPO/IPPO/QMIX with the same protocol: 12 new HAPPO
runs (4 conditions x seeds 0-2) are trained in `runs/m5_happo/` and the report
is written to `benchmarks/HAPPO.md`, `benchmarks/happo_results.json` and
`benchmarks/python_happo.png`. The `default` condition reuses the main
benchmarks for MAPPO/IPPO/QMIX, and the other conditions reuse the M4-lite
checkpoints, so all methods see identical evaluation episodes within a
condition.

### Action masking and legality

`coopcity/masking.py` adds a read-only legality layer over the unchanged
6-action space:

- `action_mask(env)` returns a boolean `(num_agents, 6)` matrix that is a
  pure function of the current environment state.
- Rules: stay (0) is always legal; a move (1–4) is legal only into an
  in-bounds walkable cell not currently occupied by another truck; if two or
  more trucks could enter the same currently-empty cell, only the
  lowest-index adjacent truck keeps that move (all others are masked out);
  interact (5) is legal only at a factory with `cargo < capacity` or at a shop
  with `cargo > 0` and remaining demand > 0.
- Product-set guarantee: if every truck chooses from its mask in the same
  step, no blocked-move or invalid-action penalty occurs, regardless of the
  seeded random movement-resolution order. The guarantee is conservative: a
  jointly legal coordinated move can be rejected when a lower-index truck
  could have entered the contested cell but chose to stay, and post-hoc
  stay-fallback masking can therefore degrade a centralised planner such as
  `reservation_greedy_action`.
- Training integration: `--mask-actions` sets `MAPPOConfig.mask_actions` /
  `HAPPOConfig.mask_actions` / `QMIXConfig.mask_actions`. MAPPO/IPPO (and
  HAPPO, including its prefix-ratio recomputation) mask logits before sampling and in
  every PPO update path (shared or per-agent actor), recording masks in the
  rollout buffer and rejecting mixed masked/unmasked batches; QMIX/VDN apply
  masked epsilon-greedy exploration and mask the next-action maximisation in
  double-Q targets, storing next-state masks in replay. `evaluate_agent`
  accepts an explicit `mask_actions` override (`None` follows the checkpoint
  config). `masked_actions` / `masked_policy` provide a stay-fallback wrapper
  for baselines.
- The mask is Python-only research infrastructure: it does not change
  dynamics, rewards, observations or the Unity action branch, and
  `greedy_action` is deliberately unchanged to preserve `DeliveryAgent.Heuristic`
  parity. `scripts/run_masking.py` reports unmasked vs test-time-masked vs
  masked-trained policies and masked/unmasked baselines on the main protocol
  (default task, seeds 0–2, 50 held-out episodes), writing
  `benchmarks/MASKING.md`, `benchmarks/masking_results.json` and
  `benchmarks/python_masking.png`.

### Coordination diagnostics 2.0

`coopcity/diagnostics.py` wraps the unmodified environment with read-only
rollout analysis; the Unity parity contract is unchanged. Per episode it
records:

- **Deadlock / stall flags** (window default 20 steps): `stalled` = no
  delivery for at least the window (or no delivery in the whole episode);
  `frozen` = no truck moved and no delivery for the window; `state_cycle` =
  the `(positions, cargo, demand)` state repeats; `deadlock` = any of those.
  These are heuristic diagnostic flags, not proofs: long delivery gaps can be
  travel time on the grid and a state repeat can be a single stay step.
- **Congestion heatmaps**: per-cell truck occupancy after each step and per-cell
  blocked-move attempts (failed moves 1–4 whose target is in bounds); out-of-
  bounds attempts are counted in totals but not in the heatmap.
- **Per-shop service time**: first step at which each shop's demand reaches
  zero, fulfilled/unfulfilled episode counts, mean/median service step and mean
  delivered crates per shop.
- **Hoarding**: end-of-episode cargo (`hoarding = end_cargo > 0`), pickups,
  cargo-steps, average cargo hold steps (`cargo_steps / pickups`), pickup
  utilisation (`delivered / pickups`). Cargo conservation
  (`pickups == delivered + end_cargo`) is asserted by tests.
- **Delivery Gini**: Gini coefficient of crates delivered per truck; defined
  as `0` when total deliveries are zero (matching `delivery_imbalance`).
- **Telemetry export**: per-step records with actions, positions, cargo,
  demand, remaining demand, reward, deliveries, pickups, blocked/invalid
  counts and redundant shop visits. `scripts/analyze_runs.py` writes the
  aggregate report and JSON (including a per-policy first-episode telemetry
  sample) and can export every evaluated episode with `--telemetry-dir`.

### Benchmark statistics and reliability

- `stats.py` implements dependency-free robust summaries used by
  `scripts/run_benchmarks.py`: interquartile mean (mean of observations between
  the 25th and 75th percentiles, inclusive, matching rliable's IQM), percentile
  bootstrap 95% confidence intervals (10,000 resamples with a fixed seed),
  Mann–Whitney probability of improvement, pairwise bootstrap CIs for
  differences in mean and IQM, single-task performance profiles (fraction of runs
  at or above a return threshold), and steps-to-threshold sample efficiency.
- Unit of observation: training seeds (`n=10`) for learned policies, using each
  seed's mean over 50 held-out evaluation episodes; held-out evaluation episodes
  (`n=50`) for training-free baselines. Evaluation seeds are shared across
  algorithms, so per-seed scores are paired, but pairwise bootstrap comparisons
  resample each algorithm's seeds independently (conservative relative to paired
  resampling).
- Compute matching: all learned policies use 384,000 environment steps per seed
  (3.84M total across 10 seeds). Because PPO epochs and off-policy QMIX/VDN
  updates differ in cost, the report also records optimizer steps
  (derived for PPO from epochs/minibatches; recorded gradient steps for
  QMIX/VDN), wall-clock seconds and throughput per seed, mean held-out eval
  return over training, and steps/time to reach fixed return thresholds
  (10, 11, 12). Wall-clock is measured locally while runs share an 8-core CPU,
  so timings are indicative rather than a hardware benchmark.
- With 10 seeds, IQM and trimmed summaries remain approximate; the benchmark
  reports both t-intervals and bootstrap intervals and does not claim
  significance for overlapping intervals.

## 7. Unity project (`unity/CoopCity/`)

### Components

| File | Role |
|---|---|
| `Assets/Scripts/CityConfig.cs` | Serialized hyperparameters, map, entity coordinates, observation size |
| `Assets/Scripts/CityGrid.cs` | Map parsing, walkability, entity lookup, grid ↔ world conversion |
| `Assets/Scripts/CityEnvController.cs` | City state, demand sampling, `SimpleMultiAgentGroup`, shared rewards, episode end |
| `Assets/Scripts/DeliveryAgent.cs` | ML-Agents `Agent`: 35-float observations, 6 discrete actions, reward, heuristic, visuals |
| `Assets/Scripts/CoopCityHUD.cs` | IMGUI overlay for manual play |
| `Assets/Editor/CoopCitySceneBuilder.cs` | `CoopCity > Build Demo Scene` and standalone build menu |

### Lifecycle

1. `CityEnvController.Awake` (or its first lazy `EnsureInitialized` call from an
   agent) parses the map (`CityGrid`), creates the `SimpleMultiAgentGroup`,
   seeds a `System.Random` from `config.seed`, and samples the first demand
   vector.
2. Each `DeliveryAgent.Initialize` registers with the controller and group and
   sets `MaxStep = 0` (episode length is controller-managed).
3. `OnEpisodeBegin` places the truck at `Starts[AgentIndex]`, empties cargo and
   updates the cargo visual.
4. Every decision period, ML-Agents calls `CollectObservations` then
   `OnActionReceived` on all trucks. The controller counts actions; after all
   trucks have acted it advances `StepCount` and, if needed, awards the
   completion bonus, samples new demand and calls `Group.EndGroupEpisode()`.
5. `SimpleMultiAgentGroup` distributes all accumulated group reward to each
   agent's trajectory for PPO training.

### Scene construction

The repository intentionally contains no binary scene or prefab assets. Run
`CoopCity > Build Demo Scene` once in the Unity editor. The editor script
creates primitives for roads, buildings, factory pads/chimneys, shop pads/signs,
trucks with cargo cubes, camera, light and HUD, wires `BehaviorParameters` and
`DecisionRequester`, saves `Assets/Scenes/CoopCity.unity`, and writes generated
materials to `Assets/Materials/`.

To speed up training, raise `Time.timeScale` (e.g., 5–10) or reduce
`CityConfig.moveDuration` in the editor; the decision semantics are one action
per decision, so visual interpolation does not affect reward timing.

### ML-Agents configuration

`config/coopcity_ppo.yaml` trains the `CoopCityTruck` behavior with PPO
(`batch_size=1024`, `buffer_size=10240`, `lr=3e-4`, `gamma=0.99`,
`hidden_units=128`, `num_layers=2`, `time_horizon=64`, `max_steps=2e6`).
Because the group reward is used, all trucks share one behavior and one team
objective. The matching Python trainer is `mlagents==1.1.0` (with
`mlagents-envs==1.1.0`), which needs Python 3.10 and ships the `mlagents-learn`
entry point.

## 8. Parity checklist and known differences

| Aspect | Python twin | Unity project | Status |
|---|---|---|---|
| Map, entity cells, starts | yes | yes (same constants) | identical |
| Observation order/features | 35 floats | 35 floats | identical by construction |
| Action indices | 0–5 | 0–5 | identical |
| Reward terms and coefficients | yes | yes | identical |
| Episode horizon / completion bonus | yes | yes | identical |
| Demand sampling | `numpy.default_rng(seed)` | `System.Random(seed*1009+17)` | same distribution, different RNG stream |
| Move conflict resolution | sequential in seeded random order; no overlap | sequential in agent execution order; no overlap | **intentional runtime difference** |
| Manual play | simple greedy (`greedy_action`) | `DeliveryAgent.Heuristic` | same greedy rule |
| Reservation greedy | yes (Python-only centralised baseline) | no | not part of the Unity manual-play heuristic |

The project targets Unity 2023.2 (`ProjectVersion.txt` names `2023.2.13f1`,
matching ML-Agents 3.0.0, whose package requires Unity 2023.2 or newer).
The Python twin is covered by unit tests (`tests/`) and generates the committed
benchmark results. The Unity scripts were authored against ML-Agents 3.0.0 but
could not be compiled in the authoring environment because Unity is not
installed there. First-open verification steps are listed in the repository
README; compiling the project and running a short ML-Agents training smoke test
is the first Unity milestone.
