# Roadmap and portfolio notes

## Status

- **M0 — Python digital twin (done).** Environment, baselines, MAPPO/IPPO,
  tests, multi-seed benchmark and plots.
- **M1 — Unity scene and manual play (implemented, needs first Unity open).**
  Procedural scene builder, ML-Agents agents, group rewards, HUD, YAML config.
- **M2 — Unity ML-Agents training smoke test.** Run `mlagents-learn` for
  ~100k steps, confirm the trucks pick up and deliver, and record TensorBoard
  curves in `benchmarks/unity_ppo_*`.
- **M3 — Sim-to-sim parity.** Evaluate a Unity-trained `.onnx` policy in the
  Unity build and, via the observation/reward spec, replay deterministic
  action sequences in the Python twin. Document any differences caused by
  execution order on contested cells (sequential versus seeded random-order move
  resolution in the Python twin).
- **M4 — Richer city/manufacturing.** Multi-step production (parts → assembly
  → goods), warehouses as intermediate storage, multiple goods types,
  heterogeneous truck capacities/speeds, dynamic demand arrivals.
- **M5 — More algorithms.** QMIX/VDN on the discrete twin; HAPPO for
  heterogeneous fleets; MA-POCA in Unity (built into ML-Agents); continuous
  steering controllers for MADDPG/MATD3.
- **M6 — Hierarchical coordination.** A dispatcher assigns shops to trucks
  while low-level policies navigate; compare against flat MAPPO and greedy
  dispatch.
- **M7 — Visual observations.** Add a local grid/ray sensor in Unity and
  compare sample efficiency with the structured vector observation.

## Immediate next experiments

1. **Seeds and budget for MAPPO/IPPO.** Current protocol: 3 seeds × 1,500
   updates (384k environment steps). Extend to 5 seeds and report confidence
   intervals, not only mean ± std.
2. **Ablate shaping.** Compare shaping coefficients `0.0`, `0.01`, `0.03`, and
   `0.05` with and without the context flags. The qualitative finding so far is
   that too-weak shaping makes "stay" a local optimum for PPO.
3. **Capacity/demand sweep.** Capacity `{1, 2, 3}` × demand `{1–2, 1–3, 1–5}`
   to find where coordination pressure makes the centralised critic matter.
4. **Coordination metric.** Besides total return and success, measure
   redundant trips (two trucks visiting the same empty shop), blocked moves per
   episode, and delivery imbalance across trucks.
5. **Greedy baseline improvement.** The current greedy rule targets the nearest
   factory/shop without reservation, so trucks occasionally block each other.
   Add a simple reservation heuristic and report it as a stronger classical
   baseline.

## Resume / interview framing

**One-line summary:** Built a Unity ML-Agents cooperative city-logistics
simulation and a matching Python digital twin for reproducible multi-agent RL
research, including from-scratch MAPPO/IPPO training, tests and multi-seed
benchmarks.

Talking points:

- **Environment design:** turned a city-builder/manufacturing idea into a
  compact POMDP-like cooperative task with shared rewards, capacity limits,
  contention and stochastic demand; wrote the exact observation/action/reward
  contract and kept two runtimes in sync.
- **Unity engineering:** procedural C# scene generation with editor tooling,
  primitives-only assets, ML-Agents `Agent` + `SimpleMultiAgentGroup` group
  rewards, discrete action branches, heuristic fallback for manual play, HUD
  and standalone build path for `mlagents-learn`.
- **RL implementation:** categorical MAPPO with centralised critic, GAE, PPO
  clipping, advantage normalisation; IPPO baseline; deterministic evaluation on
  held-out seeds; diagnosed the "policy collapses to staying" local optimum and
  fixed it with context features, pickup reward and target-set shaping.
- **Rigor:** 24 unit tests (including static Unity↔Python spec parity checks),
  fixed seeds, separated training/evaluation seeds,
  baselines (random + greedy heuristic), limitations and reproduction commands
  documented in the repo.
- **Communication:** README explains setup, environment math, commands,
  results and failure modes; `docs/research.md` situates the project in the
  MARL/Unity landscape.

Possible interview question to prepare for: *"Why does MAPPO beat IPPO here?"*
Answer with the partially observable, shared-reward nature of the task: the
centralised critic sees the global demand/positions and can assign credit for a
delivery that followed several pickups and teammate actions, while each IPPO
critic only sees its own local view. Also note the caveat: with only 3 seeds and
a small map, this is a sanity-check benchmark, not a broad empirical claim.
