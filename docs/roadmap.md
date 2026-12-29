# Roadmap and portfolio notes

## Status

- **M0 — Python digital twin (done).** Environment, baselines (random, greedy
  and reservation greedy), MAPPO/IPPO, QMIX/VDN, coordination telemetry, 55
  tests, 10-seed benchmarks with t and bootstrap confidence intervals, IQM,
  performance profiles, compute-matched comparisons and plots.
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
- **M5 — More algorithms (partially done).** QMIX/VDN on the discrete twin are
  implemented with a normalised monotonic mixer, replay buffer and a 10-seed
  benchmark: QMIX return `13.06 ± 0.24` (bootstrap 95% CI `[12.89, 13.18]`,
  IQM `13.09 [13.04, 13.21]`), VDN `12.58 ± 0.43` (median `12.77`), with 99.2%
  and 97.4% success and the shortest episodes (`45.9`/`50.7` steps). QMIX beats
  MAPPO on mean (`+1.08`, 95% bootstrap CI `[0.28, 2.45]`) and IQM
  (`+0.44 [0.23, 0.93]`) while using ~2.8× the wall-clock per environment step;
  MAPPO vs IPPO is not resolved (`+0.23`, CI `[−1.35, +1.56]`). HAPPO for
  heterogeneous fleets, MA-POCA in Unity (built into ML-Agents) and continuous
  steering controllers for MADDPG/MATD3 remain.
- **M6 — Hierarchical coordination.** A dispatcher assigns shops to trucks
  while low-level policies navigate; compare against flat MAPPO and greedy
  dispatch.
- **M7 — Visual observations.** Add a local grid/ray sensor in Unity and
  compare sample efficiency with the structured vector observation.

## Immediate next experiments

1. **Seeds and budget for MAPPO/IPPO (done, 10 seeds).** Current protocol:
   10 seeds × 1,500 updates (384k environment steps per seed) with two-sided
   95% t-intervals, 10,000-resample bootstrap CIs, IQM, per-seed distributions
   and performance profiles in `benchmarks/RESULTS.md` and
   `benchmarks/python_reliability.png`. MAPPO's mean (`11.97 ± 1.94`) is
   depressed by one failing seed (seed 8, return `6.21`); its median/IQM is
   `12.64`, vs IPPO's `12.35`/`12.18` (seeds 1 and 5 weak). MAPPO vs IPPO is
   not separated (`+0.23` mean, CI `[−1.35, +1.56]`), while QMIX is clearly
   ahead of both. More seeds matter less now than varying the environment
   (shaping, capacity/demand, map/agent scale).
2. **Ablate shaping (knobs in place).** Compare shaping coefficients `0.0`,
   `0.01`, `0.03`, and `0.05` with and without the context flags. The
   qualitative finding so far is that too-weak shaping makes "stay" a local
   optimum for PPO. `coopcity.train` accepts `--shaping-coef` and
   `--no-shaping`; the full sweep is still to run.
3. **Capacity/demand sweep (knobs in place).** Capacity `{1, 2, 3}` × demand
   `{1–2, 1–3, 1–5}` to find where coordination pressure makes the centralised
   critic matter. `coopcity.train` accepts `--capacity`, `--shop-demand-min`
   and `--shop-demand-max`; the sweep itself is still to run.
4. **Coordination metric (done).** The Python twin tracks per-agent deliveries,
   blocked moves, invalid actions and redundant shop visits (moving onto a shop
   whose demand is already zero); evaluation aggregates these plus delivery
   imbalance (max − min crates delivered across trucks) with 95% CIs in
   `benchmarks/RESULTS.md` and `python_coordination.png`. These are read-only
   telemetry and do not change dynamics or reward. 10-seed results: learned
   policies make more blocked moves than greedy/reservation greedy (QMIX 4.10,
   VDN 11.97, IPPO 13.24, MAPPO 18.45 vs greedy 0.80, reservation 0.00; MAPPO
   is inflated by its failing seed 8), while QMIX/VDN balance deliveries much
   better across trucks (imbalance 2.37 and 1.93 vs MAPPO 4.02, IPPO 5.71,
   reservation 0.88). QMIX/VDN still record invalid interactions (0.74/2.96)
   and redundant shop visits (4.30/3.88) per episode; PPO variants record zero
   invalid interactions. QMIX has the lowest blocked-move count among learned
   policies.
5. **Greedy baseline improvement (done).** `reservation_greedy_action` adds
   shop-demand/factory reservations, priority move planning and corridor
   yielding to the simple greedy rule. It reaches 100% delivery and success
   with zero blocked moves across the 50 evaluation seeds (return 14.03, 57.7
   steps), beating all learned policies on completion while the learned
   policies remain faster. Next: ablate each mechanism (reservations vs
   yielding) and test on larger maps where centralised planning becomes
   harder.

## Resume / interview framing

**One-line summary:** Built a Unity ML-Agents cooperative city-logistics
simulation and a matching Python digital twin for reproducible multi-agent RL
research, including from-scratch MAPPO/IPPO, QMIX/VDN, tests and multi-seed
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
  clipping, advantage normalisation; IPPO and off-policy QMIX/VDN baselines with
  a normalised monotonic mixer, replay buffer and target networks; deterministic
  evaluation on held-out seeds; diagnosed the "policy collapses to staying"
  local optimum and fixed it with context features, pickup reward and
  target-set shaping.
- **Rigor:** 55 unit tests (including statistics/reporting and static
  Unity↔Python spec parity checks), fixed seeds, separated training/evaluation
  seeds, 10-seed benchmarks with t and bootstrap confidence intervals, IQM,
  performance profiles and compute-matched comparisons; baselines (random,
  greedy and centralised reservation greedy), limitations and reproduction
  commands documented in the repo.
- **Communication:** README explains setup, environment math, commands,
  results and failure modes; `docs/research.md` situates the project in the
  MARL/Unity landscape.

Possible interview question to prepare for: *"Does the centralised critic help
here?"* Answer: not demonstrably at 10 seeds. MAPPO has a higher median/IQM
(`12.64`/`12.64`) than IPPO (`12.35`/`12.18`) and slightly higher mean
(`11.97` vs `11.74`), but both have weak seeds (MAPPO seed 8 return `6.21`,
IPPO seeds 1 and 5 at `8.35` and `10.50`) and the pairwise mean difference is
`+0.23` (95% bootstrap CI `[−1.35, +1.56]`, `P = 0.61`). The default local
35-float observation is already close to fully observed, so the centralised
critic adds little on this map; the capacity/demand and map-scaling sweeps
should test whether that changes when coordination pressure rises. A second
useful question is *"Did value factorisation beat MAPPO?"* Answer: yes on this
benchmark — QMIX beats MAPPO by `+1.08` mean (95% bootstrap CI `[0.28, 2.45]`)
and `+0.44` IQM (`[0.23, 0.93]`), ranks first among learned policies
(`13.06`, 99.2% success, `45.9` steps), and beats VDN by `+0.48` mean. QMIX
needed softmax-normalised monotonic mixing weights to avoid the multiplicative
`abs`-weight divergence seen in pilots; it is ~2.8× slower in wall-clock per
environment step than MAPPO and records more invalid interactions/redundant
visits, while achieving much better delivery balance across trucks. The
reservation-greedy planner still returns more (`14.03`, IQM `14.00`) and
completes 100% of episodes, though QMIX is faster per episode.
