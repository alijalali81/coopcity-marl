# Roadmap and portfolio notes

## Status

- **M0 — Python digital twin (done).** Environment, baselines (random, greedy
  and reservation greedy), MAPPO/IPPO, QMIX/VDN, coordination telemetry, 37
  tests, 5-seed benchmarks with 95% confidence intervals and plots.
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
  implemented with a normalised monotonic mixer, replay buffer and a 5-seed
  benchmark: QMIX return `12.95 ± 0.28` (`[12.55, 13.34]`), VDN `12.78 ± 0.11`
  (`[12.62, 12.94]`), both overlapping MAPPO's `[12.35, 12.93]`, with 98.4%
  and 99.6% success and shorter episodes (~48 steps). HAPPO for heterogeneous
  fleets, MA-POCA in Unity (built into ML-Agents) and continuous steering
  controllers for MADDPG/MATD3 remain.
- **M6 — Hierarchical coordination.** A dispatcher assigns shops to trucks
  while low-level policies navigate; compare against flat MAPPO and greedy
  dispatch.
- **M7 — Visual observations.** Add a local grid/ray sensor in Unity and
  compare sample efficiency with the structured vector observation.

## Immediate next experiments

1. **Seeds and budget for MAPPO/IPPO (done, extend if scaling).** Current
   protocol: 5 seeds × 1,500 updates (384k environment steps) with two-sided
   95% t-intervals in `benchmarks/RESULTS.md`. MAPPO's return interval sits
   above greedy's and below reservation greedy's, but overlaps IPPO's because
   of one weak IPPO seed. Extending to 10+ seeds and plotting per-seed
   distributions is the natural next step when new maps or budgets are added.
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
   telemetry and do not change dynamics or reward. First results: the learned
   policies make more blocked moves than greedy/reservation greedy (MAPPO
   4.15, QMIX 5.58, VDN 7.12, IPPO 18.12 vs greedy 0.80, reservation 0.00),
   while QMIX/VDN balance deliveries much better across trucks (imbalance 2.47
   and 2.04 vs MAPPO 4.58, IPPO 5.68, reservation 0.88). QMIX/VDN still record
   invalid interactions (1.06/2.21) and redundant shop visits (4.70/3.84) per
   episode; PPO variants record zero invalid interactions.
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
- **Rigor:** 37 unit tests (including static Unity↔Python spec parity checks),
  fixed seeds, separated training/evaluation seeds, 5-seed benchmarks with
  95% confidence intervals, baselines (random, greedy and centralised
  reservation greedy), limitations and reproduction commands documented in the
  repo.
- **Communication:** README explains setup, environment math, commands,
  results and failure modes; `docs/research.md` situates the project in the
  MARL/Unity landscape.

Possible interview question to prepare for: *"Why does MAPPO beat IPPO here?"*
Answer with the partially observable, shared-reward nature of the task: the
centralised critic sees the global demand/positions and can assign credit for a
delivery that followed several pickups and teammate actions, while each IPPO
critic only sees its own local view. Also note the caveat: with 5 seeds and a
small map, the 95% return intervals still overlap and one weak IPPO seed drives
most of the gap, so this is a provisional benchmark rather than a broad
empirical claim. A second useful question is *"Did value factorisation beat
MAPPO?"* Answer: QMIX and VDN matched MAPPO on return and were slightly faster,
with 95% intervals overlapping heavily; QMIX needed softmax-normalised
monotonic mixing weights to avoid the multiplicative `abs`-weight divergence
seen in pilots, and both value-based policies produced more balanced deliveries
across trucks but spent more invalid interactions/redundant visits. With five
seeds this supports "competitive", not "better".
