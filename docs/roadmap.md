# Roadmap and portfolio notes

## Status

- **M0 — Python digital twin (done).** Environment, baselines (random, greedy
  and reservation greedy), MAPPO/IPPO, QMIX/VDN, coordination diagnostics 2.0,
  action masking / legality study, M4-lite heterogeneous fleets and dynamic
  demand (`benchmarks/M4_LITE.md`), HAPPO implementation and study runner/
  reporter, 101 tests, 10-seed benchmarks with t and
  bootstrap confidence intervals, IQM, performance profiles, compute-matched
  comparisons and plots, plus completed shaping, capacity/demand and
  grid/agent scaling sweeps (19 conditions, `benchmarks/SWEEPS.md`).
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
- **M4 — Richer city/manufacturing (M4-lite done; full M4 planned).**
  **M4-lite** adds heterogeneous truck capacities/speeds and dynamic demand
  waves to the Python twin (`benchmarks/M4_LITE.md`). QMIX keeps 100% success
  on the heterogeneous fleet and 94% on the combined task, while MAPPO/IPPO
  collapse to 0% on the combined task; reservation greedy reaches 100% on
  `hetero`, 100% on `dynamic` and 74% on `hetero_dynamic`. Remaining full-M4
  items: multi-step production (parts → assembly → goods), warehouses as
  intermediate storage and multiple goods types.
- **M5 — More algorithms (HAPPO done).** QMIX/VDN on the discrete twin are
  implemented with a normalised monotonic mixer, replay buffer and a 10-seed
  benchmark: QMIX return `13.06 ± 0.24` (bootstrap 95% CI `[12.89, 13.18]`,
  IQM `13.09 [13.04, 13.21]`), VDN `12.58 ± 0.43` (median `12.77`), with 99.2%
  and 97.4% success and the shortest episodes (`45.9`/`50.7` steps). QMIX beats
  MAPPO on mean (`+1.08`, 95% bootstrap CI `[0.28, 2.45]`) and IQM
  (`+0.44 [0.23, 0.93]`) while using ~2.8× the wall-clock per environment step;
  MAPPO vs IPPO is not resolved (`+0.23`, CI `[−1.35, +1.56]`). **HAPPO**
  (`coopcity/happo.py`, `--algo happo`) is implemented with per-agent actors,
  a global critic and sequential multi-agent PPO updates; its 3-seed study
  (`benchmarks/HAPPO.md`) shows 100% on `default` (`12.80 ± 0.05`) and 92% on
  `dynamic` (`15.41 ± 0.40`, vs MAPPO 48%/IPPO 15.3%/QMIX 96%), but only
  18.7% on `hetero` and 6.7% on `hetero_dynamic` (QMIX 100%/94%). MA-POCA in
  Unity (built into ML-Agents) and continuous steering controllers for
  MADDPG/MATD3 remain.
- **M6 — Hierarchical coordination.** A dispatcher assigns shops to trucks
  while low-level policies navigate; compare against flat MAPPO and greedy
  dispatch.
- **M7 — Visual observations.** Add a local grid/ray sensor in Unity and
  compare sample efficiency with the structured vector observation.

**Next up:** M6 hierarchical coordination in the Python twin (dispatcher
assigns shops to trucks while low-level policies navigate), followed by the
joint-aware mask v2 / extra-seeds / demo refresh. Unity M1/M2/M3 and visual
M7 are skipped until the project can be opened in Unity 2023.2.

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
2. **Shaping and context ablation (done, 5 seeds).** Shaping coefficients
   `0.0`, `0.01`, `0.03`, `0.05` plus MAPPO with context features zeroed at
   `0.01` and `0.03` (`benchmarks/SWEEPS.md`). Findings: with context features,
   MAPPO reaches `12.64 ± 0.21` and 99.6% success at `0.03` (IPPO `11.38 ±
   1.60`, 90.8%); zero shaping leaves PPO at 33.2%/30.8% success; `0.05` raises
   return (`14.16`/`13.97`) but lowers success (95.2%/92.0%); without context
   features PPO collapses to staying (`−2.89`, 0% success at `0.03`, all
   episodes time out). Shaping strength and context are both load-bearing.
3. **Capacity/demand sweep (done, 3 seeds).** Capacity `{1, 2, 3}` × demand
   `{1–2, 1–3, 1–5}` for MAPPO/IPPO (`benchmarks/SWEEPS.md`). Capacity 2 is the
   best default (MAPPO 99.3% / IPPO 84.7% success at demand `1–3`); capacity 1
   collapses at demand `1–5` (IPPO 0%, MAPPO 35.3%); capacity 3 rescues demand
   `1–5` (MAPPO 78.0%, IPPO 58.0%) but learns less reliably at lower demand.
   The centralised critic gives MAPPO no consistent advantage over IPPO across
   capacity/demand cells, though MAPPO is more stable at capacity 2, demand
   `1–3`.
4. **Grid/agent scaling (done, 3 seeds).** Lattice presets `small` (9×9,
   2 agents), `default` (12×12, 3), `large` (15×15, 4), `xlarge` (18×18, 5)
   for MAPPO/IPPO plus QMIX up to `large`. All learned methods solve `small`
   (100% success). On `large`, QMIX keeps 97.3% success (return `15.52`) while
   MAPPO collapses (`−2.66`, 1.3%) and IPPO gets 12.7%. On `xlarge`, MAPPO
   reaches 31.3% and IPPO 10.0% success, far below reservation greedy (100%,
   return `22.27`). Scaling exposes a large robustness gap between value
   factorisation and PPO without context engineering.
5. **Coordination metric (done).** The Python twin tracks per-agent deliveries,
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
6. **Greedy baseline improvement (done).** `reservation_greedy_action` adds
   shop-demand/factory reservations, priority move planning and corridor
   yielding to the simple greedy rule. It reaches 100% delivery and success
   with zero blocked moves across the 50 evaluation seeds (return 14.03, 57.7
   steps), beating all learned policies on completion while the learned
   policies remain faster. Next: ablate each mechanism (reservations vs
   yielding) and test on larger maps where centralised planning becomes
   harder.
7. **Action masking / legality study (done, 3 seeds).** A conservative
   product-set legality mask (`coopcity/masking.py`) guarantees zero
   blocked/invalid penalties when every truck picks a legal action. Test-time
   masking alone is not a free win (MAPPO success 99.3% -> 96.0%, IPPO 84.7%
   -> 58.0%, QMIX 99.3% -> 97.3%), and post-hoc masking breaks reservation
   greedy's joint plan (14.03/100% -> 11.72/62%). Masked **training**
   (`--mask-actions`) improves every method: MAPPO `13.12 ± 0.01` / 100%
   success (37.5 steps), IPPO `13.34 ± 0.06` / 100%, QMIX `13.59 ± 0.19` /
   99.3%, all with zero blocked/invalid events (`benchmarks/MASKING.md`).
8. **Coordination diagnostics 2.0 (done, 10 seeds × 50 episodes).**
   `coopcity/diagnostics.py` + `scripts/analyze_runs.py` report deadlock/stall
   flags, congestion heatmaps, per-shop service time, hoarding, delivery Gini
   and per-step telemetry (`benchmarks/DIAGNOSTICS.md`, `diagnostics.json`,
   `python_diagnostics.png`). Findings: reservation greedy has zero
   deadlock/stall episodes; QMIX has the lowest learned deadlock rate (29.8%)
   and spatially spread congestion, versus MAPPO 36.6% (hotspots at `(9,2)`,
   `(6,8)`, `(3,8)`), VDN 51.4% (36.2% state cycles) and IPPO 62.0%. Delivery
   Gini: VDN `0.164 ± 0.031` and QMIX `0.203 ± 0.020` vs MAPPO `0.346 ± 0.079`
   and IPPO `0.498 ± 0.130` (reservation greedy `0.077 ± 0.059`, greedy
   `0.254`). Learned policies leave 2.9–4.0 crates in trucks at episode end
   (pickup utilisation 67–73%) vs reservation greedy 0.92 crates (89.8%);
   shops `(10,4)` and `(4,10)` are served first, `(10,7)` and `(7,10)` are
   bottlenecks.
9. **M4-lite heterogeneous fleets and dynamic demand (done, 3 seeds).**
   `scripts/run_m4_lite.py` compares `default`, `hetero` (capacities 1/2/3,
   speeds 2/1/1), `dynamic` (two waves at steps 30/60 adding 1–2 crates) and
   `hetero_dynamic` for MAPPO/IPPO/QMIX (384k steps, 50 held-out episodes;
   `benchmarks/M4_LITE.md`). QMIX is robust: 100% success / `13.41 ± 0.19` on
   `hetero` (39.7 steps), 96% / `16.15 ± 0.37` on `dynamic`, and 94% /
   `16.31 ± 0.68` on `hetero_dynamic` (75.1 steps vs reservation greedy 74% /
   `16.88` / 106.0 steps). MAPPO and IPPO fail on `hetero_dynamic` (0% both;
   returns `1.94` / `4.80`) and drop on `dynamic` (48.0% / 15.3%), showing
   shared-parameter PPO does not exploit fleet heterogeneity. The default
   12x12 configuration remains bit-identical (verified by deterministic
   snapshot hashes), and `greedy_action` is untouched for Unity parity.
10. **M5 HAPPO study (done, 3 seeds).** `coopcity/happo.py` and
    `scripts/run_happo.py` compare HAPPO against MAPPO/IPPO/QMIX on the four
    M4-lite conditions (`benchmarks/HAPPO.md`). HAPPO reaches 100% success /
    `12.80 ± 0.05` on `default` and 92% / `15.41 ± 0.40` on `dynamic` (far
    above MAPPO 48% and IPPO 15.3%, near QMIX 96%), but only 18.7% success on
    `hetero` and 6.7% on `hetero_dynamic` (MAPPO/IPPO 0% combined; QMIX
    100%/94%). Sequential per-agent PPO updates help when demand changes
    mid-episode but still fail to coordinate heterogeneous capacities/speeds;
    value factorization remains required for the combined task.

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
- **Rigor:** 101 unit tests (including statistics/reporting, masking,
  diagnostics, M4-lite, HAPPO and static
  Unity↔Python spec parity checks), fixed seeds, separated training/evaluation
  seeds, 10-seed benchmarks with t and bootstrap confidence intervals, IQM,
  performance profiles and compute-matched comparisons; baselines (random,
  greedy and centralised reservation greedy), limitations and reproduction
  commands documented in the repo.
- **Communication:** README explains setup, environment math, commands,
  results and failure modes; `docs/research.md` situates the project in the
  MARL/Unity landscape.
- **Sweeps and ablations:** 19-condition sweep study over shaping/context
  features, capacity/demand and map/agent scaling (`benchmarks/SWEEPS.md`);
  shows context features are essential, capacity 2 is the default sweet spot,
  and QMIX's advantage over PPO grows with map size.
- **Action masking:** implemented a product-set legality mask with proofs-as-
  tests of zero penalty events across PPO/QMIX training and evaluation;
  showed train-time masking beats post-hoc masking and that conservative
  per-agent masks can break a centralised planner's joint plan
  (`benchmarks/MASKING.md`).
- **Coordination diagnostics:** built diagnostics 2.0 (deadlock/stall/cycle
  flags, congestion heatmaps, per-shop service time, hoarding, Gini, telemetry
  export); identified PPO/VDN stall and cycling failure modes, chokepoint cells
  and leftover-cargo hoarding, and quantified QMIX/VDN's better delivery
  balance (`benchmarks/DIAGNOSTICS.md`).
- **Heterogeneity and dynamics (M4-lite):** added per-agent capacities/speeds
  with fleet observation features and mixed-speed legality masks, plus
  pre-sampled dynamic demand waves with pending-demand accounting and
  arrival-aware diagnostics; verified default bit-identical parity; showed
  QMIX stays robust (94–100% success) while PPO collapses on the combined
  task (`benchmarks/M4_LITE.md`).
- **HAPPO (M5):** implemented sequential heterogeneous-agent PPO from scratch
  with a propagated multi-agent ratio factor; HAPPO matches QMIX/MAPPO on the
  default task, rescues dynamic demand (92% vs MAPPO 48%/IPPO 15%), but still
  fails on heterogeneous fleets and the combined task (`benchmarks/HAPPO.md`).

Possible interview question to prepare for: *"Does the centralised critic help
here?"* Answer: not demonstrably at 10 seeds. MAPPO has a higher median/IQM
(`12.64`/`12.64`) than IPPO (`12.35`/`12.18`) and slightly higher mean
(`11.97` vs `11.74`), but both have weak seeds (MAPPO seed 8 return `6.21`,
IPPO seeds 1 and 5 at `8.35` and `10.50`) and the pairwise mean difference is
`+0.23` (95% bootstrap CI `[−1.35, +1.56]`, `P = 0.61`). The default local
35-float observation is already close to fully observed, so the centralised
critic adds little on this map; the capacity/demand sweep still shows no
consistent MAPPO-over-IPPO advantage when pressure rises, and on `large` PPO
degrades sharply while QMIX stays robust (97.3% success). A second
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
