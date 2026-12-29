#!/usr/bin/env bash
# Train MAPPO, IPPO, QMIX and VDN on CoopCity across seeds and rebuild benchmark artifacts.
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=(0 1 2 3 4 5 6 7 8 9)
if [[ -n "${SEEDS_OVERRIDE:-}" ]]; then
  read -r -a SEEDS <<< "${SEEDS_OVERRIDE}"
fi
ALGOS=(mappo ippo qmix vdn)
if [[ -n "${ALGOS_OVERRIDE:-}" ]]; then
  read -r -a ALGOS <<< "${ALGOS_OVERRIDE}"
fi
UPDATES="${UPDATES:-1500}"
ROLLOUT="${ROLLOUT_STEPS:-256}"

for algo in "${ALGOS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    echo "=== training ${algo} seed ${seed} ==="
    python3 -m coopcity.train \
      --algo "${algo}" \
      --updates "${UPDATES}" \
      --rollout-steps "${ROLLOUT}" \
      --eval-every 100 \
      --eval-episodes 20 \
      --seed "${seed}" \
      --save-dir "runs/${algo}_seed${seed}" \
      --no-plot
  done
done

python3 scripts/run_benchmarks.py \
  --algos "${ALGOS[@]}" \
  --seeds "${SEEDS[@]}" \
  --eval-episodes 50 \
  --updates "${UPDATES}" \
  --rollout-steps "${ROLLOUT}"
