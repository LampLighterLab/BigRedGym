#!/usr/bin/env bash
# Warmed-decision latency, both solvers, budgets 1, 2, 4, 8, at the selected
# penalty settings.  Runs in the Torch+JAX+Warp environment, alone on the GPU.
set -u
cd /tmp/opencode/gpu-unconstrained-20261118-a
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=scripts
for kind in adam sgd; do
  for k in 1 2 4 8; do
    out="results/latency_${kind}_k${k}.json"
    if [ -s "$out" ]; then echo "skip $out"; continue; fi
    echo "=== latency $kind k=$k"
    env_coexist/bin/python -u scripts/latency.py --kind "$kind" --lr 0.3 \
      --m 100 --tau 0.1 --beta 1.0 --k "$k" --n-states 24 --repeats 10 \
      --out "$out" > "results/log_latency_${kind}_k${k}.txt" 2>&1 \
      || echo "FAILED $out"
    grep -E '"p50_ms"|"p95_ms"|"max_ms"|"frac_over_50ms"|stages_p50' \
      "results/log_latency_${kind}_k${k}.txt" | tail -8
  done
done
echo LATENCY_DONE
