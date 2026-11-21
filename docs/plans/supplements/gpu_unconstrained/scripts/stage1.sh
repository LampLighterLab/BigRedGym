#!/usr/bin/env bash
# Stage 1: learning rate, both solvers, fixed budget K=4, tuning states only.
set -u
cd /tmp/opencode/gpu-unconstrained-20261118-a
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=scripts
for kind in adam sgd; do
  for lr in 0.01 0.03 0.1 0.3 1.0; do
    out="results/stage1_${kind}_lr${lr}.json"
    if [ -s "$out" ]; then echo "skip $out"; continue; fi
    echo "=== $kind lr=$lr"
    env/bin/python -u scripts/sweep.py --kind "$kind" --lr "$lr" --m 10 --tau 0.1 \
      --beta 1.0 --k 4 --states tune --out "$out" \
      > "results/log_${kind}_lr${lr}.txt" 2>&1 || echo "FAILED $out"
    tail -3 "results/log_${kind}_lr${lr}.txt"
  done
done
echo STAGE1_DONE
