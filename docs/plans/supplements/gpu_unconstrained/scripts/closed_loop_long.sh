#!/usr/bin/env bash
# Long-horizon closed loop: 1000 steps = 20 s of simulated time at 50 Hz,
# three seeds, matched snapshots.  The initial states of seeds 0-2 are all
# OUTSIDE the return set (h = -2.59, -2.50, -7.90), so this asks whether the
# controller ever brings the robot in and keeps it there.
set -u
cd /tmp/opencode/gpu-unconstrained-20261118-a
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=scripts
STEPS=1000

arm() {  # tag kind m lr k
  local tag=$1 kind=$2 m=$3 lr=$4 k=$5
  local out="results/long_${tag}.json"
  [ -s "$out" ] && return
  echo "=== $tag"
  env_coexist/bin/python -u scripts/closed_loop.py --kind "$kind" --lr "$lr" --m "$m" \
    --tau 0.1 --k "$k" --steps $STEPS --seeds 0,1,2 --out "$out" \
    > "results/log_long_${tag}.txt" 2>&1 || echo "FAILED $tag"
}

arm nominal        adam 100 0.3 0
arm adam_k2        adam 100 0.3 2
arm adam_k4        adam 100 0.3 4
arm gd_m100_lr003  sgd  100 0.03 4
echo LONG_DONE
