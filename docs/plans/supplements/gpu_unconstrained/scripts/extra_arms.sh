#!/usr/bin/env bash
# Fair head-to-head for GD: its own tuned weight (m = 10), not Adam's m = 100.
set -u
cd /tmp/opencode/gpu-unconstrained-20261118-a
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=scripts

while [ ! -s results/closed_loop_nominal.json ]; do sleep 20; done

echo "=== closed loop sgd k4 m10"
env_coexist/bin/python -u scripts/closed_loop.py --kind sgd --lr 0.3 --m 10 \
  --tau 0.1 --beta 1.0 --k 4 --steps 150 --seeds 0,1,2 \
  --out results/closed_loop_sgd_k4_m10.json > results/log_cl_sgd_k4_m10.txt 2>&1 \
  || echo "FAILED closed_loop_sgd_k4_m10"

echo "=== extrapolation sgd k4 m10"
env/bin/python -u scripts/extrapolation.py --kind sgd --lr 0.3 --m 10 \
  --tau 0.1 --beta 1.0 --k 4 --out results/extrapolation_sgd_k4_m10.json \
  > results/log_extrap_sgd_m10.txt 2>&1 || echo "FAILED extrapolation_sgd_k4_m10"

echo "=== successor cross-check cpu sgd k4 m10"
env/bin/python -u scripts/cpu_check.py --kind sgd --lr 0.3 --m 10 \
  --tau 0.1 --k 4 --n-states 12 --out results/cpu_check_sgd_k4_m10.json \
  > results/log_cpu_sgd_m10.txt 2>&1 || echo "FAILED cpu_check_sgd_k4_m10"

echo "=== latency sgd k4 m10"
env_coexist/bin/python -u scripts/latency.py --kind sgd --lr 0.3 --m 10 \
  --tau 0.1 --beta 1.0 --k 4 --n-states 24 --repeats 10 \
  --out results/latency_sgd_k4_m10.json > results/log_latency_sgd_k4_m10.txt 2>&1 \
  || echo "FAILED latency_sgd_k4_m10"

echo EXTRA_DONE
