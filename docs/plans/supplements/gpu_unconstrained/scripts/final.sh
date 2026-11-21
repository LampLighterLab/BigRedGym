#!/usr/bin/env bash
# Everything that must run alone on the GPU, in order:
#   1. closed loop on one Warp environment, matched initial states
#   2. action excursions vs the recorded action distribution
#   3. successor cross-check on an independent engine (MuJoCo CPU)
#   4. warmed-decision latency, both solvers, budgets 1, 2, 4, 8
#   5. one Nsight Systems capture of the K=4 window
set -u
cd /tmp/opencode/gpu-unconstrained-20261118-a
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=scripts

cl() {  # tag kind lr k theta_q
  local tag=$1 kind=$2 lr=$3 k=$4 tq=$5
  local out="results/closed_loop_${tag}.json"
  if [ -s "$out" ]; then echo "skip $out"; return; fi
  echo "=== closed loop $tag"
  env_coexist/bin/python -u scripts/closed_loop.py --kind "$kind" --lr "$lr" \
    --m 100 --tau 0.1 --beta 1.0 --theta-q "$tq" --k "$k" --steps 150 \
    --seeds 0,1,2 --out "$out" > "results/log_cl_${tag}.txt" 2>&1 \
    || echo "FAILED $out"
  grep -E '^seed' "results/log_cl_${tag}.txt" | tail -6
}

echo "### closed loop"
cl nominal        adam 0.3 0 0.5
cl adam_k2        adam 0.3 2 0.5
cl adam_k4        adam 0.3 4 0.5
cl sgd_k4         sgd  0.3 4 0.5
cl adam_k4_strict adam 0.3 4 0.9

echo "### extrapolation"
for tag in adam_k4 sgd_k4; do
  kind=${tag%%_*}; k=${tag##*_}
  out="results/extrapolation_${tag}.json"
  [ -s "$out" ] && { echo "skip $out"; continue; }
  env/bin/python -u scripts/extrapolation.py --kind "$kind" --lr 0.3 --m 100 \
    --tau 0.1 --beta 1.0 --k "${k#k}" --out "$out" \
    > "results/log_extrap_${tag}.txt" 2>&1 || echo "FAILED $out"
  tail -20 "results/log_extrap_${tag}.txt"
done

echo "### successor cross-check on MuJoCo CPU"
for tag in adam_k4 sgd_k4; do
  kind=${tag%%_*}; k=${tag##*_}
  out="results/cpu_check_${tag}.json"
  [ -s "$out" ] && { echo "skip $out"; continue; }
  env/bin/python -u scripts/cpu_check.py --kind "$kind" --lr 0.3 --m 100 \
    --tau 0.1 --k "${k#k}" --n-states 12 --out "$out" \
    > "results/log_cpu_${tag}.txt" 2>&1 || echo "FAILED $out"
done

echo "### latency"
bash scripts/latency_all.sh

echo "### nsys capture"
if [ ! -s results/latency_profile.json ]; then
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop \
    --trace=cuda,nvtx -f true -o traces/adam_k4 \
    env_coexist/bin/python -u scripts/latency.py --kind adam --lr 0.3 \
    --m 100 --tau 0.1 --k 4 --profile --profile-iters 40 \
    --out results/latency_profile.json > results/log_nsys.txt 2>&1 \
    || echo "FAILED nsys"
fi
echo FINAL_DONE
