#!/usr/bin/env bash
# Re-run of everything that depends on the corrected Q(s, a) evaluation
# (previous-target observation channel), after the convention defect described in
# the report was fixed in uncon.Objective.q.
set -u
cd /tmp/opencode/gpu-unconstrained-20261118-a
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=scripts

echo "### derivative gate"
[ -s results/diagnose_grad.json ] || env/bin/python -u scripts/diagnose_grad.py > results/diagnose_grad.log 2>&1
echo "### probe bank labels"
env/bin/python -u scripts/bank_meta.py > results/bank_meta.log 2>&1

echo "### sweeps"
bash scripts/stage1.sh 2>&1 | tee results/stage1.log
env/bin/python -u scripts/driver.py > results/driver.log 2>&1
bash scripts/stage5.sh 2>&1 | tee results/stage5.log

echo "### successor check on MuJoCo CPU"
env/bin/python -u scripts/cpu_check.py --kind adam --lr 0.3 --m 100 --tau 0.1 \
  --k 4 --n-states 12 --out results/cpu_check_adam_k4.json \
  > results/log_cpu_adam.txt 2>&1
env/bin/python -u scripts/cpu_check.py --kind sgd --lr 0.3 --m 10 --tau 0.1 \
  --k 4 --n-states 12 --out results/cpu_check_sgd_k4_m10.json \
  > results/log_cpu_sgd.txt 2>&1

echo "### extrapolation"
env/bin/python -u scripts/extrapolation.py --kind adam --lr 0.3 --m 100 --tau 0.1 \
  --k 4 --out results/extrapolation_adam_k4.json > results/log_extrap_adam.txt 2>&1
env/bin/python -u scripts/extrapolation.py --kind sgd --lr 0.3 --m 10 --tau 0.1 \
  --k 4 --out results/extrapolation_sgd_k4_m10.json > results/log_extrap_sgd.txt 2>&1

echo "### closed loop"
cl() {
  local tag=$1 kind=$2 lr=$3 m=$4 k=$5 tq=$6
  local out="results/closed_loop_${tag}.json"
  env_coexist/bin/python -u scripts/closed_loop.py --kind "$kind" --lr "$lr" \
    --m "$m" --tau 0.1 --beta 1.0 --theta-q "$tq" --k "$k" --steps 150 \
    --seeds 0,1,2 --out "$out" > "results/log_cl_${tag}.txt" 2>&1 \
    || echo "FAILED $out"
  grep -E '^seed' "results/log_cl_${tag}.txt" | tail -6
}
cl nominal         adam 0.3 100 0 0.5
cl adam_k2         adam 0.3 100 2 0.5
cl adam_k4         adam 0.3 100 4 0.5
cl adam_k4_strict  adam 0.3 100 4 0.9
cl sgd_k4_m10      sgd  0.3 10  4 0.5
cl sgd_k4_m100     sgd  0.3 100 4 0.5

echo "### latency (headline settings)"
for spec in "adam 100 2" "adam 100 4" "sgd 100 4" "sgd 10 4"; do
  set -- $spec
  env_coexist/bin/python -u scripts/latency.py --kind "$1" --lr 0.3 --m "$2" \
    --tau 0.1 --beta 1.0 --k "$3" --n-states 24 --repeats 10 \
    --out "results/latency_$1_m$2_k$3.json" \
    > "results/log_latency_$1_m$2_k$3.txt" 2>&1 || echo "FAILED latency $spec"
done

echo "### tables"
env/bin/python scripts/tables.py > results/tables.log 2>&1
echo RERUN_DONE
