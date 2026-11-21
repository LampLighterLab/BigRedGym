#!/usr/bin/env bash
# Phase-2 grid: 3 seeds x (m_b, m_c) in {1, 10} x {10, 100} x beta in {0.5, 0.9}
#              x lr in {0.3, 0.03}  = 16 arms, Adam K=2, tau 0.1, theta = median.
#
# One process per arm, one OS thread each (16 arms on 20 cores).  Each process
# runs its own nominal + filtered pass from the same snapshot for all 3 seeds,
# so the matched pairing stays inside the process.  Started in two waves of 8;
# a memory probe after wave 1 decides whether wave 2 starts immediately.
set -u
cd /tmp/opencode/gpu-unconstrained-20261118-a

export PYTHONPATH=scripts
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export CUDA_MODULE_LOADING=LAZY
export OMP_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"

STEPS=1000
K=2
TAU=0.1
SEEDS=0,1,2

launch() {  # mb mc beta lr
  local mb=$1 mc=$2 beta=$3 lr=$4
  local tag="mb${mb}_mc${mc}_beta${beta}_lr${lr}"
  local out="results/phase2_${tag}.json"
  [ -s "$out" ] && { echo "skip $tag"; return; }
  echo "=== $tag"
  env_coexist/bin/python -u scripts/closed_loop.py \
    --kind adam --lr "$lr" --m-b "$mb" --m-c "$mc" --tau $TAU --beta "$beta" \
    --theta-q 0.5 --k $K --steps $STEPS --seeds "$SEEDS" --out "$out" \
    > "results/log_phase2_${tag}.txt" 2>&1 &
  sleep 0.4
}

# wave 1: lr = 0.3, both betas, all four (m_b, m_c) pairs
for mb in 1.0 10.0; do
  for mc in 10.0 100.0; do
    for beta in 0.5 0.9; do
      launch $mb $mc $beta 0.3
    done
  done
done

sleep 100
pids=$(pgrep -f "scripts/closed_loop.py" | tr '\n' ' ')
n=$(echo $pids | wc -w)
rss_kb=0
for p in $pids; do
  r=$(awk '/VmRSS/{print $2}' /proc/$p/status 2>/dev/null)
  rss_kb=$((rss_kb + ${r:-0}))
done
avail_kb=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
echo "wave1: $n processes, resident $((rss_kb/1024)) MiB, MemAvailable $((avail_kb/1024)) MiB"
per=$(( rss_kb / (n>0 ? n : 1) ))

if [ $((per * 8)) -lt $((avail_kb * 3 / 4)) ]; then
  echo "wave 2: starting the eight lr=0.03 arms"
  for mb in 1.0 10.0; do
    for mc in 10.0 100.0; do
      for beta in 0.5 0.9; do
        launch $mb $mc $beta 0.03
      done
    done
  done
else
  echo "wave 2 deferred until wave 1 drains (projected $((per * 8 / 1024)) MiB > 3/4 available)"
  wait
  for mb in 1.0 10.0; do
    for mc in 10.0 100.0; do
      for beta in 0.5 0.9; do
        launch $mb $mc $beta 0.03
      done
    done
  done
fi

wait
echo PHASE2_DONE
if grep -l Traceback results/log_phase2_*.txt 2>/dev/null; then echo "SOME FAILED"; else echo "no tracebacks"; fi
echo "arms written: $(ls -1 results/phase2_*.json 2>/dev/null | wc -l) / 16"
