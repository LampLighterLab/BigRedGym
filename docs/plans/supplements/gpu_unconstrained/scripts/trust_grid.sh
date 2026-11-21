#!/usr/bin/env bash
# Variant T: an explicitly declared, penalty-based trust region on the
# correction, in units of the policy's own log-std (actor_std).
#   L = 0.5||a-a0||^2 + m_b P(b) + m_c P(c) + lam * B( rms((a-a0)/sigma) )
# Run from the experiment directory.
set -u
cd /tmp/opencode/gpu-unconstrained-20261118-a
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=scripts

run() {  # tag kind lr m r lam form
  local tag=$1 kind=$2 lr=$3 m=$4 r=$5 lam=$6 form=$7
  local out="results/trust_${tag}.json"
  [ -s "$out" ] && return
  echo "=== $tag"
  env/bin/python -u scripts/sweep.py --kind "$kind" --lr "$lr" --m "$m" --tau 0.1 \
    --beta 1.0 --k 4 --states all --trust-r "$r" --trust-lambda "$lam" \
    --trust-form "$form" --out "$out" > "results/log_trust_${tag}.txt" 2>&1 \
    || echo "FAILED $tag"
  tail -c 400 "results/log_trust_${tag}.txt" | grep -E "both|WROTE" | head -2
}

# 1. does a barrier let GD use a larger step?            (m = 10, lr up)
run gd_lr0.3_m10_r2_l10_hinge  sgd 0.3 10  2 10   hinge
run gd_lr1.0_m10_r2_l10_hinge  sgd 1.0 10  2 10   hinge
run gd_lr1.0_m10_r4_l10_hinge  sgd 1.0 10  4 10   hinge
run gd_lr1.0_m10_r4_l10_log    sgd 1.0 10  4 10   log
# 2. does it rescue the weight that diverges?            (m = 100)
run gd_lr0.3_m100_r4_l10_hinge sgd 0.3 100 4 10   hinge
run gd_lr0.3_m100_r4_l100_hinge sgd 0.3 100 4 100 hinge
run gd_lr0.3_m100_r4_l100_log  sgd 0.3 100 4 100  log
# 3. does it hurt the solver that already works?         (Adam, m = 100)
run adam_m100_r4_l10_hinge     adam 0.3 100 4 10  hinge
run adam_m100_r2_l10_hinge     adam 0.3 100 2 10  hinge
# 4. small-step GD: is the barrier stable once the spring can be integrated?
run gd_lr0.03_m10_r2_l10_hinge  sgd 0.03 10  2 10 hinge
run gd_lr0.1_m10_r2_l10_hinge   sgd 0.1  10  2 10 hinge
run gd_lr0.03_m100_r2_l10_hinge sgd 0.03 100 2 10 hinge
# 5. the literal reading of "within the predicted std": r = 1 sigma
run adam_m100_r1_l10_hinge      adam 0.3 100 1 10 hinge
echo TRUST_DONE
