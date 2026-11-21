#!/usr/bin/env bash
# Stage 5: the gain-vs-action-authority tradeoff at the stage-2 penalty winner.
# Learning rate was chosen in stage 1 at m=10; the penalty weight multiplies the
# gradient, so the admissible step size must be re-checked here.  For gradient
# descent this is the decisive question: with a well-chosen step it may match
# Adam, and at equal update cost that is the cheaper solver.
set -u
cd /tmp/opencode/gpu-unconstrained-20261118-a
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=scripts
run() {
  local kind=$1 lr=$2
  local tag="stage5_${kind}_lr${lr}"
  local out="results/${tag}.json"
  if [ -s "$out" ]; then echo "skip $tag"; return; fi
  echo "=== $tag"
  env/bin/python -u scripts/sweep.py --kind "$kind" --lr "$lr" --m 100 \
    --tau 0.1 --beta 1.0 --k 4 --states tune --out "$out" \
    > "results/log_${tag}.txt" 2>&1 || echo "FAILED $tag"
  env/bin/python - "$out" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1])); s, st = d["summary_all"], d["setting"]
print(f"{st['kind']} lr={st['lr']:g} both {s['both_ok_before_frac']:.2f}"
      f"->{s['both_ok_frac']:.2f} minres {s['mean_min_residual']:.3f}"
      f" dc {s['mean_action_change']:.3f} maxdc {s['max_action_change']:.2f}"
      f" amax {s['mean_amax']:.2f} loss {s['mean_loss0']:.1f}->{s['mean_loss']:.1f}"
      f" worse {s['loss_worse_frac']:.2f} fb {s['fallbacks']}")
EOF
}
for lr in 0.05 0.1 0.2 0.5; do run adam "$lr"; done
for lr in 0.5 1.0 2.0; do run sgd "$lr"; done
echo STAGE5_DONE
