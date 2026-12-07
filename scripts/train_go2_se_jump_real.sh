#!/bin/bash
# Trains the go2_se_jump_real policy submitted for Go2 testing, from scratch.
# 4900 iterations in 5 tasks; each stage resumes the previous checkpoint.
# The last stage leaves logs/go2_se_jump_real/<date>_jump_real/model_4900.pt,
# which is what go2_deploy loads for task go2_se_jump_real (newest run,
# highest checkpoint).
#
#   bash scripts/train_go2_se_jump_real.sh            # cuda:0
#   DEVICE=cuda:1 bash scripts/train_go2_se_jump_real.sh
set -euo pipefail
cd "$(dirname "$0")/.."
DEVICE=${DEVICE:-cuda:0}
TRAIN="uv run scripts/train.py --device $DEVICE --headless"
newest() { ls -d logs/$1/*_$2 | tail -1; }

# 1. walking with the concurrent state estimator (0 -> 1500)
$TRAIN --task go2_se_paper --max_iterations 1500 --run_name walk
WALK=$(newest go2_se_paper walk)

# 2. add the jump_command input (zero-padded, behaves like the walker)
uv run scripts/warm_start_jump.py --src $WALK/model_1500.pt \
    --dst_experiment go2_se_jump --run_name warm

# 3. jumping, joint targets clipped as on the robot (1500 -> 4100)
$TRAIN --task go2_se_jump --resume --load_run warm --max_iterations 2600 --run_name jump
JUMP=$(newest go2_se_jump jump)

# 4. stronger take-off reward (4100 -> 4300)
$TRAIN --task go2_se_jump_boost --resume --load_run $(basename $JUMP) --checkpoint 4100 \
    --max_iterations 200 --run_name jump_boost
BOOST=$(newest go2_se_jump jump_boost)

# 5. gentle sim-to-real hardening (4300 -> 4700); resumes from the
#    go2_se_jump_real experiment folder
mkdir -p logs/go2_se_jump_real/boost_4300
cp $BOOST/model_4300.pt logs/go2_se_jump_real/boost_4300/
$TRAIN --task go2_se_jump_real_early --resume --load_run boost_4300 --max_iterations 400 \
    --run_name jump_real_early
EARLY=$(newest go2_se_jump_real jump_real_early)

# 6. full hardening: soft landings, latency, friction, pushes (4700 -> 4900)
$TRAIN --task go2_se_jump_real --resume --load_run $(basename $EARLY) --checkpoint 4700 \
    --max_iterations 200 --run_name jump_real
echo "done: $(newest go2_se_jump_real jump_real)/model_4900.pt"
