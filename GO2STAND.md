# go2stand: kick up into a handstand and hold it

The Go2 starts standing under Unitree's controller. **A** hands it to the
policy, which eases into a crouch. **B** kicks the rear legs up over the
planted front feet (a trajectory-optimized kick), and the trained network
takes over mid-swing and balances on the front feet.

It runs on the **standard course deploy, unmodified**: 100 Hz, kp 30 / kd 2,
the moving average, position targets only. The kick-up and the hand-over to
the network live inside the exported `policy.pt`
(`gym/envs/go2/go2stand_kickup.py`).

## 1. Train

```bash
uv run --frozen scripts/train.py --task go2stand --headless --seed 1 --run_name go2stand_v1
```

- **Task:** `go2stand`. **Iterations:** 3000 (the config default).
- Training climbs a curriculum of harder and harder starting states, and
  starts a quarter of its episodes from the states the kick-up hands over.
  To check how far it got and how often it catches a hand-over:

  ```bash
  grep -o '"stand/curriculum_stage_max": [0-9.]*' logs/go2stand/<run>/vitals.jsonl | tail -1
  grep -o '"stand/handover_survival_rate": [0-9.]*' logs/go2stand/<run>/vitals.jsonl | tail -1
  ```

- A stopped run continues with `--resume --load_run <run>`, keeping its
  curriculum stage.

## 2. Export

```bash
uv run --frozen python scripts/export_go2_policy.py --task go2stand --name go2stand_v1
```

## 3. Simulate it before the robot, and watch it

This runs the exported bundle inside the course's own
`MainController._control_loop` (the Unitree SDK stubbed out, MuJoCo as the
robot): A at t = 0, B at 2.6 s, then 10 s of balance.

```bash
# score it: nominal robot, then 20 random sim-to-real draws
uv run --frozen python -m experiments.go2_kickup.closed_loop --bundle logs/policies/go2stand_v1 --draws 20

# video of the nominal run
uv run --frozen --with imageio --with imageio-ffmpeg python -m experiments.go2_kickup.closed_loop \
    --bundle logs/policies/go2stand_v1 --video output/videos/go2stand_v1.mp4
```

(Without a display, prefix with `MUJOCO_GL=egl`.) Each run prints when the
kick started, the curriculum stage at the hand-over, whether the robot stayed
up, how long it spent in a handstand and how far the front feet moved. Look
for "stayed up" on the nominal run and on most draws before trying the robot.

## 4. Deploy

Exactly as [DEPLOY.md](DEPLOY.md):

```bash
uv run --frozen python scripts/deploy_go2_remote.py --bundle logs/policies/go2stand_v1 \
    --host unitree@192.168.123.18 --install
```

## Controls

| Remote | What it does |
|---|---|
| **A** | the policy takes over and eases into the crouch (2 s) |
| **B** | kick up, then balance. Waits until the crouch has settled and the robot is still, so it can be pressed early |
| **X** | e-stop, as always |

If the body tips more than 34 deg from the handstand, the policy stops
driving the joints (the motors only damp, the robot folds) until X.

Leave the D-pad alone: the policy trained at kp 30 / kd 2 only.

## What go2stand adds to the course code

- `go2_deploy/custom_implementation/go2stand.py`: the CustomConfig. One
  custom observation piece, `go2stand_command` = (seconds since A, B
  pressed), set in `update_custom_buffers` from the controller's state and
  the remote. Every other value is written out; nothing is imported from
  the training code.
- `gym/envs/go2/go2stand*.py`, `go2stand_kickup_plan.json`: the task, its
  runner (`Go2StandRunner`, registered by the task itself) and the kick-up.
- `gym/envs/go2/go2stand_handover_states.json`: states the kick-up hands the
  network, recorded through the course deploy loop
  (`experiments/go2_kickup/handover_states.py`); a quarter of the training
  episodes start from them.
- `gym/envs/__init__.py`: the four lines that register `go2stand`, which
  the export reads from the training run's snapshot.
- `experiments/go2_kickup/`: the kick-up's trajectory optimization and the
  simulation above.

No other course file is changed.
