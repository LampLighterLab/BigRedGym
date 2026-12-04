# go2stand on the Go2: kick up into a handstand and hold it

The robot starts standing under Unitree's controller. On **A** our controller
takes over and eases into a crouch. On **B** it kicks the rear legs up over
the planted front feet (a trajectory-optimized plan), and the trained policy
takes over mid-swing and balances on the front feet.

## Train

```bash
uv run --frozen scripts/train.py --task go2stand --headless --run_name go2stand_v1
```

- **Task:** `go2stand`. **Iterations:** 5000 (the config default).
- **Seed:** 1 (the config pins it).
- **Time:** about 3.3 h on an RTX PRO 6000 (about 2.35 s per iteration).

Training climbs a curriculum of harder and harder starting states; the
kick-up needs the policy to have reached stage 8 or more. To see the stage:

```bash
grep -o '"stand/curriculum_stage_max": [0-9.]*' logs/go2stand/<run>/vitals.jsonl | tail -1
```

Our run of this commit reached stage 8 at iteration 2359 and stage 12 at
4755.

## Export and deploy

Exactly as [DEPLOY.md](../../DEPLOY.md), with `--task go2stand`:

```bash
uv run --frozen python scripts/export_go2_policy.py --task go2stand --name go2stand_v1
uv run --frozen python scripts/deploy_go2_remote.py --bundle logs/policies/go2stand_v1 --host unitree@192.168.123.18 --install
```

Check that the export recorded the curriculum stage:

```bash
grep curriculum_stage_max logs/policies/go2stand_v1/deploy_meta.json
```

The kick-up hands over to the policy only inside that stage. If the stage is
missing, the deploy warns and hands over only from the easiest states.

## Controls

| Remote | What it does |
|---|---|
| **X** | e-stop, as always |
| **A** | take over from Unitree's stand and ease into the kick-up crouch (2 s). Refused unless the robot stands still and upright. |
| **B** | after A, and once the crouch has settled: kick up, then balance |
| D-pad | **off**: the policy only knows its trained kp / kd |

There is no INTERMEDIATE state: our controller holds its own crouch. The
deploy also e-stops by itself if the body tips more than 34 deg from the
handstand.

## What go2stand changes in the deploy

Everything else is the standard deploy. The changes are optional members of
the task's `CustomConfig` (`go2_deploy/custom_implementation/go2stand.py`);
a task without them, such as go2trot, runs exactly as before.

| | Standard deploy | go2stand |
|---|---|---|
| Control rate | 100 Hz | 40 Hz (`deploy_settings`) |
| Gains | kp 30 / kd 2 | kp 60 / kd 3 (`deploy_settings`) |
| Action smoothing | moving average | off; the controller applies the training's own clip, joint-range clamp, filter and slew limit |
| `LowCmd_` | position target | position target, plus joint speed and torque feedforward during the crouch and kick-up |
| Bundle | weights and scaling | also the curriculum stage reached (`bundle_provenance`) |
| Controller | the policy | crouch, then kick-up, then the policy (`make_controller`, code in this folder) |

The small hooks this needs in the shared files are in `deploy.py`,
`deploy_config.py`, `main_controller.py`, `unitree_remote_controller.py`,
`keyboard_handler.py`, `utility/deploy_utility.py` and
`scripts/export_go2_policy.py`. Each is a `getattr` on the controller or
config that does nothing when absent.

The deploy never imports the training env or config. Every number is written
out in `custom_implementation/go2stand.py`, and
`tests/unit_tests/test_go2stand_deploy.py` checks each one against the
training config.

## Checked in simulation

`experiments/go2_kickup/closed_loop.py` runs this whole controller in MuJoCo
through the deploy's own path: export the bundle, load it back, A, B, hold.
Our checkpoint 5000 held the handstand in 20 of 20 tries with random
sim-to-real errors (latency, gains, motor strength, friction, encoder
offsets).
