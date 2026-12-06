# Go2 rhythm squat deployment for B′+adv

Deploy `go2rhythm_reactive` with `Go2RhythmReactiveDeploy` from
`go2_deploy/custom_implementation/zm73_hh833.py`. 43 inputs include the height target sampled 13 ms ahead of the beat clock.
The training checkpoint is `model_1000.pt` (iteration 1,000).

Download and extract the original checkpoint with its saved training config.
On a supported machine with the course environment, export it from the
repository root:

\`\`\`bash
gh release download go2rhythm-stance_v6 -R HuaijinPeter/BigRedGym -p go2rhythm_stance_v6.zip
unzip -q go2rhythm_stance_v6.zip
uv run --frozen python -m scripts.export_go2_policy --task go2rhythm_reactive \
  --run_name Nov23_15-52-59_stance_v6 --name stance_v6_Bprime
\`\`\`

The output is `logs/policies/stance_v6_Bprime/`. Each output is one of 12 joint
position residuals, scaled by `[0.2, 0.3, 0.3] × 4` rad and added to
`[0, 0.9494, -1.8988] × 4` rad in FL, FR, RL, RR order before mapping to
Unitree motors. Control runs at 50 Hz with gains 20/0.5, zero feed-forward
torque and no action EMA. Joystick velocity commands do not enter the policy.
The standard RC controls apply, including **A** for custom control and
**X** for e-stop.

## Trimmed-song fixed-tempo profile

The current default commands **6 cm** amplitude about a **0.27 m** center
at **0.96665 Hz**. B′+adv applies its 13 ms advance. There are 2 s standing,
2 s ramping in, **284.4 s at full amplitude**, and 2 s ramping out, for a
**290.4 s** nominal profile before the controller holds center. The steady
interval matches the edited 13.10–297.50 s segment of 发如雪.

Use this PR branch to deploy the bundled actor without `--rhythm_trial`.
The built-in phase clock drives the robot. The existing MuJoCo video shows
the same frequency and amplitude with its original rollout and audio cut.
The deployed actor runs at 50 Hz with kp/kd 20/0.5 and EMA off. The UDP mode
retains its 3 cm receiver cap. Hardware validation of this profile is pending.

## Session 1 (Dec 5): fixed tempo, no music

This record describes the historical `ab0fca2` checkout.

The December 5 schedule used the built-in fixed phase clock. After **A** the robot
stands for 2 s, ramps over 2 s into 2 cm squats about the 0.27 m center, squats
for 12 s at 0.96665 Hz, ramps out over 2 s and then holds the center.
0.96665 Hz is the squat rate of the song planned for the music session
(115.998 BPM, one squat every second beat). B′+adv reads the height target
13 ms ahead of this clock. Deploy from a checkout of this branch, without
`--rhythm_trial`:

```bash
python3 scripts/deploy_go2_remote.py --host unitree@192.168.123.18 \
  --bundle logs/policies/stance_v6_Bprime
```

The terminal prints `Using custom implementation Go2RhythmReactiveDeploy`. After the
stop procedure returns the robot to recovery, **A** replays the profile from
the start. This branch's `custom_config.py` and `deploy_config.py` apply the
50 Hz loop, gains 20/0.5 and disabled EMA from the team file; the team file
copied into another checkout falls back to the course defaults.

The
[team runbook](https://github.com/HuaijinPeter/BigRedGym/blob/dev/docs/go2rhythm-hardware.md#session-1-dec-5-fixed-tempo-no-music)
gives the order of trials, log recovery and the simulation baseline. The music
session with the conductor is planned for Dec 6; see the
[H4 runbook](https://github.com/HuaijinPeter/BigRedGym/blob/dev/docs/go2rhythm-hardware.md#h4-in-upson-522).
The [original booking branch URL](https://github.com/HuaijinPeter/BigRedGym/tree/dev)
points to the team checkout with both policies.
