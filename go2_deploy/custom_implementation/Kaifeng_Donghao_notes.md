# Kaifeng Jia (kj366), Donghao Hong (dh787): robot test notes

Use this branch: loading the checkpoint needs `learning/algorithms/ppo2_sym.py`.

- Task: `go2gaitdeploy_emamix` (code: `gym/envs/go2/go2gaitdeploy.py`, `go2gaitdeploy_config.py`)
- CustomConfig: `go2_deploy/custom_implementation/Kaifeng_Donghao.py`
- Training log folder: `logs/go2gaitdeploy_emamix/Nov30_19-17-10_gdmix_none_s1/`
- Exported bundle: `logs/policies/kaifeng_donghao_gait/`

```
uv run --frozen python scripts/export_go2_policy.py --task go2gaitdeploy_emamix --name kaifeng_donghao_gait
uv run --frozen python scripts/deploy_go2_remote.py --bundle logs/policies/kaifeng_donghao_gait --host unitree@192.168.123.18
```

## Settings

- Deploy defaults (Kp 30, Kd 2, 100 Hz). Action smoothing on or off both work; on is recommended.
- Joystick: vx, vy, yaw. Fixed: 2 Hz, body height 0.28 m, foot lift 0.08 m.
- Gait: starts in trot. R1: next gait (trot, pronk, pace, bound). L1: back to trot.
  The other gaits are weaker than trot in simulation; please try them with the smoothing on.
- Start at 0.5 m/s or below.

## Customizations

- Extra observations: gait offsets (3), gait frequency (1), body height command (1), foot lift command (1), per-foot clock (8).
- Action scale 0.125 (hip), 0.25 (thigh, calf) rad; default joint angles 0.0, 0.8, -1.5 rad.
- Training only: action smoothing on in half of the episodes, 0-20 ms random action delay, joint targets clipped to the joint limits.

## Simulation

- Trot: all 24 runs survived at 0.5 and 1.0 m/s, with smoothing on and off.
- Switching trot, pronk, pace, bound, trot every 3 s at 0.5 m/s: all 24 runs survived, with smoothing on and off.
- Joint torque briefly reaches its limit with smoothing off, and when switching gaits.
