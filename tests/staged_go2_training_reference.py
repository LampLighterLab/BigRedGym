"""Emit parity fixtures from the original research checkout in a subprocess."""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from evaluate_friction import PILOT_STAGES, make_environment
from gym.utils.torch_quat import quat_apply
from learning.modules.actor import Actor


def controller_reference(checkpoint):
    args = SimpleNamespace(
        original_cfg=False,
        gait_frequency=None,
        num_envs=1,
        frictions=[1.25],
        device="cpu",
    )
    env, train, _ = make_environment(
        checkpoint, args, [10000], {"stand_1_stop": PILOT_STAGES}
    )
    try:
        return controller_trace(env, train.actor)
    finally:
        env._backend.close()


def controller_trace(env, actor_config):
    speeds = [0.0] * 4 + [0.5] * 31 + [1.0] * 25 + [0.0] * 18 + [1.0] * 9
    reset_phases = {0: 0.0, 78: 6.1, 83: 1.3}
    trace = []
    reset_mask = torch.ones(1, dtype=torch.bool)
    joints = torch.arange(12, dtype=torch.float)
    for tick, speed in enumerate(speeds):
        reset_phase = reset_phases.get(tick)
        if reset_phase is not None:
            env._reset_idx(reset_mask)
            # Match the chosen reset phase explicitly in both implementations.
            env.phase.fill_(reset_phase)
            env._update_phase_observation()
        command = torch.tensor([[speed, 0.0, 0.0]])
        env.commands.copy_(command)

        angle = 0.15 * math.sin(tick * 0.2) + 0.3
        xyzw = torch.tensor([[math.sin(angle), 0.0, 0.0, math.cos(angle)]])
        gyro = torch.tensor([[0.12, -0.24, 0.3 * math.cos(tick * 0.1)]])
        env.base_quat.copy_(xyzw)
        env.root_states[:, 3:7] = xyzw
        env.root_states[:, 10:13] = quat_apply(xyzw, gyro)
        env._refresh_base_observations(reset_mask)
        env.dof_pos.copy_(env.default_dof_pos + 0.04 * (0.4 * joints + tick).sin())
        env.dof_vel.copy_(0.5 * (joints - 0.1 * tick).cos())
        env.dof_pos_obs = env.dof_pos - env.default_dof_pos

        phase = env.phase.item()
        obs = env.get_states(actor_config.obs)[0]
        raw_action = 0.2 * (joints + tick * 0.3).sin()
        if tick in (0, 1, 2, 3, 60, 77):
            raw_action.zero_()
        if tick == 21:
            raw_action = torch.where(joints % 2 == 0, -20.0, 20.0)

        env.set_states(actor_config.actions, raw_action.unsqueeze(0))
        env._pre_decimation_step()
        env._compute_torques()
        trace.append(
            {
                "command": command[0].tolist(),
                "reset_phase": reset_phase,
                "phase": phase,
                "gyro": gyro[0].tolist(),
                "quat_wxyz": xyzw[0, [3, 0, 1, 2]].tolist(),
                "q": env.dof_pos[0].tolist(),
                "dq": env.dof_vel[0].tolist(),
                "raw_action": raw_action.tolist(),
                "obs": obs.tolist(),
                "target": env.pd_joint_target[0].tolist(),
                "clipped": env.clipped_joint_targets.item(),
                "ramp": env.gait_ramp.item(),
            }
        )
        env._post_physics_step()
        env._post_decimation_step()
    return trace


def actor_reference(checkpoints):
    probes = torch.stack(
        (
            torch.zeros(48),
            torch.linspace(-0.5, 0.5, 48),
            torch.cos(torch.arange(48, dtype=torch.float)),
        )
    )
    outputs = {}
    for path in checkpoints:
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        cfg = checkpoint["controller_profile"]["train_config"]["actor"]
        actor = Actor(48, 12, **cfg)
        actor.load_state_dict(checkpoint["actor_state_dict"], strict=True)
        actor.eval()
        with torch.no_grad():
            outputs[path.parents[1].name] = [
                actor.act_inference(obs).tolist() for obs in probes.unbind()
            ]
    return {"probes": probes.tolist(), "outputs": outputs}


if __name__ == "__main__":
    paths = [Path(name) for name in sys.argv[1:]]
    reference = actor_reference(paths)
    reference["trace"] = controller_reference(paths[0])
    print(json.dumps(reference))
