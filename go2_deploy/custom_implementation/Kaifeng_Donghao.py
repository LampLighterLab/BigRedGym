"""CustomConfig for go2gaitdeploy_emamix (Kaifeng Jia kj366, Donghao Hong dh787).

Self-contained: it imports only go2_deploy and torch, so it runs in a BigRedGym
checkout without our gym/envs/go2/go2gait*.py files. The gait helpers and the
scaling below are copied from our training code, and
tests/unit_tests/test_go2gait_deploy.py checks that they still match it.

The policy was trained under the go2_deploy/deploy_config.py defaults (Kp 30,
Kd 2, 100 Hz control), with the action smoothing on in half of the episodes
and off in the others, so it can be tested with the smoothing on or off
(course staff on Ed, 2026-11-25).
Notes for course staff: Kaifeng_Donghao_notes.md.
"""

import math

import torch

from go2_deploy.custom_implementation.custom_config import CustomConfig

# Cycle offsets (phase, offset, bound) of each gait, as in gym/envs/go2/go2gait.py
GAIT_OFFSETS = {
    "trot": [0.5, 0.0, 0.0],
    "pace": [0.0, 0.0, 0.5],
    "bound": [0.0, 0.5, 0.0],
    "pronk": [0.0, 0.0, 0.0],
}


def foot_phases(phase, gait_offsets):
    """Per-foot cycle position in [0, 1), feet FL, FR, RL, RR (go2gait.py).

    phase: shared oscillator angle [rad], shape [N, 1]; gait_offsets: [N, 3].
    """
    a, b, c = gait_offsets.unbind(dim=-1)
    offsets = torch.stack((a + b + c, b, c, a), dim=-1)
    return torch.remainder(phase / (2 * torch.pi) + offsets, 1.0)


def gait_clock(foot_phase):
    """sin and cos of each foot's cycle angle: [sin x4, cos x4] (go2gait.py)."""
    angle = 2 * torch.pi * foot_phase
    return torch.cat((torch.sin(angle), torch.cos(angle)), dim=-1)


class KaifengDonghao(CustomConfig):
    task_name = "go2gaitdeploy_emamix"

    # Behaviour commands; the joystick sets velocity. On the Unitree remote,
    # R1 steps to the next gait in gait_cycle and L1 goes back to trot (both
    # buttons are free in go2_deploy's RCHandler).
    gait = "trot"
    gait_cycle = ["trot", "pronk", "pace", "bound"]
    gait_frequency = 2.0  # [Hz]
    base_height_command = 0.28  # [m]
    footswing_height_command = 0.08  # [m]

    # Observation that goes into the network (Go2GaitDeployEmaMixRunnerCfg.actor.obs)
    obs_vector = [
        "base_ang_vel",
        "projected_gravity",
        "commands",
        "gait_offsets",
        "phase_frequency",
        "base_height_command",
        "footswing_height_command",
        "gait_clock",
        "dof_pos_obs",
        "dof_vel",
        "dof_pos_target",
    ]

    # Length of observation vector piece (dimensions)
    custom_obs_sizes = {
        "gait_offsets": 3,
        "phase_frequency": 1,
        "base_height_command": 1,
        "footswing_height_command": 1,
        "gait_clock": 8,
    }

    # Default joint angles (rad): FL, FR, RL, RR; hip, thigh, calf in each leg
    default_dof_pos = 4 * [0.0, 0.8, -1.5]

    # Go2GaitDeployEmaMixCfg.scaling. dof_pos_target is also the action scale:
    # one unit of action is 0.125 rad at the hips and 0.25 rad elsewhere.
    class DeployScaling:
        base_ang_vel = 0.3
        base_lin_vel = 0.4
        base_height = 0.3
        base_height_command = 0.3
        footswing_height_command = 0.1
        phase_frequency = 4.0
        commands = [3, 1, 3]
        dof_pos = 4 * [1.0472, 2.53075, 0.94247]
        dof_pos_obs = 4 * [1.0472, 2.53075, 0.94247]
        dof_pos_target = 4 * [0.125, 0.25, 0.25]
        dof_vel = 4 * [2.0, 2.0, 4.0]
        tau_ff = 4 * [23.7, 23.7, 45.43]

    # Initialize any custom buffers your implementation uses (for 1 environment)
    def get_custom_buffers_dict(self):
        return {
            "phase": 0.0,  # shared oscillator angle [rad]
            "phase_frequency": self.gait_frequency,
            "last_phase_time": None,
            "gait_offsets": torch.tensor(GAIT_OFFSETS[self.gait]),
            "gait_index": self.gait_cycle.index(self.gait),
            "r1_down": False,
            "l1_down": False,
            "base_height_command": self.base_height_command,
            "footswing_height_command": self.footswing_height_command,
        }

    # The phase advances by 2 pi f dt as in training, using the measured time
    # step so a late control tick does not slow the gait clock.
    def update_custom_buffers(self, main_controller, t):
        self._switch_gait_on_button(main_controller)
        if main_controller.last_phase_time is not None:
            dt = t - main_controller.last_phase_time
            main_controller.phase = (
                main_controller.phase
                + 2 * math.pi * main_controller.phase_frequency * dt
            ) % (2 * math.pi)
        main_controller.last_phase_time = t

    # R1 (pressed, not held): next gait. L1: back to trot. The gait offsets
    # change at once and the phase runs on, as when training resampled the
    # gait mid-episode.
    def _switch_gait_on_button(self, main_controller):
        rc = getattr(main_controller, "remote_controller", None)
        if rc is None:
            return
        r1, l1 = bool(rc.R1[0]), bool(rc.L1[0])
        index = main_controller.gait_index
        if r1 and not main_controller.r1_down:
            index = (index + 1) % len(self.gait_cycle)
        if l1 and not main_controller.l1_down:
            index = self.gait_cycle.index("trot")
        main_controller.r1_down, main_controller.l1_down = r1, l1
        if index != main_controller.gait_index:
            main_controller.gait_index = index
            gait = self.gait_cycle[index]
            main_controller.gait_offsets = torch.tensor(GAIT_OFFSETS[gait])
            print(f"gait: {gait}")

    # Return a dict mapping observation names to the functions that build them
    def get_custom_obs_pieces(self):
        return {
            "gait_offsets": self._get_obs_gait_offsets,
            "phase_frequency": self._get_obs_phase_frequency,
            "base_height_command": self._get_obs_base_height_command,
            "footswing_height_command": self._get_obs_footswing_height_command,
            "gait_clock": self._get_obs_gait_clock,
        }

    @staticmethod
    def _get_obs_gait_offsets(main_controller, lowstate_msg):
        return main_controller.gait_offsets.clone()

    @staticmethod
    def _get_obs_phase_frequency(main_controller, lowstate_msg):
        return torch.tensor([main_controller.phase_frequency])

    @staticmethod
    def _get_obs_base_height_command(main_controller, lowstate_msg):
        return torch.tensor([main_controller.base_height_command])

    @staticmethod
    def _get_obs_footswing_height_command(main_controller, lowstate_msg):
        return torch.tensor([main_controller.footswing_height_command])

    # Per-foot clock [sin x4, cos x4]
    @staticmethod
    def _get_obs_gait_clock(main_controller, lowstate_msg):
        phase = torch.tensor([[main_controller.phase]])
        offsets = main_controller.gait_offsets.unsqueeze(0)
        return gait_clock(foot_phases(phase, offsets))[0]

