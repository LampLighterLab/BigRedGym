"""go2stand: kick up into a handstand on the front feet and balance there.

The CustomConfig interface (task_name ... get_custom_obs_pieces), like
go2trot_base.py. Every value is written out, copied from the training config
(gym/envs/go2/go2stand_config.py); tests/unit_tests/test_go2stand_deploy.py
checks each one against it. Nothing here imports the training env or config.

The deploy runs unchanged (100 Hz, kp 30 / kd 2, its moving average). The
kick-up, the hand-over and the balance are all inside the exported policy
(gym/envs/go2/go2stand_kickup.py). This file gives the policy the two things
it cannot measure itself, as one custom observation piece, go2stand_command:

    [0]  seconds since custom control started (A); it restarts at 0 on
         every A, which restarts the policy's sequence
    [1]  1.0 once B has been pressed in this session (B is not bound to
         anything else in the course deploy)

Remote, once the deploy runs (robot standing under Unitree's controller):
    A  take over: the policy eases the robot into its crouch (2 s)
    B  kick up into the handstand -- once the crouch has settled and the
       robot is still; the trained policy takes over mid-swing and balances
    X  e-stop, as always
If the robot tips more than 34 deg from the handstand, the policy stops
driving the joints (the motors only damp) until X.
"""

import torch

from go2_deploy.custom_implementation.custom_config import CustomConfig
from go2_deploy.state import State

# A gap this long between control ticks means custom control stopped and
# started again (an e-stop and recovery take well over 10 s).
_SESSION_GAP_S = 0.5


class Go2StandBase(CustomConfig):
    task_name = "go2stand"

    # Runner config actor.obs is [base_ang_vel, projected_gravity_meas,
    # dof_pos_meas, dof_vel, dof_pos_target, kick_command]; the *_meas
    # pieces are the sensor readings (with simulated sensor errors in
    # training), which on the robot are the built-in projected_gravity and
    # dof_pos_obs. kick_command is go2stand_command below.
    obs_vector = [
        "base_ang_vel",
        "projected_gravity",
        "dof_pos_obs",
        "dof_vel",
        "dof_pos_target",
        "go2stand_command",
    ]

    custom_obs_sizes = {"go2stand_command": 2}

    # The handstand pose's PD targets at kp 30 (init_state.default_joint_
    # angles): FL, FR, RL, RR; hip, thigh, calf in each leg. Actions are
    # offsets from it.
    default_dof_pos = [
        -0.1074, -1.009, -0.8432,
        0.1074, -1.009, -0.8432,
        0.0271, 0.8596, -1.4314,
        -0.0271, 0.8596, -1.4314,
    ]  # fmt: skip

    class DeployScaling:
        base_ang_vel = 0.3
        projected_gravity = 1.0
        dof_pos_obs = 4 * [1.0472, 2.53075, 0.94247]  # scaling.dof_pos_meas
        dof_vel = 4 * [2.0, 2.0, 4.0]
        dof_pos_target = 4 * [0.2, 0.4, 0.4]
        go2stand_command = 1.0

    def get_custom_buffers_dict(self):
        return {
            "go2stand_session_start": 0.0,
            "go2stand_last_tick": None,  # time of the last control tick
            "go2stand_clock": 0.0,  # seconds since A
            "go2stand_kick": 0.0,  # 1.0 once B was pressed since A
        }

    def update_custom_buffers(self, main_controller, t):
        mc = main_controller
        in_control = mc._state == State.CUSTOM_CTRL
        if (
            not in_control
            or mc.go2stand_last_tick is None
            or t - mc.go2stand_last_tick > _SESSION_GAP_S
        ):
            mc.go2stand_session_start = t
            mc.go2stand_kick = 0.0
        mc.go2stand_last_tick = t if in_control else None
        mc.go2stand_clock = t - mc.go2stand_session_start
        if in_control and mc.go2stand_kick == 0.0 and mc.remote_controller.B[0]:
            mc.go2stand_kick = 1.0
            print("go2stand: B -- kick-up once the crouch has settled")

    def get_custom_obs_pieces(self):
        return {"go2stand_command": self._get_obs_go2stand_command}

    @staticmethod
    def _get_obs_go2stand_command(main_controller, lowstate_msg):
        return torch.tensor(
            [main_controller.go2stand_clock, main_controller.go2stand_kick]
        )
