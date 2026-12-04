"""go2stand: kick up into a handstand on the front feet and balance there.

The CustomConfig interface (task_name ... get_custom_obs_pieces) describes the
policy, like go2trot_base.py. Every value is written out, copied from the
training config (gym/envs/go2/go2stand_config.py at the commit that trains the
policy); tests/unit_tests/test_go2stand_deploy.py checks each one against it.

go2stand needs more from the deploy than a policy loop, so this class also
has three optional members the standard deploy picks up when present:

    deploy_settings    control rate, gains and smoothing the policy trained
                       with (DeployConfig defaults are 100 Hz, kp 30 / kd 2
                       and a moving average; go2stand trained at 40 Hz,
                       kp 60 / kd 3 with its own target filter)
    bundle_provenance  run_dir -> extra fields for deploy_meta.json: the
                       curriculum stage the run reached, which the kick-up's
                       hand-over needs
    make_controller    wraps the RLController in go2_deploy/go2stand's
                       stance -> kick-up -> balance controller

Remote, once the script runs (robot standing under Unitree's controller):
    A  take over: ease into the kick-up's start stance (refused unless the
       robot is standing still)
    B  kick up into the handstand; the policy takes over mid-swing
    X  e-stop, as always
The policy also asks for an e-stop by itself if the body tips more than
fall_tilt (34 deg) from the handstand.
"""

import os

from go2_deploy.custom_implementation.custom_config import CustomConfig

_HERE = os.path.dirname(os.path.abspath(__file__))


class Go2StandBase(CustomConfig):
    task_name = "go2stand"

    # Runner config actor.obs is [base_ang_vel, projected_gravity_meas,
    # dof_pos_meas, dof_vel, dof_pos_target]; the *_meas pieces are the
    # sensor readings (with simulated sensor errors in training), which on
    # the robot are the built-in projected_gravity and dof_pos_obs.
    obs_vector = [
        "base_ang_vel",
        "projected_gravity",
        "dof_pos_obs",
        "dof_vel",
        "dof_pos_target",
    ]

    custom_obs_sizes = {}

    # The handstand pose (init_state.default_joint_angles): FL, FR, RL, RR;
    # hip, thigh, calf in each leg. Actions are offsets from it.
    default_dof_pos = [
        -0.1084, -1.007, -0.9869,
        0.1084, -1.007, -0.9869,
        0.0273, 0.8458, -1.4358,
        -0.0273, 0.8458, -1.4358,
    ]  # fmt: skip

    class DeployScaling:
        base_ang_vel = 0.3
        projected_gravity = 1.0
        dof_pos_obs = 4 * [1.0472, 2.53075, 0.94247]  # scaling.dof_pos_meas
        dof_vel = 4 * [2.0, 2.0, 4.0]
        dof_pos_target = 4 * [0.1, 0.2, 0.2]

    deploy_settings = {
        "ctrl_freq": 40,  # control.ctrl_frequency
        "kp": 60.0,  # control.stiffness, every joint
        "kd": 3.0,  # control.damping, every joint
        # go2stand filters its own targets (Controller below), exactly as in
        # training; the deploy's moving average on top would be a second one.
        "exp_moving_avg": False,
    }

    class Controller:
        """Everything go2_deploy/go2stand needs beyond the policy."""

        # PD-target post-processing, as Go2Stand._pre_decimation_step:
        # action * action_scale, clip to +/-max_dof_pos_target, keep
        # target_range_margin off the joint stops, low-pass, slew limit.
        action_scale = 4 * [0.1, 0.2, 0.2]  # scaling.dof_pos_target
        max_dof_pos_target = 1.5
        target_range_margin = 0.05
        target_filter_alpha = 0.5
        target_slew_fraction = 0.7
        # Joint stops and rated speeds (resources/robots/go2 URDF)
        joint_lower = 2 * [-1.0472, -1.5708, -2.7227] + 2 * [-1.0472, -0.5236, -2.7227]
        joint_upper = 2 * [1.0472, 3.4907, -0.83776] + 2 * [1.0472, 4.5379, -0.83776]
        rated_joint_speed = 4 * [30.1, 30.1, 15.7]

        # Trunk pitch of the handstand (pi/2 is vertical) and the tilt from it
        # past which the deploy e-stops (termination.max_attitude_error)
        handstand_pitch = 1.58078  # reward_settings.handstand_pitch
        fall_tilt = 0.6

        # Before the kick-up: the stance A eases into (used only without a
        # kick-up plan; with one, the plan's start pose), over stance_ramp_s.
        stance_dof_pos = 4 * [0.0, 0.66, -1.36]  # Go2Cfg default pose
        stance_ramp_s = 2.0
        # A is refused unless the robot is this still and upright
        engage_max_body_rate = 0.3  # rad/s, gyro norm
        engage_max_joint_speed = 0.5  # rad/s, any joint
        engage_min_upright = 0.9  # -projected_gravity z

        # The kick-up: a trajectory-optimized plan (experiments/go2_kickup),
        # handed over to the policy once the state is inside a curriculum
        # stage the policy reached. Stage membership is HandstandPendulum's
        # (gym/envs/go2/go2stand_curriculum.py) with these constants:
        kickup_plan = os.path.normpath(
            os.path.join(_HERE, "..", "go2stand", "kickup_plan.npz")
        )
        pendulum_mass = 16.2764  # reward_settings.handstand_mass
        pendulum_length = 0.57256  # reward_settings.handstand_pendulum_length
        pendulum_inertia = 5.7767  # reward_settings.handstand_inertia
        stage_lean_cap = 0.6  # termination.max_attitude_error
        # HandstandPendulum.schedule(curriculum.start_energy 0.05, ratio 1.5,
        # max_lean_step 0.0436), joules
        stage_energies = [
            0.05, 0.07500000000000001, 0.11250000000000002, 0.16875,
            0.25312500000000004, 0.37968750000000007, 0.56953125,
            0.8542968750000001, 1.2814453125, 1.9221679687500002,
            2.8200314757775975, 3.8862961601582247, 5.118935416449314,
            6.5156064179004884, 8.073654569368081, 9.79011855279492,
            11.661735955665845, 13.684949471741005, 15.855913662281546,
        ]  # fmt: skip
        # Hip angles of the balance pose the kick-up swings into
        # (FRONT_HIP_TARGET, REAR_HIP_TARGET)
        front_hip_target = 0.1084
        rear_hip_target = 0.0273

    # -- the CustomConfig interface: no custom buffers or obs pieces --------

    def get_custom_buffers_dict(self):
        return {}

    def update_custom_buffers(self, main_controller, t):
        pass

    def get_custom_obs_pieces(self):
        return {}

    # -- optional members, see the module docstring --------------------------

    def bundle_provenance(self, run_dir):
        """The curriculum stage the run's checkpoint reached (on the PC, at
        export; the same checkpoint setup_actor loads)."""
        import torch

        from gym.utils.helpers import select_model

        path = os.path.join(run_dir, select_model(run_dir, -1))
        state = torch.load(path, map_location="cpu", weights_only=True)
        stage = state.get("env_state", {}).get("curriculum_stage_max")
        return {} if stage is None else {"curriculum_stage_max": int(stage)}

    def make_controller(self, cfg, rl_controller):
        from go2_deploy.go2stand.controller import build_controller

        provenance = (cfg.bundle_meta or {}).get("provenance", {})
        if cfg.bundle_meta is None and cfg.run_dir is not None:
            provenance = self.bundle_provenance(cfg.run_dir)  # tethered: no bundle
        stage = provenance.get("curriculum_stage_max")
        if stage is None:
            print(
                "go2stand: the policy's curriculum stage is unknown; the "
                "kick-up hands over only from the easiest states (stage 0)"
            )
            stage = 0
        return build_controller(cfg, self.Controller, rl_controller.policy, stage)
