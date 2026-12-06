from gym.envs.go2.go2height_config import GO2_LEGS, Go2HeightCfg, Go2HeightRunnerCfg

# Proprioception shared by every rhythm policy; available on the robot.
PROPRIOCEPTION = [
    "base_ang_vel",
    "projected_gravity",
    "dof_pos_obs",
    "dof_vel",
    "dof_pos_target",
]
# Beat phase (sin, cos), squat frequency, amplitude, and center height (as an
# offset from the nominal center).
RHYTHM_OBS = ["squat_phase_obs", "squat_freq", "squat_amp", "squat_center_offset"]


class Go2RhythmCfg(Go2HeightCfg):
    """Stationary four-foot-stance squats that follow a periodic height reference."""

    class env(Go2HeightCfg.env):
        episode_length_s = 12

    class commands(Go2HeightCfg.commands):
        # Tempo-switch opportunities [s]. Amplitude and center stay fixed within
        # an episode, so a switch changes only the phase rate (phase-continuous).
        resampling_time = 4.0
        # Training squat frequencies [Hz]; other frequencies are held out.
        squat_freqs = [0.5, 0.75, 1.0, 1.5, 2.0]
        squat_amp_range = [0.02, 0.06]  # [m]
        squat_nominal_center = 0.27  # [m] reference for the observed offsets
        # stance_v1 used [0.25, 0.29] and barely responded to the center command.
        squat_center_range = [0.23, 0.31]  # [m]
        # center ± amp stays inside this band, away from the calf extension limit.
        squat_height_band = [0.21, 0.33]  # [m]
        # Cap on A (2 pi f)^2 / g: above 1 the feet must leave the ground.
        max_norm_accel = 0.8
        zero_amp_prob = 0.2  # standing episodes, to learn static height
        tempo_switch_prob = 0.3

        class ranges(Go2HeightCfg.commands.ranges):
            pass

    class init_state(Go2HeightCfg.init_state):
        # Feet under the thigh joints at the 0.27 m squat center (two-link IK),
        # so the COM sits over the middle of the support polygon. Go2Trot's
        # posture keeps every foot 9 cm behind its thigh joint: the COM was
        # 8.5 cm ahead of the support center and the front legs carried 72 % of
        # the weight, so stance_v1-v4 pushed their front feet ~0.2 m forward to
        # keep the rear feet loaded. Policy actions are offsets from this
        # posture, and foot_placement and reference_traj use its foot offset.
        default_joint_angles = {
            "hip_joint": 0.0,
            "thigh_joint": 0.9494,
            "calf_joint": -1.8988,
        }
        # Spawn standing (posture height + 5 mm). From Go2Cfg's 0.40 m the robot
        # fell for 0.15 s and stance_v3 swung its front feet forward in the air.
        pos = [0.0, 0.0, 0.275]

    class control(Go2HeightCfg.control):
        # No stepping: the gait reference is zero, so reference_traj tracks the
        # commanded-height IK posture with all four feet planted.
        gait_joint_amplitudes = 4 * [0.0, 0.0, 0.0]

    class push_robots(Go2HeightCfg.push_robots):
        # Prototype without pushes; random-phase pushes come with gate G3.
        toggle = False

    class asset(Go2HeightCfg.asset):
        class robot_layout(Go2HeightCfg.asset.robot_layout):
            # Thigh links locate the thigh joints for the foot-placement reward.
            body_groups = {
                "feet": [f"{leg}_foot" for leg in GO2_LEGS],
                "thighs": [f"{leg}_thigh" for leg in GO2_LEGS],
            }

    class reward_settings(Go2HeightCfg.reward_settings):
        # Go2Height's 0.1 m suits 0.15-0.38 m height commands, but for 2-6 cm
        # squats a 1 cm error cost only 6 % of the tracking reward.
        base_height_tracking_scale = 0.03  # [m]
        foot_contact_threshold = 5.0  # [N] vertical load for a foot in contact
        foot_placement_sigma = 0.1  # [m] foot offset scale in foot_placement
        # Projected-gravity tilt component (sin 6.9 deg) at which its orientation
        # term falls from 1 to 0.17. stance_v5 pitched 5-7 deg statically and
        # tilted up to 15 deg under DR after foot slips.
        orientation_scale = 0.12
        # dof_vel_limits penalizes speeds above this fraction of the URDF limit,
        # below the 0.8 safety gate. stance_v1 peaked at 0.87-0.91 on the calves.
        soft_dof_vel_limit = 0.7

    class scaling(Go2HeightCfg.scaling):
        squat_freq = 2.0
        squat_amp = 0.05
        squat_center_offset = 0.04
        height_target_offset = 0.08


class Go2RhythmRunnerCfg(Go2HeightRunnerCfg):
    """Policy C: observes the beat phase, squat frequency, amplitude, and center."""

    class actor(Go2HeightRunnerCfg.actor):
        obs = PROPRIOCEPTION + RHYTHM_OBS

    class critic(Go2HeightRunnerCfg.critic):
        # The same privileged critic for C and B', so only actor inputs differ.
        obs = (
            ["base_height", "base_lin_vel"]
            + PROPRIOCEPTION
            + ["height_target_offset"]
            + RHYTHM_OBS
        )

        class reward(Go2HeightRunnerCfg.critic.reward):
            class weights(Go2HeightRunnerCfg.critic.reward.weights):
                trot_support = 0.0
                swing_contact = 0.0
                # The IK reference assumes nominal foot positions and conflicted
                # with planted feet in stance_v1 (thigh off by 0.4-0.9 rad), so
                # it is now only a weak posture prior.
                reference_traj = 1.0
                stance_contact = 3.0
                foot_slip = 1.0
                dof_vel_limits = 5.0
                # stance_v2 settled into a wide stance (front feet ~0.2 m ahead
                # of the thigh joints) that capped its height and amplitude.
                foot_placement = 2.0

    class runner(Go2HeightRunnerCfg.runner):
        experiment_name = "go2rhythm"


class Go2RhythmReactiveRunnerCfg(Go2RhythmRunnerCfg):
    """Policy B': observes only the current height target (no phase or tempo)."""

    class actor(Go2RhythmRunnerCfg.actor):
        obs = PROPRIOCEPTION + ["height_target_offset"]

    class runner(Go2RhythmRunnerCfg.runner):
        experiment_name = "go2rhythm_reactive"
