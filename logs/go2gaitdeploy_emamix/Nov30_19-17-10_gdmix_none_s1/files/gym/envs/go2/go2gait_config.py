from gym.envs.go2.go2trot_config import Go2TrotCfg, Go2TrotRunnerCfg

ALL_GAITS = ["trot", "pace", "bound", "pronk"]


class Go2GaitCfg(Go2TrotCfg):
    class env(Go2TrotCfg.env):
        # Long enough for one command (and gait) switch per episode.
        episode_length_s = 10

    class init_state(Go2TrotCfg.init_state):
        # Without a joint reference the posture comes from the default angles.
        default_joint_angles = {
            "hip_joint": 0.0,
            "thigh_joint": 0.8,
            "calf_joint": -1.5,
        }

    class control(Go2TrotCfg.control):
        # go2gait was trained at 100 Hz, before go2trot moved to 50 Hz.
        ctrl_frequency = 100
        desired_sim_frequency = 100
        gait_freq = [1.5, 4.0]
        # No joint reference: the gait is defined by the rewards alone.
        gait_joint_offsets = 4 * [0.0, 0.0, 0.0]
        gait_joint_amplitudes = 4 * [0.0, 0.0, 0.0]

    class commands(Go2TrotCfg.commands):
        resampling_time = 5.0
        var = 0.5
        gaits = ALL_GAITS

        class ranges(Go2TrotCfg.commands.ranges):
            lin_vel_x = [-1.0, 0.0, 1.0, 2.0]
            lin_vel_y = 0.6
            yaw_vel = 2.0
            base_height = [0.20, 0.34]
            gait_frequency = [1.5, 4.0]  # [Hz]
            footswing_height = [0.04, 0.12]  # peak foot height above ground [m]

    class asset(Go2TrotCfg.asset):
        # Substring match on body names: Head_upper/Head_lower and every
        # *_thigh / *_thigh_rotor body. Added after a policy learned to rest
        # on its head with folded front legs.
        terminate_after_contacts_on = ["base", "Head", "thigh"]

    class reward_settings(Go2TrotCfg.reward_settings):
        # Standard deviation of the stance/swing edge smoothing [cycles].
        contact_smoothing = 0.07
        swing_force_sigma = 100.0  # [N^2]
        stance_slip_sigma = 0.25  # [(m/s)^2]
        foot_radius = 0.022  # collision sphere radius in the URDF [m]
        footswing_scale = 0.05  # [m]
        # Feet of the default stance (hip 0, thigh 0.8, calf -1.5) in the
        # base frame, FL, FR, RL, RR [m]; targets of raibert_heuristic.
        raibert_nominal_footholds = [
            [0.178, 0.142],
            [0.178, -0.142],
            [-0.209, 0.142],
            [-0.209, -0.142],
        ]
        raibert_stance_length = 0.387  # [m]

    class scaling(Go2TrotCfg.scaling):
        # One unit of action is 0.25 rad (hips 0.125 rad), as in Walk These
        # Ways. The inherited half joint range (0.5-1.3 rad) let exploration
        # noise drive the targets into the joint limits.
        dof_pos_target = 4 * [0.125, 0.25, 0.25]
        phase_frequency = 4.0
        footswing_height_command = 0.1


class Go2GaitRunnerCfg(Go2TrotRunnerCfg):
    class actor(Go2TrotRunnerCfg.actor):
        obs = [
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

    class critic(Go2TrotRunnerCfg.critic):
        obs = [
            "base_height",
            "base_lin_vel",
            "base_ang_vel",
            "projected_gravity",
            "commands",
            "gait_offsets",
            "phase_frequency",
            "base_height_command",
            "footswing_height_command",
            "gait_clock",
            "desired_contact",
            "dof_pos_obs",
            "dof_vel",
            "dof_pos_target",
        ]

        class reward(Go2TrotRunnerCfg.critic.reward):
            class weights(Go2TrotRunnerCfg.critic.reward.weights):
                # The go2trot weights go2gait was trained with, kept fixed
                # here so later go2trot tuning does not change this task.
                tracking_ang_vel = 2.0
                tracking_base_height = 2.0
                min_base_height = 0.0
                action_rate = 0.25
                action_rate2 = 0.025
                reference_traj = 0.0
                trot_support = 0.0
                swing_contact = 0.0
                swing_force = 2.0
                stance_slip = 1.0
                # Walk These Ways weights relative to its velocity tracking
                # (1.0), scaled to ours (4.0): footswing -30 (in m^2, summed
                # over the feet), Raibert -10, collision -5.
                footswing_height = 1.2
                raibert_heuristic = 40.0
                # Counts calf bodies touching anything (penalize_contacts_on =
                # ["calf"]). Without it the policies learned to kneel on the
                # rear shins, which neither the termination nor the foot-only
                # gait rewards notice.
                collision = 20.0

    class algorithm(Go2TrotRunnerCfg.algorithm):
        # The env clips joint targets at the limits, so action noise beyond
        # them costs almost no reward; with an entropy bonus the action std
        # then grew without bound (about 1 -> 12 over 1500 iterations) and the
        # policy learned to slam targets into the limits.
        entropy_coef = 0.0

    class runner(Go2TrotRunnerCfg.runner):
        experiment_name = "go2gait"
        max_iterations = 1500


class Go2GaitTrotCfg(Go2GaitCfg):
    """Trot-only specialist: same rewards, gait fixed to a trot."""

    class commands(Go2GaitCfg.commands):
        gaits = ["trot"]


class Go2GaitTrotRunnerCfg(Go2GaitRunnerCfg):
    class runner(Go2GaitRunnerCfg.runner):
        experiment_name = "go2gait_trot"


class Go2GaitFreeRunnerCfg(Go2GaitRunnerCfg):
    """Gait-free baseline: no contact-schedule rewards or gait observations."""

    class actor(Go2GaitRunnerCfg.actor):
        obs = [
            "base_ang_vel",
            "projected_gravity",
            "commands",
            "base_height_command",
            "dof_pos_obs",
            "dof_vel",
            "dof_pos_target",
        ]

    class critic(Go2GaitRunnerCfg.critic):
        obs = [
            "base_height",
            "base_lin_vel",
            "base_ang_vel",
            "projected_gravity",
            "commands",
            "base_height_command",
            "dof_pos_obs",
            "dof_vel",
            "dof_pos_target",
        ]

        class reward(Go2GaitRunnerCfg.critic.reward):
            class weights(Go2GaitRunnerCfg.critic.reward.weights):
                swing_force = 0.0
                stance_slip = 0.0
                footswing_height = 0.0
                raibert_heuristic = 0.0  # defined by the gait clock

    class runner(Go2GaitRunnerCfg.runner):
        experiment_name = "go2gait_free"
