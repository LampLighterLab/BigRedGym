from gym.envs.go2.go2trot_config import Go2TrotCfg, Go2TrotRunnerCfg


class Go2JumpCfg(Go2TrotCfg):
    class env(Go2TrotCfg.env):
        episode_length_s = 7
        randomize_initial_episode_counters = False

    class init_state(Go2TrotCfg.init_state):
        # Two 0.213 m leg links at +/-0.75 rad, plus the 0.022 m foot.
        pos = [0.0, 0.0, 0.3337]
        default_joint_angles = {
            "hip_joint": 0.0,
            "thigh_joint": 0.75,
            "calf_joint": -1.5,
        }
        lin_vel = [0.0, 0.0, 0.0]
        ang_vel = [0.0, 0.0, 0.0]
        reset_mode = "reset_to_basic"

    class control(Go2TrotCfg.control):
        # The trot's 20 Nm/rad drive sags into non-foot contact from rest.
        stiffness = {"hip": 80.0, "thigh": 80.0, "calf": 80.0}
        damping = {"hip": 2.0, "thigh": 2.0, "calf": 2.0}
        ctrl_frequency = 50
        desired_sim_frequency = 200

    class push_robots(Go2TrotCfg.push_robots):
        toggle = False

    class jump:
        controller_contract = "legacy_v1"
        scheduled_training_trigger = "permissive"
        goal_height_range = [0.45, 0.65]
        auto_wait_range = [0.0, 1.0]
        settle_time = 0.3
        readiness_deadline = 2.0
        event_deadline = 3.0
        # Policy observation only; event deadlines use the uncapped elapsed time.
        timer_observation_cap = 5.0
        flight_confirmation_time = 0.01
        ascent_speed = 0.1
        support_force = 5.0
        stable_tilt = 10.0  # degrees
        stable_speed = 0.15
        stable_angular_speed = 0.5
        landing_time = 0.2
        recovery_time = 0.5

    class scaling(Go2TrotCfg.scaling):
        time_since_trigger = 1.0
        goal_height = 1.0


class Go2JumpRunnerCfg(Go2TrotRunnerCfg):
    class actor(Go2TrotRunnerCfg.actor):
        obs = [
            "base_ang_vel",
            "projected_gravity",
            "time_since_trigger",
            "goal_height",
            "dof_pos_obs",
            "dof_vel",
            "dof_pos_target",
            "phase_obs",
            "phase_frequency",
        ]

    class critic(Go2TrotRunnerCfg.critic):
        obs = [
            "base_height",
            "base_lin_vel",
            "base_ang_vel",
            "projected_gravity",
            "time_since_trigger",
            "goal_height",
            "dof_pos_obs",
            "dof_vel",
            "dof_pos_target",
            "phase_obs",
            "phase_frequency",
        ]

        # Independent nested classes deliberately replace every trot reward.
        class reward:
            class weights:
                jump_apex = 5.0
                jump_landing = 5.0
                jump_tilt = 0.1
                jump_drift = 0.2
                jump_postmotion = 0.1
                jump_torque = 0.01
                jump_action_change = 0.01
                jump_unsafe = 1.0
                jump_launch_velocity = 1.0
                jump_launch_delay = 1.1
                jump_ready_progress = 1.0
                jump_ready_completion = 5.0

            class termination_weight:
                jump_terminal_unsafe = 1.0

    class runner(Go2TrotRunnerCfg.runner):
        experiment_name = "go2jump"


class Go2JumpAlignedCfg(Go2JumpCfg):
    """Deployment interface with an explicit simulation-only 80/2 gain exception."""

    class env(Go2JumpCfg.env):
        num_envs = 2048

    class control(Go2JumpCfg.control):
        ctrl_frequency = 100
        action_ema_enabled = True
        action_ema_tau = 0.095
        gait_freq = [2.0, 2.0]

    class jump(Go2JumpCfg.jump):
        controller_contract = "deploy_v1"
        scheduled_training_trigger = "ready_or_terminate"
        scheduled_goal_heights = (0.45, 0.50)
        auto_trigger_delay = 0.3
        # Measured zero-residual standing body-origin height, not COM or reset z.
        standing_height = 0.319
        stable_height_tolerance = 0.04


class Go2JumpHardwareCfg(Go2JumpAlignedCfg):
    """Raw residuals with matched nominal training and onboard PD gains."""

    class control(Go2JumpAlignedCfg.control):
        stiffness = {"hip": 30.0, "thigh": 30.0, "calf": 30.0}
        action_ema_enabled = False


class Go2JumpStandingCfg(Go2JumpAlignedCfg):
    """Soft PD with the aligned action filter and longer ordinary waiting."""

    class control(Go2JumpAlignedCfg.control):
        stiffness = {"hip": 30.0, "thigh": 30.0, "calf": 30.0}

    class jump(Go2JumpAlignedCfg.jump):
        no_trigger_probability = 0.25
        auto_wait_range = [0.0, 2.7]  # added to auto_trigger_delay of 0.3 s


class Go2JumpAlignedRunnerCfg(Go2JumpRunnerCfg):
    class submission:
        seed = 17
        total_updates = 1000
        save_interval = 100

    class actor(Go2JumpRunnerCfg.actor):
        frequency = 100

    class algorithm(Go2JumpRunnerCfg.algorithm):
        # The frequency converter overwrites inherited gamma/lam before use.
        discount_horizon = 2.0
        GAE_bootstrap_horizon = 0.4
        rollout_size = 65536
        batch_size = 32768
        max_gradient_steps = 24

    class critic(Go2JumpRunnerCfg.critic):
        class reward(Go2JumpRunnerCfg.critic.reward):
            class weights(Go2JumpRunnerCfg.critic.reward.weights):
                jump_launch_velocity = 10.0
                jump_touchdown_stability = 5.0
