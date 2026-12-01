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
        goal_height_range = [0.45, 0.65]
        auto_wait_range = [0.0, 1.0]
        settle_time = 0.3
        readiness_deadline = 2.0
        event_deadline = 3.0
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
