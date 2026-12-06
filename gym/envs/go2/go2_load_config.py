"""Hip-load and foot-load tasks with direct velocity tracking."""

from gym.envs.go2.go2_config import Go2RunnerCfg
from gym.envs.go2.go2osc_config import Go2OscCfg, Go2OscRunnerCfg


class Go2LoadCfg(Go2OscCfg):
    class gait_training:
        enabled = False  # Use LoadGait instead of the signed-rate controller.

    class load_training:
        source = "hip"
        peak_resample_s = 2.0
        phase_curriculum_start = 300
        phase_curriculum_end = 1200
        swing_tolerance = 0.08  # body weights
        stance_fraction = 0.75
        cadence_range_hz = [0.8, 1.6]
        cadence_resample_s = 4.0
        cadence_slew_hz_per_s = 0.5
        initial_velocity_fraction = 0.5

    class peak_force_training:
        initial_range = [0.42, 0.58]
        range = [0.42, 0.58]

    class osc(Go2OscCfg.osc):
        omega = 1.2
        amplitude = 0.50


class Go2FootLoadCfg(Go2LoadCfg):
    class load_training(Go2LoadCfg.load_training):
        source = "foot"

    class peak_force_training(Go2LoadCfg.peak_force_training):
        range = [0.25, 0.75]


class Go2LoadRunnerCfg(Go2OscRunnerCfg):
    class actor(Go2OscRunnerCfg.actor):
        estimate_state = False
        obs = Go2RunnerCfg.actor.obs + [
            "peak_force_command", "phase_obs", "phase_frequency", "proprio_history",
        ]

    class critic(Go2OscRunnerCfg.critic):
        obs = Go2RunnerCfg.critic.obs + [
            "peak_force_command", "phase_obs", "phase_frequency",
            "measured_grf", "target_grf",
        ]

        class reward(Go2OscRunnerCfg.critic.reward):
            class weights(Go2OscRunnerCfg.critic.reward.weights):
                force_vertical_tracking = 4.0
                force_forward_tracking = 0.0
                forward_impulse_tracking = 0.0
                lateral_drift = 0.0
                yaw_drift = 0.0
                tracking_lin_vel = 3.0
                tracking_ang_vel = 2.0
                ang_vel_xy = 0.01
                min_base_height = 1.5
                orientation = 3.0

    class algorithm(Go2OscRunnerCfg.algorithm):
        velocity_loss_coef = 0.0
        grf_loss_coef = 0.0

    class runner(Go2OscRunnerCfg.runner):
        experiment_name = "go2hipload"


class Go2FootLoadRunnerCfg(Go2LoadRunnerCfg):
    class actor(Go2LoadRunnerCfg.actor):
        estimate_state = True
        # Torso +Z is tilted with the robot, so its force projection is signed.
        signed_grf = True

    class algorithm(Go2LoadRunnerCfg.algorithm):
        velocity_loss_coef = 1.0
        grf_loss_coef = 4.0

    class critic(Go2LoadRunnerCfg.critic):
        class reward(Go2LoadRunnerCfg.critic.reward):
            class weights(Go2LoadRunnerCfg.critic.reward.weights):
                force_vertical_tracking = 16.0
                action_rate = 0.35
                action_rate2 = 1.0

    class runner(Go2LoadRunnerCfg.runner):
        experiment_name = "go2footload"
