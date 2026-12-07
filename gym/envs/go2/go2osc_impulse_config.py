"""Settings for the fixed-trot net fore–aft impulse task."""

import math

from gym.envs.go2.go2_config import Go2RunnerCfg
from gym.envs.go2.go2osc_config import Go2OscCfg
from gym.envs.go2.go2osc_swing_config import Go2OscSwingCfg, Go2OscSwingRunnerCfg


class Go2OscImpulseCfg(Go2OscCfg):
    env = Go2OscSwingCfg.env
    reward_settings = Go2OscSwingCfg.reward_settings
    estimator_sensors = Go2OscSwingCfg.estimator_sensors
    push_robots = Go2OscSwingCfg.push_robots
    domain_randomization = Go2OscSwingCfg.domain_randomization

    class impulse:
        window_s = 0.24
        limit_bw_s = 0.025
        zero_probability = 0.25
        velocity_error_gain = 0.5
        cadence_hz = (1.5, 2.5)
        cadence_interval_s = (1.0, 2.5)

    class peak_force_training:
        range = (0.9 * math.pi / 4, 1.1 * math.pi / 4)
        command_step = 0.05 * math.pi / 4
        interval_s = 0.2


class Go2OscImpulseRunnerCfg(Go2RunnerCfg):
    class actor(Go2OscSwingRunnerCfg.actor):
        obs = [name for name in Go2RunnerCfg.actor.obs if name != "commands"] + [
            "peak_force_command",
            "phase_obs",
            "phase_frequency",
            "proprio_history",
            "impulse_obs",
        ]

        class noise(Go2RunnerCfg.actor.noise):
            base_ang_vel = 0.02
            projected_gravity = 0.01
            dof_pos_obs = 0.005
            dof_vel = 0.05

    class critic(Go2RunnerCfg.critic):
        obs = [name for name in Go2RunnerCfg.critic.obs if name != "commands"] + [
            "peak_force_command",
            "phase_obs",
            "phase_frequency",
            "measured_grf",
            "target_grf",
            "impulse_obs",
            "impulse_progress",
        ]

        class reward(Go2RunnerCfg.critic.reward):
            class weights(Go2RunnerCfg.critic.reward.weights):
                force_vertical_support = 12.0
                commanded_impulse_tracking = 2.0
                lateral_drift = 3.0
                yaw_drift = 1.0
                rear_swing_clearance = 0.5
                collision = 2.0
                min_base_height = 1.0
                tracking_lin_vel = 0.0
                tracking_ang_vel = 0.0
                ang_vel_xy = 0.0
                orientation = 0.75

            class termination_weight(Go2RunnerCfg.critic.reward.termination_weight):
                termination = 10.0

    class algorithm(Go2OscSwingRunnerCfg.algorithm):
        pass

    class runner(Go2RunnerCfg.runner):
        experiment_name = "go2osc_impulse"
        max_iterations = 2000
