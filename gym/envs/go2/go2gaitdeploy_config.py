"""go2gait trained under the course deployment defaults, so the policy runs
with go2_deploy/deploy_config.py unchanged (only the CustomConfig in
custom_implementation/ is ours): Kp 30, Kd 2, action smoothing with a 0.095 s
time constant, 100 Hz control and the deploy command limits. The default
posture is go2gait's own, declared in the CustomConfig. Adds 0-2 control steps
(0-20 ms) of randomized action latency, and left-right symmetric training
through PPO2Sym:

    uv run --frozen scripts/train.py --task=go2gaitdeploy --device=cuda:0 \\
        --headless --symmetry_mode={none,augment,mirror_loss} --seed=0
"""

from gym.envs.go2.go2gait_config import Go2GaitCfg, Go2GaitRunnerCfg


class Go2GaitDeployCfg(Go2GaitCfg):
    class control(Go2GaitCfg.control):
        # DeployConfig.kp, kd, ctrl_freq. At Kp 30, Kd 2 a 100 Hz simulation
        # is unstable (joint speeds near 40 rad/s under random targets), so
        # the physics runs at 200 Hz.
        stiffness = {"hip": 30.0, "thigh": 30.0, "calf": 30.0}
        damping = {"hip": 2.0, "thigh": 2.0, "calf": 2.0}
        ctrl_frequency = 100
        desired_sim_frequency = 200
        # DeployConfig.ema_time_const; Go2GaitDeploy applies the smoothing.
        ema_time_const = 0.095
        # Clip new targets before smoothing (see Go2GaitDeploy); the robot
        # does not clip, so the excess is penalized (dof_pos_target_excess).
        clip_dof_pos_target = True
        action_latency_steps_range = [0, 2]

    class commands(Go2GaitCfg.commands):
        class ranges(Go2GaitCfg.commands.ranges):
            # DeployConfig.command_limits: the joystick reaches these.
            lin_vel_y = 1.0
            yaw_vel = 3.0


class Go2GaitDeployRunnerCfg(Go2GaitRunnerCfg):
    class critic(Go2GaitRunnerCfg.critic):
        class reward(Go2GaitRunnerCfg.critic.reward):
            class weights(Go2GaitRunnerCfg.critic.reward.weights):
                dof_pos_target_excess = 1.0

    class algorithm(Go2GaitRunnerCfg.algorithm):
        symmetry_mode = "none"  # "none" | "augment" | "mirror_loss"
        mirror_loss_coef = 1.0  # used only by "mirror_loss"

    class runner(Go2GaitRunnerCfg.runner):
        experiment_name = "go2gaitdeploy"
        algorithm_class_name = "PPO2Sym"


class Go2GaitDeployTrotCfg(Go2GaitDeployCfg):
    """Trot-only specialist under the same settings (cost of multiple gaits)."""

    class commands(Go2GaitDeployCfg.commands):
        gaits = ["trot"]


class Go2GaitDeployTrotRunnerCfg(Go2GaitDeployRunnerCfg):
    class runner(Go2GaitDeployRunnerCfg.runner):
        experiment_name = "go2gaitdeploy_trot"


# Training with the action smoothing turned on gradually (task 015: plain PPO
# learns to walk without the smoothing but not with it from the start). Off
# for the first 300 iterations, full from iteration 900; one iteration is 16
# control steps per env (rollout 65536 / 4096 envs). The final policy runs
# with the full smoothing of the deploy defaults; evaluation turns the
# curriculum off.
_RAMP_STEPS = [300 * 16, 900 * 16]


class Go2GaitDeployRampCfg(Go2GaitDeployCfg):
    class control(Go2GaitDeployCfg.control):
        ema_curriculum_steps = _RAMP_STEPS


class Go2GaitDeployRampRunnerCfg(Go2GaitDeployRunnerCfg):
    class runner(Go2GaitDeployRunnerCfg.runner):
        experiment_name = "go2gaitdeploy_ramp"


class Go2GaitDeployRampTrotCfg(Go2GaitDeployTrotCfg):
    class control(Go2GaitDeployTrotCfg.control):
        ema_curriculum_steps = _RAMP_STEPS


class Go2GaitDeployRampTrotRunnerCfg(Go2GaitDeployRunnerCfg):
    class runner(Go2GaitDeployRunnerCfg.runner):
        experiment_name = "go2gaitdeploy_ramp_trot"


# Trained without the action smoothing, everything else at the deploy
# defaults. Course staff (Ed, 2026-11-25): policies trained without the
# smoothing work well with it turned on in deployment, and hardware tests may
# run with and/or without it. Evaluation reports both.
class Go2GaitDeployNoemaCfg(Go2GaitDeployCfg):
    class control(Go2GaitDeployCfg.control):
        ema_time_const = None


class Go2GaitDeployNoemaRunnerCfg(Go2GaitDeployRunnerCfg):
    class runner(Go2GaitDeployRunnerCfg.runner):
        experiment_name = "go2gaitdeploy_noema"


class Go2GaitDeployNoemaTrotCfg(Go2GaitDeployTrotCfg):
    class control(Go2GaitDeployTrotCfg.control):
        ema_time_const = None


class Go2GaitDeployNoemaTrotRunnerCfg(Go2GaitDeployRunnerCfg):
    class runner(Go2GaitDeployRunnerCfg.runner):
        experiment_name = "go2gaitdeploy_noema_trot"


# The policy for the robot test: the smoothing is on in half of the episodes
# and off in the others, because course staff may test with or without it
# (Ed, 2026-11-25). A policy trained without it walked at a quarter to a half
# of the commanded speed with the smoothing on (task 015 checkpoints).
class Go2GaitDeployEmaMixCfg(Go2GaitDeployCfg):
    class control(Go2GaitDeployCfg.control):
        ema_on_probability = 0.5


class Go2GaitDeployEmaMixRunnerCfg(Go2GaitDeployRunnerCfg):
    class runner(Go2GaitDeployRunnerCfg.runner):
        experiment_name = "go2gaitdeploy_emamix"
