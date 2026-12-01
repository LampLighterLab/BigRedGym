"""Ablations of go2gaitdeploy: why does plain PPO not learn to walk under the
deploy settings when Donghao's go2gait does?

Each go2gaitdeploy_abl_* task is go2gaitdeploy with one change undone, except
go2gaitdeploy_abl_dh, which is go2gait itself (Donghao's settings) run
through the same trainer (PPO2Sym, mode "none") and hardware.
"""

from gym.envs.go2.go2gait_config import Go2GaitCfg, Go2GaitRunnerCfg
from gym.envs.go2.go2gaitdeploy_config import Go2GaitDeployCfg, Go2GaitDeployRunnerCfg


def _runner(base, name):
    class Runner(base):
        class algorithm(base.algorithm):
            symmetry_mode = "none"
            mirror_loss_coef = 1.0

        class runner(base.runner):
            experiment_name = f"go2gaitdeploy_abl_{name}"
            algorithm_class_name = "PPO2Sym"

    Runner.__name__ = f"Go2GaitDeployAbl{name.capitalize()}RunnerCfg"
    return Runner


# Donghao's go2gait: Kp 20, Kd 0.5, 100 Hz physics, no smoothing or latency.
class Go2GaitDeployAblDhCfg(Go2GaitCfg):
    pass


Go2GaitDeployAblDhRunnerCfg = _runner(Go2GaitRunnerCfg, "dh")


# Command ranges back to go2gait's (lin_vel_y 0.6, yaw_vel 2.0).
class Go2GaitDeployAblCmdCfg(Go2GaitDeployCfg):
    class commands(Go2GaitDeployCfg.commands):
        class ranges(Go2GaitDeployCfg.commands.ranges):
            lin_vel_y = Go2GaitCfg.commands.ranges.lin_vel_y
            yaw_vel = Go2GaitCfg.commands.ranges.yaw_vel


Go2GaitDeployAblCmdRunnerCfg = _runner(Go2GaitDeployRunnerCfg, "cmd")


# No action smoothing.
class Go2GaitDeployAblNoemaCfg(Go2GaitDeployCfg):
    class control(Go2GaitDeployCfg.control):
        ema_time_const = None


Go2GaitDeployAblNoemaRunnerCfg = _runner(Go2GaitDeployRunnerCfg, "noema")


# No action latency.
class Go2GaitDeployAblNolatCfg(Go2GaitDeployCfg):
    class control(Go2GaitDeployCfg.control):
        action_latency_steps_range = None


Go2GaitDeployAblNolatRunnerCfg = _runner(Go2GaitDeployRunnerCfg, "nolat")


# go2gait's gains (Kp 20, Kd 0.5); physics stays at 200 Hz.
class Go2GaitDeployAblGainsCfg(Go2GaitDeployCfg):
    class control(Go2GaitDeployCfg.control):
        stiffness = dict(Go2GaitCfg.control.stiffness)
        damping = dict(Go2GaitCfg.control.damping)


Go2GaitDeployAblGainsRunnerCfg = _runner(Go2GaitDeployRunnerCfg, "gains")


# The go2trot entropy bonus (go2gait sets it to 0).
class Go2GaitDeployAblEntropyCfg(Go2GaitDeployCfg):
    pass


class Go2GaitDeployAblEntropyRunnerCfg(_runner(Go2GaitDeployRunnerCfg, "entropy")):
    class algorithm(Go2GaitDeployRunnerCfg.algorithm):
        symmetry_mode = "none"
        mirror_loss_coef = 1.0
        entropy_coef = 0.001
