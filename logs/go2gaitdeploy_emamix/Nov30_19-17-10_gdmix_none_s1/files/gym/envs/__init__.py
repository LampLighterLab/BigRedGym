import importlib

from gym.utils.task_registry import task_registry

# * To add a new env:
# * 1. add the base env and env class name and location to the class dict
# * 2. add the config name and location to the config dict
# * 3. add the runner confg name and location to the runner config dict
# * 3. register the task experiment name to the env/config/ppo classes

class_dict = {
    "LeggedRobot": ".base.legged_robot",
    "FixedRobot": ".base.fixed_robot",
    "Cartpole": ".cartpole.cartpole",
    "MiniCheetah": ".mini_cheetah.mini_cheetah",
    "MiniCheetahRef": ".mini_cheetah.mini_cheetah_ref",
    "MiniCheetahOsc": ".mini_cheetah.mini_cheetah_osc",
    "MIT_Humanoid": ".mit_humanoid.mit_humanoid",
    "HumanoidRunning": ".mit_humanoid.humanoid_running",
    "Pendulum": ".pendulum.pendulum",
    "Go2": ".go2.go2",
    "Go2Trot": ".go2.go2trot",
    "Go2TrotSym": ".go2.go2trotsym",
    "Go2Gait": ".go2.go2gait",
    "Go2GaitDeploy": ".go2.go2gaitdeploy",
}

config_dict = {
    "CartpoleCfg": ".cartpole.cartpole_config",
    "MiniCheetahCfg": ".mini_cheetah.mini_cheetah_config",
    "MiniCheetahRefCfg": ".mini_cheetah.mini_cheetah_ref_config",
    "MiniCheetahRefVSimCfg": ".mini_cheetah.mini_cheetah_ref_vsim_config",
    "MiniCheetahOscCfg": ".mini_cheetah.mini_cheetah_osc_config",
    "MiniCheetahSACCfg": ".mini_cheetah.mini_cheetah_SAC_config",
    "MITHumanoidCfg": ".mit_humanoid.mit_humanoid_config",
    "HumanoidRunningCfg": ".mit_humanoid.humanoid_running_config",
    "PendulumCfg": ".pendulum.pendulum_config",
    "PendulumSACCfg": ".pendulum.pendulum_SAC_config",
    "PendulumPSDCfg": ".pendulum.pendulum_PSD_config",
    "Go2Cfg": ".go2.go2_config",
    "Go2TrotCfg": ".go2.go2trot_config",
    "Go2GaitCfg": ".go2.go2gait_config",
    "Go2GaitDeployCfg": ".go2.go2gaitdeploy_config",
    "Go2GaitDeployTrotCfg": ".go2.go2gaitdeploy_config",
    "Go2GaitDeployRampCfg": ".go2.go2gaitdeploy_config",
    "Go2GaitDeployRampTrotCfg": ".go2.go2gaitdeploy_config",
    "Go2GaitDeployNoemaCfg": ".go2.go2gaitdeploy_config",
    "Go2GaitDeployNoemaTrotCfg": ".go2.go2gaitdeploy_config",
    "Go2GaitDeployEmaMixCfg": ".go2.go2gaitdeploy_config",
    "Go2GaitDeployAblDhCfg": ".go2.go2gaitdeploy_ablation_config",
    "Go2GaitDeployAblCmdCfg": ".go2.go2gaitdeploy_ablation_config",
    "Go2GaitDeployAblNoemaCfg": ".go2.go2gaitdeploy_ablation_config",
    "Go2GaitDeployAblNolatCfg": ".go2.go2gaitdeploy_ablation_config",
    "Go2GaitDeployAblGainsCfg": ".go2.go2gaitdeploy_ablation_config",
    "Go2GaitDeployAblEntropyCfg": ".go2.go2gaitdeploy_ablation_config",
    "Go2GaitTrotCfg": ".go2.go2gait_config",
}

runner_config_dict = {
    "CartpoleRunnerCfg": ".cartpole.cartpole_config",
    "MiniCheetahRunnerCfg": ".mini_cheetah.mini_cheetah_config",
    "MiniCheetahRefRunnerCfg": ".mini_cheetah.mini_cheetah_ref_config",
    "MiniCheetahRefVSimRunnerCfg": ".mini_cheetah.mini_cheetah_ref_vsim_config",
    "MiniCheetahOscRunnerCfg": ".mini_cheetah.mini_cheetah_osc_config",
    "MiniCheetahSACRunnerCfg": ".mini_cheetah.mini_cheetah_SAC_config",
    "MITHumanoidRunnerCfg": ".mit_humanoid.mit_humanoid_config",
    "HumanoidRunningRunnerCfg": ".mit_humanoid.humanoid_running_config",
    "PendulumRunnerCfg": ".pendulum.pendulum_config",
    "PendulumSACRunnerCfg": ".pendulum.pendulum_SAC_config",
    "PendulumPSDRunnerCfg": ".pendulum.pendulum_PSD_config",
    "Go2RunnerCfg": ".go2.go2_config",
    "Go2SymCfg": ".go2.go2sym_config",
    "Go2TrotSymCfg": ".go2.go2trotsym_config",
    "Go2TrotSymRunnerCfg": ".go2.go2trotsym_config",
    "Go2SymRunnerCfg": ".go2.go2sym_config",
    "Go2TrotRunnerCfg": ".go2.go2trot_config",
    "Go2GaitRunnerCfg": ".go2.go2gait_config",
    "Go2GaitDeployRunnerCfg": ".go2.go2gaitdeploy_config",
    "Go2GaitDeployTrotRunnerCfg": ".go2.go2gaitdeploy_config",
    "Go2GaitDeployRampRunnerCfg": ".go2.go2gaitdeploy_config",
    "Go2GaitDeployRampTrotRunnerCfg": ".go2.go2gaitdeploy_config",
    "Go2GaitDeployNoemaRunnerCfg": ".go2.go2gaitdeploy_config",
    "Go2GaitDeployNoemaTrotRunnerCfg": ".go2.go2gaitdeploy_config",
    "Go2GaitDeployEmaMixRunnerCfg": ".go2.go2gaitdeploy_config",
    "Go2GaitDeployAblDhRunnerCfg": ".go2.go2gaitdeploy_ablation_config",
    "Go2GaitDeployAblCmdRunnerCfg": ".go2.go2gaitdeploy_ablation_config",
    "Go2GaitDeployAblNoemaRunnerCfg": ".go2.go2gaitdeploy_ablation_config",
    "Go2GaitDeployAblNolatRunnerCfg": ".go2.go2gaitdeploy_ablation_config",
    "Go2GaitDeployAblGainsRunnerCfg": ".go2.go2gaitdeploy_ablation_config",
    "Go2GaitDeployAblEntropyRunnerCfg": ".go2.go2gaitdeploy_ablation_config",
    "Go2GaitTrotRunnerCfg": ".go2.go2gait_config",
    "Go2GaitFreeRunnerCfg": ".go2.go2gait_config",
}

task_dict = {
    "cartpole": ["Cartpole", "CartpoleCfg", "CartpoleRunnerCfg"],
    "mini_cheetah": ["MiniCheetah", "MiniCheetahCfg", "MiniCheetahRunnerCfg"],
    "mini_cheetah_ref": [
        "MiniCheetahRef",
        "MiniCheetahRefCfg",
        "MiniCheetahRefRunnerCfg",
    ],
    "mini_cheetah_ref_vsim": [
        "MiniCheetahRef",
        "MiniCheetahRefVSimCfg",
        "MiniCheetahRefVSimRunnerCfg",
    ],
    "mini_cheetah_osc": [
        "MiniCheetahOsc",
        "MiniCheetahOscCfg",
        "MiniCheetahOscRunnerCfg",
    ],
    "sac_mini_cheetah": [
        "MiniCheetahRef",
        "MiniCheetahSACCfg",
        "MiniCheetahSACRunnerCfg",
    ],
    "humanoid": ["MIT_Humanoid", "MITHumanoidCfg", "MITHumanoidRunnerCfg"],
    "humanoid_running": [
        "HumanoidRunning",
        "HumanoidRunningCfg",
        "HumanoidRunningRunnerCfg",
    ],
    "pendulum": ["Pendulum", "PendulumCfg", "PendulumRunnerCfg"],
    "sac_pendulum": ["Pendulum", "PendulumSACCfg", "PendulumSACRunnerCfg"],
    "psd_pendulum": ["Pendulum", "PendulumPSDCfg", "PendulumPSDRunnerCfg"],
    "go2": ["Go2", "Go2Cfg", "Go2RunnerCfg"],
    "go2sym": ["Go2", "Go2SymCfg", "Go2SymRunnerCfg"],
    "go2trotsym": ["Go2TrotSym", "Go2TrotSymCfg", "Go2TrotSymRunnerCfg"],
    "go2trot": ["Go2Trot", "Go2TrotCfg", "Go2TrotRunnerCfg"],
    "go2gait": ["Go2Gait", "Go2GaitCfg", "Go2GaitRunnerCfg"],
    "go2gaitdeploy": ["Go2GaitDeploy", "Go2GaitDeployCfg", "Go2GaitDeployRunnerCfg"],
    "go2gaitdeploy_trot": [
        "Go2GaitDeploy",
        "Go2GaitDeployTrotCfg",
        "Go2GaitDeployTrotRunnerCfg",
    ],
    "go2gaitdeploy_ramp": [
        "Go2GaitDeploy",
        "Go2GaitDeployRampCfg",
        "Go2GaitDeployRampRunnerCfg",
    ],
    "go2gaitdeploy_ramp_trot": [
        "Go2GaitDeploy",
        "Go2GaitDeployRampTrotCfg",
        "Go2GaitDeployRampTrotRunnerCfg",
    ],
    "go2gaitdeploy_noema": [
        "Go2GaitDeploy",
        "Go2GaitDeployNoemaCfg",
        "Go2GaitDeployNoemaRunnerCfg",
    ],
    "go2gaitdeploy_noema_trot": [
        "Go2GaitDeploy",
        "Go2GaitDeployNoemaTrotCfg",
        "Go2GaitDeployNoemaTrotRunnerCfg",
    ],
    "go2gaitdeploy_emamix": [
        "Go2GaitDeploy",
        "Go2GaitDeployEmaMixCfg",
        "Go2GaitDeployEmaMixRunnerCfg",
    ],
    "go2gaitdeploy_abl_dh": [
        "Go2Gait",
        "Go2GaitDeployAblDhCfg",
        "Go2GaitDeployAblDhRunnerCfg",
    ],
    "go2gaitdeploy_abl_cmd": [
        "Go2GaitDeploy",
        "Go2GaitDeployAblCmdCfg",
        "Go2GaitDeployAblCmdRunnerCfg",
    ],
    "go2gaitdeploy_abl_noema": [
        "Go2GaitDeploy",
        "Go2GaitDeployAblNoemaCfg",
        "Go2GaitDeployAblNoemaRunnerCfg",
    ],
    "go2gaitdeploy_abl_nolat": [
        "Go2GaitDeploy",
        "Go2GaitDeployAblNolatCfg",
        "Go2GaitDeployAblNolatRunnerCfg",
    ],
    "go2gaitdeploy_abl_gains": [
        "Go2GaitDeploy",
        "Go2GaitDeployAblGainsCfg",
        "Go2GaitDeployAblGainsRunnerCfg",
    ],
    "go2gaitdeploy_abl_entropy": [
        "Go2GaitDeploy",
        "Go2GaitDeployAblEntropyCfg",
        "Go2GaitDeployAblEntropyRunnerCfg",
    ],
    "go2gait_trot": ["Go2Gait", "Go2GaitTrotCfg", "Go2GaitTrotRunnerCfg"],
    "go2gait_free": ["Go2Gait", "Go2GaitCfg", "Go2GaitFreeRunnerCfg"],
}


def _load_declared_symbols(symbol_locations):
    loaded = {}
    for symbol, module in symbol_locations.items():
        loaded[symbol] = getattr(importlib.import_module(module, __name__), symbol)
        globals()[symbol] = loaded[symbol]
    return loaded


# Every declaration is required. Import and attribute failures intentionally
# abort registration instead of making a broken task disappear from the CLI.
_loaded = {}
for declarations in (class_dict, config_dict, runner_config_dict):
    _loaded.update(_load_declared_symbols(declarations))

for task_name, (class_name, config_name, runner_config_name) in task_dict.items():
    task_registry.register(
        task_name,
        _loaded[class_name],
        _loaded[config_name](),
        _loaded[runner_config_name](),
    )
