"""Smoke test: build the real Q2 go2trot environment with the Warp backend and
step it with the artifact policy in the coexist environment (Torch + JAX)."""

import os
import sys

sys.path.insert(0, os.path.abspath("BigRedGym"))

import torch  # noqa: E402
import gym.envs  # noqa: E402,F401
from gym.utils.helpers import set_seed  # noqa: E402
from gym.utils.task_registry import task_registry  # noqa: E402

env_cfg, train_cfg = task_registry.get_cfgs("go2trot")
env_cfg.env.num_envs = 1
env_cfg.env.episode_length_s = 100
env_cfg.commands.resampling_time = 9999
env_cfg.push_robots.toggle = False
env_cfg.seed = 0
train_cfg.seed = 0
train_cfg.runner.device = "cuda:0"
train_cfg.logging.enable_local_saving = False
task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
task_registry.set_log_dir_name(train_cfg)
set_seed(env_cfg.seed)

env = task_registry.make_env(
    "go2trot", env_cfg, device="cuda:0", headless=True, backend="mujoco"
)
print("backend", type(env._backend).__name__, "num_envs", env.num_envs)
runner = task_registry.make_alg_runner(env, train_cfg)
runner.load("artifacts/model_600.pt")
runner.switch_to_eval()
obs_names = list(runner.actor_cfg["obs"])
env.commands[:, 0] = 1.0
env.commands[:, 1:] = 0.0
torch.manual_seed(0)
for i in range(5):
    with torch.no_grad():
        obs = env.get_states(obs_names)
        act = runner.alg.actor.act_inference(obs)
    runner.set_actions(runner.actor_cfg["actions"], act)
    env.step()
print("obs0", obs[0, :6].tolist())
print("height", float(env.root_states[0, 2]), "phase", float(env.phase[0, 0]))
print("ok")
