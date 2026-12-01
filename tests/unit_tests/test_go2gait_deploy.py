"""go2gaitdeploy_emamix matches the course deployment (go2_deploy, unchanged)
with our custom implementation (custom_implementation/Kaifeng_Donghao.py).

A simulated state is written into a synthetic Unitree LowState message; the
deployment observation built from it must equal env.get_states(actor obs).
The custom implementation is self-contained, so its copies of the gait helpers
and the scaling are checked against the training code here.
"""

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from go2_deploy.deploy_config import DeployConfig
from go2_deploy.utility import deploy_utility
from go2_deploy.utility.import_custom_impl import CUSTOM_IMPL_DIR, load_custom_impl
from gym.envs.go2 import go2gait
from gym.envs.go2.go2gait import GAIT_OFFSETS
from gym.envs.go2.go2gaitdeploy import Go2GaitDeploy
from gym.envs.go2.go2gaitdeploy_config import (
    Go2GaitDeployCfg,
    Go2GaitDeployEmaMixCfg,
    Go2GaitDeployEmaMixRunnerCfg,
    Go2GaitDeployNoemaCfg,
    Go2GaitDeployRunnerCfg,
)
from gym.utils.task_registry import select_backend, task_registry

ours = load_custom_impl("go2gaitdeploy_emamix")
OUR_FILE = CUSTOM_IMPL_DIR / "Kaifeng_Donghao.py"


def _deploy_cfg():
    return DeployConfig(ours)


def _make_env(num_envs=1, latency=None, cfg_class=Go2GaitDeployNoemaCfg):
    cfg = cfg_class()
    cfg.seed = 0
    cfg.env.num_envs = num_envs
    cfg.push_robots.toggle = False
    cfg.domain_randomization.startup.contact_friction_range = None
    cfg.domain_randomization.startup.link_mass_scale_range = None
    cfg.domain_randomization.episode.scale_ranges = {}
    cfg.commands.resampling_time = 100
    cfg.control.action_latency_steps_range = latency
    task_registry.convert_frequencies_to_params(cfg, Go2GaitDeployRunnerCfg())
    return Go2GaitDeploy(cfg, "cpu", True, select_backend(cfg, "cpu", "mujoco"))


@pytest.fixture
def env():
    env = _make_env()
    try:
        yield env
    finally:
        env._backend.close()


@pytest.fixture
def env_ema():
    """go2gaitdeploy, the task trained with the deploy smoothing."""
    env = _make_env(cfg_class=Go2GaitDeployCfg)
    try:
        yield env
    finally:
        env._backend.close()


def test_training_matches_deploy_defaults(env):
    cfg = _deploy_cfg()
    assert env.cfg.control.ctrl_frequency == cfg.ctrl_freq
    torch.testing.assert_close(env.p_gains[0], torch.full((12,), cfg.kp))
    torch.testing.assert_close(env.d_gains[0], torch.full((12,), cfg.kd))
    default = env.default_dof_pos[0, env.actuated_dof_indices]
    torch.testing.assert_close(default, cfg.default_dof_pos)
    assert cfg.exp_moving_avg
    # go2gaitdeploy_emamix: the deploy smoothing in half of the episodes
    mix = Go2GaitDeployEmaMixCfg.control
    assert mix.ema_time_const == cfg.ema_time_const
    assert mix.ema_on_probability == 0.5
    for name in ("stiffness", "damping", "ctrl_frequency", "action_latency_steps_range"):
        assert getattr(mix, name) == getattr(Go2GaitDeployNoemaCfg.control, name)
    ranges = env.cfg.commands.ranges
    assert max(ranges.lin_vel_x) >= cfg.command_limits["lin_vel_x"]
    assert ranges.lin_vel_y >= cfg.command_limits["lin_vel_y"]
    assert ranges.yaw_vel >= cfg.command_limits["yaw_vel"]


def test_action_smoothing_follows_main_controller(env_ema):
    """go2gaitdeploy smooths as main_controller.py does:
    a = alpha * new + (1 - alpha) * a_previous."""
    env = env_ema
    alpha = _deploy_cfg().ema_smoothing_factor
    assert env.ema_alpha() == pytest.approx(alpha)
    generator = torch.Generator().manual_seed(0)
    smoothed = torch.zeros(12)
    for _ in range(5):
        raw = torch.randn(1, 12, generator=generator)
        env.set_states(["dof_pos_target"], raw)
        new = env.dof_pos_target[0].clone()
        env.step()
        smoothed = alpha * new + (1 - alpha) * smoothed
        torch.testing.assert_close(env.dof_pos_target[0], smoothed)


def _message(env):
    to_sdk = deploy_utility.QGYM_TO_UNITREE_JOINT_IDX
    q = env.dof_pos[0, env.actuated_dof_indices][to_sdk]
    dq = env.dof_vel[0, env.actuated_dof_indices][to_sdk]
    x, y, z, w = env.root_states[0, 3:7].tolist()  # simulator quaternion is xyzw
    return SimpleNamespace(
        motor_state=[
            SimpleNamespace(q=q[i].item(), dq=dq[i].item(), ddq=0.0) for i in range(12)
        ],
        imu_state=SimpleNamespace(
            quaternion=[w, x, y, z], gyroscope=env.base_ang_vel[0].tolist()
        ),
    )


def test_deploy_observation_equals_simulator(env):
    cfg = _deploy_cfg()
    env.gait_offsets[:] = torch.tensor(GAIT_OFFSETS[ours.gait])
    env.phase_frequency[:] = ours.gait_frequency
    env.base_height_command[:] = ours.base_height_command
    env.footswing_height_command[:] = ours.footswing_height_command
    generator = torch.Generator().manual_seed(0)
    for _ in range(25):
        env.commands[:] = torch.tensor([[0.6, -0.2, 0.4]])
        env.set_states(["dof_pos_target"], torch.randn(1, 12, generator=generator))
        env.step()

    controller = SimpleNamespace(cfg=cfg, obs_vec_size=cfg.obs_dim())
    for key, value in ours.get_custom_buffers_dict().items():
        setattr(controller, key, value)
    controller.last_command = env.commands[0].clone()
    controller.last_action = torch.zeros(2, 12)
    controller.last_action[0] = env.dof_pos_target[0]  # smoothed target [rad]
    controller.phase = env.phase[0, 0].item()

    expected = env.get_states(list(Go2GaitDeployEmaMixRunnerCfg.actor.obs))[0]
    actual = deploy_utility.lowstate_to_obs(controller, _message(env))
    assert actual.shape == expected.shape == (cfg.obs_dim(),)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_deploy_action_scale_matches_simulator(env):
    raw = torch.linspace(-1.0, 1.0, 12).unsqueeze(0)
    env.set_states(["dof_pos_target"], raw)
    scale = torch.tensor(_deploy_cfg().DeployScaling.dof_pos_target)
    torch.testing.assert_close(raw[0] * scale, env.dof_pos_target[0])


def test_phase_advances_at_the_commanded_frequency():
    controller = SimpleNamespace()
    for key, value in ours.get_custom_buffers_dict().items():
        setattr(controller, key, value)
    ours.update_custom_buffers(controller, 10.0)
    assert controller.phase == 0.0  # the first tick only records the time
    ours.update_custom_buffers(controller, 10.1)
    expected = 2 * math.pi * ours.gait_frequency * 0.1 % (2 * math.pi)
    assert controller.phase == pytest.approx(expected)


def test_unbounded_actions_are_clipped_before_smoothing_and_penalized(env):
    """A huge command cannot re-enter the observation (task 014 diverged
    when it did); the part outside the clip interval is penalized."""
    lower, upper = env.dof_pos_target_bounds()
    env.set_states(["dof_pos_target"], torch.full((1, 12), 1.0e6))
    env.step()
    assert torch.all(env.dof_pos_target <= upper + 1e-6)
    assert torch.isfinite(env.get_states(["dof_pos_target"])).all()
    assert env._reward_dof_pos_target_excess().item() < -1e6

    env.set_states(["dof_pos_target"], torch.zeros(1, 12))
    env.step()
    assert env._reward_dof_pos_target_excess().item() == 0.0


def test_smoothing_curriculum_ramps_to_the_deploy_value():
    """go2gaitdeploy_ramp: no smoothing before the ramp, full deploy smoothing
    after it, linear in the weight on the previous target in between."""
    from gym.envs.go2.go2gaitdeploy_config import Go2GaitDeployRampCfg

    full = DeployConfig(ours).ema_smoothing_factor
    start, end = Go2GaitDeployRampCfg.control.ema_curriculum_steps
    env = SimpleNamespace(
        cfg=SimpleNamespace(control=Go2GaitDeployRampCfg.control),
        dt=0.01,
        common_step_counter=0,
    )
    alpha = lambda steps: (  # noqa: E731
        setattr(env, "common_step_counter", steps),
        Go2GaitDeploy.ema_alpha(env),
    )[1]
    assert alpha(0) == 1.0 and alpha(start) == 1.0
    assert alpha((start + end) // 2) == pytest.approx(1 - 0.5 * (1 - full), rel=1e-3)
    assert alpha(end) == pytest.approx(full)
    assert alpha(10 * end) == pytest.approx(full)


def test_custom_implementation_is_self_contained():
    """Only the standard library, torch and go2_deploy: course staff run it in
    their checkout, which has no gym/envs/go2/go2gait*.py."""
    tree = ast.parse(Path(OUR_FILE).read_text())
    modules = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules.append(node.module)
    roots = {name.split(".")[0] for name in modules}
    assert roots <= {"math", "torch", "go2_deploy"}, roots


def test_copied_settings_match_training():
    impl, cfg_class, runner_class = (
        ours,
        Go2GaitDeployEmaMixCfg,
        Go2GaitDeployEmaMixRunnerCfg,
    )
    assert impl.task_name == runner_class.runner.experiment_name
    assert impl.obs_vector == list(runner_class.actor.obs)
    angles = cfg_class.init_state.default_joint_angles
    assert impl.default_dof_pos == 4 * [
        angles["hip_joint"],
        angles["thigh_joint"],
        angles["calf_joint"],
    ]
    trained = {
        key: getattr(cfg_class.scaling, key)
        for key in dir(cfg_class.scaling)
        if not key.startswith("_")
    }
    copied = {
        key: getattr(impl.DeployScaling, key)
        for key in dir(impl.DeployScaling)
        if not key.startswith("_")
    }
    assert copied == trained


def test_copied_gait_helpers_match_training():
    from go2_deploy.utility.import_custom_impl import _load_module

    module = _load_module(Path(OUR_FILE))
    assert module.GAIT_OFFSETS == go2gait.GAIT_OFFSETS
    generator = torch.Generator().manual_seed(0)
    phase = 20 * torch.rand(64, 1, generator=generator) - 10
    offsets = torch.rand(64, 3, generator=generator)
    expected = go2gait.foot_phases(phase, offsets)
    torch.testing.assert_close(module.foot_phases(phase, offsets), expected)
    torch.testing.assert_close(
        module.gait_clock(expected), go2gait.gait_clock(expected)
    )


def test_smoothing_is_on_in_about_half_of_the_episodes():
    """go2gaitdeploy_emamix: each env smooths like main_controller.py or not
    at all, drawn again at every reset."""
    env = _make_env(num_envs=256, cfg_class=Go2GaitDeployEmaMixCfg)
    try:
        alpha = _deploy_cfg().ema_smoothing_factor
        generator = torch.Generator().manual_seed(0)
        smoothed = torch.zeros(256, 12)
        for _ in range(3):
            raw = torch.randn(256, 12, generator=generator)
            env.set_states(["dof_pos_target"], raw)
            new = env.dof_pos_target.clone()
            env.step()
            on = env.ema_on.unsqueeze(1)
            smoothed = torch.where(on, alpha * new + (1 - alpha) * smoothed, new)
            torch.testing.assert_close(env.dof_pos_target, smoothed)
        first = env.ema_on.clone()
        assert 0.35 < first.float().mean().item() < 0.65
        env._reset_idx(torch.ones(256, dtype=torch.bool))
        assert not torch.equal(env.ema_on, first)  # redrawn at reset
        assert 0.35 < env.ema_on.float().mean().item() < 0.65
    finally:
        env._backend.close()


def test_r1_steps_through_the_gaits_and_l1_goes_back_to_trot():
    """Remote buttons: a press (not a hold) switches the gait offsets."""
    rc = SimpleNamespace(R1=[0, 0], L1=[0, 0])
    controller = SimpleNamespace(remote_controller=rc)
    for key, value in ours.get_custom_buffers_dict().items():
        setattr(controller, key, value)

    def tick(r1=0, l1=0):
        rc.R1[0], rc.L1[0] = r1, l1
        ours.update_custom_buffers(controller, 0.0)
        return controller.gait_offsets.tolist()

    assert tick() == GAIT_OFFSETS["trot"]
    assert tick(r1=1) == GAIT_OFFSETS["pronk"]
    assert tick(r1=1) == GAIT_OFFSETS["pronk"]  # held: no change
    tick()
    assert tick(r1=1) == GAIT_OFFSETS["pace"]
    tick()
    assert tick(r1=1) == GAIT_OFFSETS["bound"]
    tick()
    assert tick(r1=1) == GAIT_OFFSETS["trot"]  # wraps around
    tick()
    tick(r1=1)
    assert tick(l1=1) == GAIT_OFFSETS["trot"]
    obs = ours.get_custom_obs_pieces()["gait_offsets"](controller, None)
    assert obs.tolist() == GAIT_OFFSETS["trot"]


def test_without_a_remote_the_gait_stays_put():
    controller = SimpleNamespace()
    for key, value in ours.get_custom_buffers_dict().items():
        setattr(controller, key, value)
    ours.update_custom_buffers(controller, 0.0)
    assert controller.gait_offsets.tolist() == GAIT_OFFSETS[ours.gait]
