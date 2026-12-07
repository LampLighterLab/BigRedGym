"""go2stand on the course deploy: the CustomConfig, and the kick-up inside the
exported policy.

The deploy is the course's, unmodified, so two things must hold:

* go2_deploy/custom_implementation/go2stand.py describes the policy exactly
  as it trained (obs layout, scaling, default pose), with every number
  written out and nothing imported from the training code;
* the exported policy.pt carries the whole sequence -- crouch, kick-up,
  hand-over, balance, fall latch -- as state of its own, driven only by the
  observation (gym/envs/go2/go2stand_kickup.py), and keeps it through
  go2_deploy.policy_bundle's trace, save and load.
"""

import copy
import math
import os
from types import SimpleNamespace

import pytest
import torch

import gym.envs  # noqa: F401
from go2_deploy.deploy_config import DeployConfig
from go2_deploy.policy_bundle import export_bundle, load_bundle
from go2_deploy.state import State
from go2_deploy.utility.import_custom_impl import load_custom_impl
from gym.envs.go2.go2stand_config import Go2StandCfg, Go2StandRunnerCfg
from gym.envs.go2.go2stand_kickup import BALANCE, FALLEN, KICK, STANCE
from gym.utils.task_registry import task_registry

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(scope="module")
def runner():
    env_cfg, train_cfg = task_registry.get_cfgs(name="go2stand")
    env_cfg.env.num_envs = 2
    train_cfg.runner.device = "cpu"
    train_cfg.logging.enable_local_saving = False
    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    task_registry.set_log_dir_name(train_cfg)
    env = task_registry.make_env(
        name="go2stand", env_cfg=env_cfg, device="cpu", headless=True
    )
    return task_registry.make_alg_runner(env, train_cfg)


@pytest.fixture
def cfg():
    return DeployConfig(load_custom_impl("go2stand"))


@pytest.fixture
def kick(runner):
    """A fresh copy of the actor's kick-up module, handing over in stage 8."""
    module = copy.deepcopy(runner.alg.actor.kickup)
    module.handover_stage.fill_(8)
    return module


# -- the CustomConfig matches the training config ---------------------------

DEPLOY_NAME = {
    "base_ang_vel": "base_ang_vel",
    "projected_gravity_meas": "projected_gravity",
    "dof_pos_meas": "dof_pos_obs",
    "dof_vel": "dof_vel",
    "dof_pos_target": "dof_pos_target",
    "kick_command": "go2stand_command",
}


def test_obs_vector_is_the_actors_in_order(runner, cfg):
    actor_obs = list(Go2StandRunnerCfg.actor.obs)
    assert [DEPLOY_NAME[n] for n in actor_obs] == cfg.obs_vector
    for name in actor_obs:
        assert cfg.obs_sizes[DEPLOY_NAME[name]] == runner.get_obs_size([name])
    assert cfg.obs_dim() == runner.alg.actor.num_obs == 44
    assert runner.alg.actor.num_policy_obs == 42


def test_scaling_is_the_trainings(runner, cfg):
    env = runner.env
    for name in Go2StandRunnerCfg.actor.obs:
        size = runner.get_obs_size([name])
        ours = torch.as_tensor(
            getattr(cfg.DeployScaling, DEPLOY_NAME[name]), dtype=torch.float
        ).expand(size)
        theirs = torch.as_tensor(env.scales.get(name, 1.0), dtype=torch.float)
        torch.testing.assert_close(ours, theirs.expand(size))


def test_default_pose_is_the_trainings(runner, cfg):
    env = runner.env
    theirs = env.default_dof_pos[0].index_select(0, env.actuated_dof_indices)
    torch.testing.assert_close(cfg.default_dof_pos, theirs, atol=1e-6, rtol=0)


def test_the_deploy_runs_the_gains_and_rate_the_policy_trained_with(cfg):
    control = Go2StandCfg.control
    assert cfg.ctrl_freq == control.ctrl_frequency
    assert {cfg.kp} == set(control.stiffness.values())
    assert {cfg.kd} == set(control.damping.values())
    assert cfg.ema_smoothing_factor == pytest.approx(control.target_filter_alpha)


def test_the_deploy_side_imports_no_training_code():
    """On the robot, loading the CustomConfig must not pull in gym.envs or
    learning (the class requirement, and the Jetson has no simulator)."""
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent("""
        import sys, torch
        from go2_deploy.deploy_config import DeployConfig
        from go2_deploy.utility.import_custom_impl import load_custom_impl

        cfg = DeployConfig(load_custom_impl("go2stand"))
        training = ("gym.envs", "learning")
        leaked = sorted(m for m in sys.modules if m.startswith(training))
        print("LEAKED", leaked)
    """)
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert "LEAKED []" in result.stdout, result.stdout


# -- the custom buffers: clock since A, and B ----------------------------------


def _controller(state=State.CUSTOM_CTRL, b=0):
    impl = load_custom_impl("go2stand")
    mc = SimpleNamespace(_state=state, remote_controller=SimpleNamespace(B=[b, 0]))
    for key, value in impl.get_custom_buffers_dict().items():
        setattr(mc, key, value)
    return impl, mc


def _command(impl, mc):
    return impl.get_custom_obs_pieces()["go2stand_command"](mc, None)


def test_the_clock_counts_from_a_and_restarts_after_a_gap():
    impl, mc = _controller()
    for t in (100.0, 100.01, 100.02):
        impl.update_custom_buffers(mc, t)
    assert _command(impl, mc).tolist() == pytest.approx([0.02, 0.0])
    impl.update_custom_buffers(mc, 130.0)  # e-stop, recovery, A again
    assert _command(impl, mc).tolist() == pytest.approx([0.0, 0.0])


def test_b_is_latched_for_the_session_only_in_custom_control():
    impl, mc = _controller(state=State.INTERMEDIATE, b=1)
    impl.update_custom_buffers(mc, 5.0)
    assert _command(impl, mc)[1] == 0.0
    impl, mc = _controller(b=1)
    impl.update_custom_buffers(mc, 5.0)
    mc.remote_controller.B = [0, 1]  # released
    impl.update_custom_buffers(mc, 5.01)
    assert _command(impl, mc)[1] == 1.0
    impl.update_custom_buffers(mc, 40.0)  # a new session forgets it
    assert _command(impl, mc)[1] == 0.0


# -- the kick-up state machine ----------------------------------------------


def _obs(
    kick, clock, b=0.0, q=None, gravity=(0.0, 0.0, -1.0), gyro=(0.0, 0.0, 0.0), y=None
):
    """A deploy observation: joints at q (absolute, default: the plan's
    crouch), previous filtered target y (offset, rad)."""
    o = torch.zeros(44)
    scale = kick.obs_scale
    q = kick.stance.clone() if q is None else torch.as_tensor(q, dtype=torch.float)
    y = torch.zeros(12) if y is None else y
    o[0:3] = torch.tensor(gyro) / scale[0:3]
    o[3:6] = torch.tensor(gravity) / scale[3:6]
    o[6:18] = (q - kick.default_dof_pos) / scale[6:18]
    o[30:42] = y / scale[30:42]
    o[42], o[43] = clock, b
    return o


def _filtered(kick, action, y_prev):
    """What the deploy's moving average turns the policy's action into."""
    a = kick.alpha
    return a * action * kick.action_scale + (1 - a) * y_prev


def test_the_moving_average_is_inverted_exactly(kick):
    """From A on, the motors get the crouch ramp itself, starting where the
    robot is: the policy undoes the deploy's filter using the y it sees."""
    q = kick.stance + 0.1
    y_prev = torch.full((12,), 0.3)  # whatever an earlier session left
    action = kick(_obs(kick, 0.0, q=q, y=y_prev), torch.zeros(12))
    y = _filtered(kick, action, y_prev)
    expected = q + kick.stance_offset - kick.default_dof_pos
    torch.testing.assert_close(y, expected, atol=1e-5, rtol=0)


def test_the_crouch_ends_in_the_plans_start_pose(kick):
    y = torch.zeros(12)
    for k in range(300):
        action = kick(_obs(kick, 0.01 * k, y=y), torch.zeros(12))
        y = _filtered(kick, action, y)
    torch.testing.assert_close(y + kick.default_dof_pos, kick.stance, atol=1e-5, rtol=0)
    assert int(kick.phase) == STANCE  # no B, no kick


def test_b_kicks_only_once_settled_and_still(kick):
    kick(_obs(kick, 0.0), torch.zeros(12))
    for t in (0.5, 1.0, 2.0, 2.4):  # B held during the ramp: waits
        kick(_obs(kick, t, b=1.0), torch.zeros(12))
        assert int(kick.phase) == STANCE
    kick(_obs(kick, 2.6, b=1.0, gyro=(0.0, 0.5, 0.0)), torch.zeros(12))
    assert int(kick.phase) == STANCE  # rocking: waits
    kick(_obs(kick, 2.61, b=1.0), torch.zeros(12))
    assert int(kick.phase) == KICK


def test_the_clock_going_back_restarts_the_sequence(kick):
    kick(_obs(kick, 0.0), torch.zeros(12))
    kick(_obs(kick, 2.6, b=1.0), torch.zeros(12))
    assert int(kick.phase) == KICK
    kick(_obs(kick, 0.0), torch.zeros(12))  # A again
    assert int(kick.phase) == STANCE


def _handstand_gravity(lean=0.0):
    p = Go2StandCfg.reward_settings.handstand_pitch + lean
    return (math.sin(p), 0.0, -math.cos(p))


def test_balance_is_the_network_clipped_like_training(kick):
    kick.phase.fill_(BALANCE)
    kick.t_prev.fill_(1.0)
    balance = torch.tensor([1.0, -1.0] + 10 * [100.0])
    out = kick(_obs(kick, 1.01, gravity=_handstand_gravity()), balance)
    offset = out * kick.action_scale
    scale = Go2StandCfg.scaling.dof_pos_target
    assert offset[:2].tolist() == pytest.approx([scale[0], -scale[1]])
    assert offset[2:].max().item() == pytest.approx(
        Go2StandCfg.control.max_dof_pos_target
    )


def test_a_fall_lets_the_joints_go_limp(kick):
    """Past fall_tilt the policy commands the measured pose (torque = -kd
    dq) and stays there until the next A."""
    kick.phase.fill_(BALANCE)
    kick.t_prev.fill_(1.0)
    q = kick.default_dof_pos + 0.2
    y_prev = torch.zeros(12)
    gravity = _handstand_gravity(Go2StandCfg.kickup.fall_tilt + 0.05)
    action = kick(_obs(kick, 1.01, q=q, gravity=gravity, y=y_prev), torch.zeros(12))
    assert int(kick.phase) == FALLEN
    torch.testing.assert_close(
        _filtered(kick, action, y_prev) + kick.default_dof_pos, q, atol=1e-5, rtol=0
    )
    kick(_obs(kick, 1.02, gravity=_handstand_gravity()), torch.zeros(12))
    assert int(kick.phase) == FALLEN


def test_the_stage_test_matches_the_curriculum_sets(runner, kick):
    """A state drawn from stage k's start set must need stage k or less:
    the policy hands over only into states its curriculum showed it."""
    env = runner.env
    pend = env._pendulum
    generator = torch.Generator().manual_seed(0)
    for k, eps in enumerate(env._curriculum_schedule):
        theta, rate = pend.sample(eps, 200, generator=generator)
        for th, r in zip(theta.tolist(), rate.tolist()):
            assert kick.stage_needed(pend.base_pitch + th, r) <= k
    assert kick.stage_needed(pend.base_pitch + 1.0, 0.0) == len(
        env._curriculum_schedule
    )


# -- through the course's own export and load ----------------------------------


def test_the_bundle_keeps_the_state_machine(runner, cfg, tmp_path):
    actor = runner.alg.actor
    actor.distribution = None
    actor.kickup.handover_stage.fill_(9)
    export_bundle(actor, cfg, str(tmp_path))
    policy, loaded = load_bundle(str(tmp_path))
    assert loaded.kp == 30.0 and loaded.kd == 2.0
    assert int(policy.kickup.handover_stage) == 9
    kick = policy.kickup
    with torch.no_grad():
        policy(_obs(kick, 0.0))
        assert int(kick.phase) == STANCE
        policy(_obs(kick, 2.6, b=1.0))
        assert int(kick.phase) == KICK
        policy(_obs(kick, 0.0))
        assert int(kick.phase) == STANCE


def test_the_hand_over_stage_is_the_configs_not_the_curriculums(runner, tmp_path):
    """It was the curriculum stage reached, which made a run that reached a
    lower stage hand over later. A checkpoint from then (stage 6 saved in its
    state dict) loads with the config's value, and saving keeps it."""
    fixed = Go2StandCfg.kickup.handover_stage
    runner.env.curriculum_stage_max = 7
    runner.log_dir = str(tmp_path)
    runner.it = 3
    runner.alg.actor.kickup.handover_stage.fill_(6)  # as an old run saved it
    runner.save()
    runner.load(str(tmp_path / "model_3.pt"))
    assert int(runner.alg.actor.kickup.handover_stage) == fixed

    runner.it = 4
    runner.save()
    state = torch.load(tmp_path / "model_4.pt", map_location="cpu")
    assert int(state["actor_state_dict"]["kickup.handover_stage"]) == fixed
    assert state["env_state"]["curriculum_stage_max"] == 7
