"""go2stand deploy vs the simulator it was trained in.

The deploy config (go2_deploy/custom_implementation/go2stand.py) writes every
number out instead of importing the training config, and the deploy
(go2_deploy/go2stand) re-implements the observation, the PD-target pipeline
and the curriculum's stage test. Each is checked here against the training
config and a constructed Go2Stand env, so a change on either side that
breaks parity fails a test instead of a robot. No Unitree SDK needed.
"""

import json
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from go2_deploy.deploy_config import DeployConfig
from go2_deploy.go2stand.controller import Go2StandController, ObsLayout, Phase
from go2_deploy.go2stand.kickup import (
    CurriculumStages,
    KickupCommand,
    PlannedKickup,
    planned_kickup,
)
from go2_deploy.go2stand.pipeline import TargetPipeline
from go2_deploy.policy_bundle import export_bundle, load_bundle
from go2_deploy.rl_controller import RLController
from go2_deploy.utility import deploy_utility
from go2_deploy.utility.import_custom_impl import load_custom_impl
from gym.envs.go2.go2_config import Go2Cfg
from gym.envs.go2.go2stand_config import (
    FRONT_HIP_TARGET,
    REAR_HIP_TARGET,
    Go2StandCfg,
    Go2StandRunnerCfg,
)
from gym.envs.go2.go2stand_curriculum import HandstandPendulum
from gym.utils.task_registry import task_registry
import gym.envs  # noqa: F401

N = 8
# Deploy observation name -> the sim state the trained actor reads
SIM_OBS_NAME = {
    "base_ang_vel": "base_ang_vel",
    "projected_gravity": "projected_gravity_meas",
    "dof_pos_obs": "dof_pos_meas",
    "dof_vel": "dof_vel",
    "dof_pos_target": "dof_pos_target",
}
LEGS = ("FL", "FR", "RL", "RR")


def _joints(angles):
    return [
        angles.get(f"{leg}_{j}_joint", angles.get(j))
        for leg in LEGS
        for j in ("hip", "thigh", "calf")
    ]


@pytest.fixture(scope="module")
def env():
    env_cfg, train_cfg = task_registry.get_cfgs(name="go2stand")
    env_cfg.env.num_envs = N
    env_cfg.seed = 3
    env_cfg.sim2real.enabled = False  # the robot's errors are real, not drawn
    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    env = task_registry.make_env("go2stand", env_cfg, device="cpu", headless=True)
    env.reset()
    return env


@pytest.fixture(scope="module")
def impl():
    return load_custom_impl("go2stand")


@pytest.fixture
def cfg(impl):
    return DeployConfig(impl)


@pytest.fixture(scope="module")
def settings(impl):
    return impl.Controller


# -- the written-out deploy config is the training config ---------------------


def test_observation_vector_is_the_trained_actors(impl):
    assert [SIM_OBS_NAME[o] for o in impl.obs_vector] == list(
        Go2StandRunnerCfg.actor.obs
    )
    assert impl.custom_obs_sizes == {}


def test_scaling_and_default_pose_are_the_trained_ones(impl):
    s = Go2StandCfg.scaling
    d = impl.DeployScaling
    assert d.base_ang_vel == s.base_ang_vel
    assert d.projected_gravity == getattr(s, "projected_gravity_meas", 1.0)
    assert d.dof_pos_obs == list(s.dof_pos_meas)
    assert d.dof_vel == list(s.dof_vel)
    assert d.dof_pos_target == list(s.dof_pos_target)
    assert impl.default_dof_pos == _joints(Go2StandCfg.init_state.default_joint_angles)


def test_rate_gains_and_smoothing_are_the_trained_ones(env, cfg):
    assert cfg.ctrl_freq == Go2StandCfg.control.ctrl_frequency
    assert cfg.ctrl_freq == pytest.approx(1.0 / env.dt)
    assert {cfg.kp} == set(Go2StandCfg.control.stiffness.values())
    assert {cfg.kd} == set(Go2StandCfg.control.damping.values())
    assert cfg.exp_moving_avg is False  # go2stand filters its own targets
    torch.testing.assert_close(env.default_dof_pos[0].cpu(), cfg.default_dof_pos)


def test_unknown_deploy_setting_is_refused(impl, monkeypatch):
    monkeypatch.setattr(type(impl), "deploy_settings", {"kpp": 60.0})
    with pytest.raises(KeyError, match="kpp"):
        DeployConfig(impl)


def test_controller_numbers_are_the_trained_ones(env, settings):
    c = Go2StandCfg.control
    assert settings.action_scale == list(Go2StandCfg.scaling.dof_pos_target)
    assert settings.max_dof_pos_target == c.max_dof_pos_target
    assert settings.target_range_margin == c.target_range_margin
    assert settings.target_filter_alpha == c.target_filter_alpha
    assert settings.target_slew_fraction == c.target_slew_fraction
    act = env.actuated_dof_indices
    limits = env.dof_pos_limits.index_select(0, act).cpu()
    torch.testing.assert_close(torch.tensor(settings.joint_lower), limits[:, 0])
    torch.testing.assert_close(torch.tensor(settings.joint_upper), limits[:, 1])
    torch.testing.assert_close(
        torch.tensor(settings.rated_joint_speed),
        env.dof_vel_limits.index_select(0, act).cpu(),
    )
    r = Go2StandCfg.reward_settings
    assert settings.handstand_pitch == r.handstand_pitch
    assert settings.fall_tilt == Go2StandCfg.termination.max_attitude_error
    assert settings.stage_lean_cap == Go2StandCfg.termination.max_attitude_error
    assert settings.pendulum_mass == r.handstand_mass
    assert settings.pendulum_length == r.handstand_pendulum_length
    assert settings.pendulum_inertia == r.handstand_inertia
    p = HandstandPendulum.from_config(Go2StandCfg())
    k = Go2StandCfg.curriculum
    schedule = [float(e) for e in p.schedule(k.start_energy, k.ratio, k.max_lean_step)]
    assert settings.stage_energies == schedule
    assert settings.front_hip_target == FRONT_HIP_TARGET
    assert settings.rear_hip_target == REAR_HIP_TARGET
    assert settings.stance_dof_pos == _joints(Go2Cfg.init_state.default_joint_angles)
    p = settings.handstand_pitch
    torch.testing.assert_close(
        torch.tensor([math.sin(p), 0.0, -math.cos(p)]),
        env._target_projected_gravity[0].cpu(),
    )


def test_pipeline_from_the_written_numbers_is_the_envs(env, cfg, settings):
    ours = TargetPipeline.from_settings(settings, cfg.default_dof_pos, env.dt)
    theirs = TargetPipeline.from_env(env)
    for name in ("scale", "lower", "upper", "step"):
        torch.testing.assert_close(getattr(ours, name), getattr(theirs, name))
    assert (ours.max_target, ours.alpha) == (theirs.max_target, theirs.alpha)


def test_stage_test_is_the_curriculums(settings):
    ours = CurriculumStages(
        settings.pendulum_mass,
        settings.pendulum_length,
        settings.pendulum_inertia,
        settings.handstand_pitch,
        settings.stage_lean_cap,
        settings.stage_energies,
    )
    p = HandstandPendulum.from_config(Go2StandCfg())

    def reference(pitch, rate):
        theta = pitch - p.base_pitch
        for i, eps in enumerate(settings.stage_energies):
            cap = min(p.max_lean_at_rest(eps), p.lean_cap)
            if abs(theta) > cap:
                continue
            lo, hi = (float(v) for v in p.rate_band(theta, eps))
            if lo <= abs(rate) <= hi and (lo == 0.0 or rate * theta <= 0.0):
                return i
        return None

    for lean in np.linspace(-0.7, 0.7, 57):
        for rate in np.linspace(-3.0, 3.0, 41):
            pitch = p.base_pitch + float(lean)
            assert ours.needed(pitch, float(rate)) == reference(pitch, float(rate))


# -- observation and targets vs the simulator ---------------------------------


def test_pipeline_matches_the_simulators(env, cfg, settings):
    pipe = TargetPipeline.from_settings(settings, cfg.default_dof_pos, env.dt)
    gen = torch.Generator().manual_seed(0)
    for trial in range(20):
        # Wide enough to hit the clip, the joint-stop clamp and the slew.
        previous = 0.6 * torch.randn(N, 12, generator=gen)
        action = 15.0 * torch.randn(N, 12, generator=gen)
        env.dof_pos_history[:, :12] = previous
        env.set_states(["dof_pos_target"], action)
        env._pre_decimation_step()
        for i in range(N):
            pipe.reset(previous[i])
            torch.testing.assert_close(
                pipe(action[i]), env.dof_pos_target[i].cpu(), rtol=0, atol=1e-6
            )


def _lowstate(env, i):
    """What the robot would report in env i's state, in Unitree's layout."""
    q = env.dof_pos[i].cpu()[deploy_utility.QGYM_TO_UNITREE_JOINT_IDX]
    dq = env.dof_vel[i].cpu()[deploy_utility.QGYM_TO_UNITREE_JOINT_IDX]
    xyzw = env.base_quat[i].cpu()
    return SimpleNamespace(
        motor_state=[
            SimpleNamespace(q=float(a), dq=float(b), ddq=0.0) for a, b in zip(q, dq)
        ],
        imu_state=SimpleNamespace(
            quaternion=[float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2])],
            gyroscope=[float(w) for w in env.base_ang_vel[i].cpu()],
        ),
    )


def test_observation_from_lowstate_matches_the_actors(env, cfg):
    gen = torch.Generator().manual_seed(1)
    for _ in range(3):
        env.set_states(["dof_pos_target"], 0.5 * torch.randn(N, 12, generator=gen))
        env.step()
    sim_obs = env.get_states(Go2StandRunnerCfg.actor.obs).cpu()
    assert sim_obs[:, 30:].abs().max() > 0  # targets non-trivial
    for i in range(N):
        controller = SimpleNamespace(
            cfg=cfg,
            obs_vec_size=cfg.obs_dim(),
            last_action=torch.stack([env.dof_pos_target[i].cpu(), torch.zeros(12)]),
        )
        obs = deploy_utility.lowstate_to_obs(controller, _lowstate(env, i))
        torch.testing.assert_close(obs, sim_obs[i], rtol=1e-5, atol=1e-5)


# -- the bundle carries the curriculum stage to the robot ---------------------


class _Policy(torch.nn.Module):
    num_obs, num_actions = 42, 12

    def forward(self, obs):
        return obs[:12] * 0.0 + 1.0


def _write_checkpoint(run_dir, it, stage):
    os.makedirs(run_dir, exist_ok=True)
    state = {"iter": it}
    if stage is not None:
        state["env_state"] = {"curriculum_stage": 0, "curriculum_stage_max": stage}
    torch.save(state, os.path.join(run_dir, f"model_{it}.pt"))


def test_export_records_the_stage_the_latest_checkpoint_reached(impl, tmp_path):
    run = tmp_path / "run"
    _write_checkpoint(run, 50, 3)
    _write_checkpoint(run, 5000, 12)
    assert impl.bundle_provenance(str(run)) == {"curriculum_stage_max": 12}
    _write_checkpoint(run, 5050, None)  # a checkpoint from before it was saved
    assert impl.bundle_provenance(str(run)) == {}


def _bundle(impl, tmp_path, provenance):
    out = tmp_path / "bundle"
    export_bundle(_Policy(), DeployConfig(impl), str(out), provenance)
    return load_bundle(str(out), impl)


def test_deploy_from_a_bundle_hands_over_inside_the_recorded_stage(impl, tmp_path):
    policy, cfg = _bundle(impl, tmp_path, {"curriculum_stage_max": 9})
    assert (cfg.ctrl_freq, cfg.kp, cfg.kd) == (40, 60.0, 3.0)
    meta = json.loads((tmp_path / "bundle" / "deploy_meta.json").read_text())
    assert meta["provenance"]["curriculum_stage_max"] == 9
    ctl = impl.make_controller(cfg, RLController(cfg, policy))
    assert isinstance(ctl, Go2StandController)
    assert ctl.kickup is not None and ctl.kickup.policy_stage == 9
    torch.testing.assert_close(ctl.policy(torch.zeros(42)), torch.ones(12))


def test_a_bundle_without_a_stage_hands_over_only_from_stage_0(impl, tmp_path, capsys):
    policy, cfg = _bundle(impl, tmp_path, {})
    ctl = impl.make_controller(cfg, RLController(cfg, policy))
    assert ctl.kickup.policy_stage == 0
    assert "unknown" in capsys.readouterr().out


# -- the controller -----------------------------------------------------------


class _Actor:
    def __init__(self, action):
        self.action = action
        self.calls = 0

    def __call__(self, obs):
        self.calls += 1
        return self.action


class _Kickup:
    def __init__(self, settings, cfg, duration=0.5):
        self.stance = torch.tensor(settings.stance_dof_pos)
        self.final = cfg.default_dof_pos + 0.05
        self.duration = duration
        self.hold = torch.linspace(1.0, 2.0, 12)
        self.done_args = []

    def stance_command(self):
        return KickupCommand(self.stance, torch.zeros(12), self.hold)

    def start(self, q_abs):
        self.q0 = q_abs.clone()

    def command(self, t):
        s = min(t / self.duration, 1.0)
        return KickupCommand(
            self.q0 + s * (self.final - self.q0), torch.full((12,), t), self.hold * 2
        )

    def done(self, t, pitch, rate):
        self.done_args.append((pitch, rate))
        return t >= self.duration


def _obs(cfg, q_offset, gravity):
    obs = torch.zeros(cfg.obs_dim())
    obs[3:6] = gravity
    obs[6:18] = q_offset / torch.as_tensor(cfg.DeployScaling.dof_pos_obs)
    return obs


def _controller(cfg, settings, kickup=None, action=None):
    actor = _Actor(torch.zeros(12) if action is None else action)
    pipe = TargetPipeline.from_settings(
        settings, cfg.default_dof_pos, 1.0 / cfg.ctrl_freq
    )
    ctl = Go2StandController(cfg, settings, actor, pipe, kickup)
    return ctl, actor, ctl.handstand_gravity


UPRIGHT = torch.tensor([0.0, 0.0, -1.0])


def _settle(ctl, cfg, settings, q_offset):
    for _ in range(int(settings.stance_ramp_s * cfg.ctrl_freq) + 2):
        target = ctl.act(_obs(cfg, q_offset, UPRIGHT))
    return target


def _stance(cfg, settings):
    return torch.tensor(settings.stance_dof_pos) - cfg.default_dof_pos


def test_stance_eases_from_the_measured_pose_without_a_jump(cfg, settings):
    ctl, actor, _ = _controller(cfg, settings)
    measured = _stance(cfg, settings) + 0.2
    first = ctl.act(_obs(cfg, measured, UPRIGHT))
    assert not ctl.fallen
    torch.testing.assert_close(first, ctl.pipeline.track(measured))
    target = _settle(ctl, cfg, settings, measured)
    torch.testing.assert_close(target, ctl.pipeline.track(_stance(cfg, settings)))
    assert ctl.stance_settled and actor.calls == 0


def test_b_without_a_kickup_is_refused(cfg, settings, capsys):
    ctl, actor, _ = _controller(cfg, settings)
    _settle(ctl, cfg, settings, torch.zeros(12))
    ctl.on_button_b()
    assert "no kick-up" in capsys.readouterr().out
    ctl.act(_obs(cfg, torch.zeros(12), UPRIGHT))
    assert ctl.phase == Phase.STANCE and actor.calls == 0


def test_b_before_the_stance_settles_is_refused(cfg, settings, capsys):
    ctl, _, _ = _controller(cfg, settings, kickup=_Kickup(settings, cfg))
    ctl.act(_obs(cfg, torch.zeros(12), UPRIGHT))
    ctl.on_button_b()
    assert "wait" in capsys.readouterr().out
    assert not ctl._kickup_requested


def test_kickup_hands_over_to_the_policy_without_a_jump(cfg, settings):
    kickup = _Kickup(settings, cfg)
    ctl, actor, handstand_g = _controller(
        cfg, settings, kickup, action=torch.full((12,), 10.0)
    )
    stance = _stance(cfg, settings)
    _settle(ctl, cfg, settings, stance)
    ctl.on_button_b()
    last = None
    while ctl.phase != Phase.BALANCE:
        last = ctl.act(_obs(cfg, stance, UPRIGHT))
        # Every kick-up tick sends the kick-up's speeds and torques along.
        assert ctl.feedforward is not None
        torch.testing.assert_close(ctl.feedforward[1], kickup.hold * 2)
    torch.testing.assert_close(last, kickup.final - cfg.default_dof_pos)
    first = ctl.act(_obs(cfg, kickup.final - cfg.default_dof_pos, handstand_g))
    assert not ctl.fallen and actor.calls == 1
    assert ctl.feedforward is None  # the policy commands positions only
    # A saturating action still only moves one slew step from the kick-up's
    # last target: the pipeline continued from what was really commanded.
    assert ((first - last).abs() <= ctl.pipeline.step + 1e-6).all()


def test_stance_eases_in_the_kickups_holding_torque(cfg, settings):
    kickup = _Kickup(settings, cfg)
    ctl, _, _ = _controller(cfg, settings, kickup)
    stance = _stance(cfg, settings)
    ctl.act(_obs(cfg, stance, UPRIGHT))
    torch.testing.assert_close(ctl.feedforward[1], torch.zeros(12))  # no jump
    _settle(ctl, cfg, settings, stance)
    torch.testing.assert_close(ctl.feedforward[1], kickup.hold)
    torch.testing.assert_close(ctl.feedforward[0], torch.zeros(12))


def test_kickup_is_told_the_measured_pitch_and_rate(cfg, settings):
    kickup = _Kickup(settings, cfg)
    ctl, _, _ = _controller(cfg, settings, kickup)
    _settle(ctl, cfg, settings, torch.zeros(12))
    ctl.on_button_b()
    pitch = 1.2
    gravity = torch.tensor([math.sin(pitch), 0.0, -math.cos(pitch)])
    obs = _obs(cfg, torch.zeros(12), gravity)
    layout = ObsLayout(cfg)
    obs[layout.slices["base_ang_vel"]] = (
        torch.tensor([0.1, 0.7, -0.2]) / layout.ang_vel_scale
    )
    ctl.act(obs)
    seen_pitch, seen_rate = kickup.done_args[-1]
    assert seen_pitch == pytest.approx(pitch, abs=1e-6)
    assert seen_rate == pytest.approx(0.7, abs=1e-6)


def test_pitch_reads_past_vertical(cfg):
    layout = ObsLayout(cfg)
    for pitch in (0.0, 0.5, math.pi / 2, 1.9):
        gravity = torch.tensor([math.sin(pitch), 0.0, -math.cos(pitch)])
        obs = _obs(cfg, torch.zeros(12), gravity)
        assert layout.pitch_and_rate(obs)[0] == pytest.approx(pitch, abs=1e-6)


def test_balance_asks_for_an_estop_past_the_trained_tilt(cfg, settings):
    ctl, actor, handstand_g = _controller(
        cfg, settings, _Kickup(settings, cfg, duration=0.0)
    )
    ctl.phase = Phase.BALANCE
    ctl.act(_obs(cfg, torch.zeros(12), handstand_g))
    assert not ctl.fallen
    # a four-leg stance is far off the handstand
    assert ctl.tilt(_obs(cfg, torch.zeros(12), UPRIGHT)) > settings.fall_tilt
    calls = actor.calls
    ctl.act(_obs(cfg, torch.zeros(12), UPRIGHT))
    assert ctl.fallen and actor.calls == calls
    ctl.engage()  # A again starts over
    assert not ctl.fallen and ctl.phase == Phase.STANCE


# -- the planned kick-up --------------------------------------------------


def _plan(liftoff=1.0, duration=2.0):
    t = np.array([0.0, liftoff, duration])
    q = np.zeros((7, 3))
    q[3:] = [[0.6, 0.0, -1.0], [-1.3, -1.1, -0.9], [0.6, 0.7, 0.8], [-1.4, -1.4, -1.4]]
    qd = np.ones((7, 3))
    tau = np.array(
        [[2.0, 4.0, 6.0], [8.0, 8.0, 8.0], [1.0, 1.0, 1.0], [-2.0, -2.0, -2.0]]
    )
    return dict(t=t, q=q, qd=qd, tau=tau, liftoff_index=1)


@pytest.fixture(scope="module")
def stages(settings):
    return planned_kickup(settings, 0).stages


def _planned(stages, policy_stage=0, **kw):
    return PlannedKickup(
        _plan(), stages, policy_stage, hip_target=(-0.1, 0.1, 0.03, -0.03), **kw
    )


def test_plan_commands_land_on_the_right_joints(stages):
    k = _planned(stages)
    c = k.command(0.0)
    # canonical order FL FR RL RR x hip thigh calf; a pair's torque is split
    torch.testing.assert_close(
        c.q,
        torch.tensor([0.0, 0.6, -1.3, 0.0, 0.6, -1.3, 0.0, 0.6, -1.4, 0.0, 0.6, -1.4]),
    )
    torch.testing.assert_close(
        c.tau,
        torch.tensor([0.0, 1.0, 4.0, 0.0, 1.0, 4.0, 0.0, 0.5, -1.0, 0.0, 0.5, -1.0]),
    )
    torch.testing.assert_close(c.dq[[1, 2, 4, 5]], torch.ones(4))
    assert c.dq[[0, 3, 6, 9]].abs().max() == 0  # hips not in the plan
    torch.testing.assert_close(k.command(1.5).tau[1], torch.tensor(2.5))  # interpolated


def test_hips_reach_the_balance_pose_by_the_end_of_the_swing(stages):
    k = _planned(stages)
    assert k.command(1.0).q[[0, 3, 6, 9]].abs().max() == 0  # still at lift-off
    torch.testing.assert_close(
        k.command(2.0).q[[0, 3, 6, 9]], torch.tensor([-0.1, 0.1, 0.03, -0.03])
    )
    after = k.command(5.0)
    assert after.dq.abs().max() == 0  # holds still once the plan is over
    torch.testing.assert_close(after.tau, k.command(2.0).tau)


def test_stance_command_holds_the_start_pose_with_its_torque(stages):
    k = _planned(stages)
    s, c = k.stance_command(), k.command(0.0)
    torch.testing.assert_close(s.q, c.q)
    torch.testing.assert_close(s.tau, c.tau)
    assert s.dq.abs().max() == 0


def test_stages_upright_and_still_is_the_first_stage(stages):
    assert stages.needed(stages.base_pitch, 0.0) == 0
    assert stages.needed(stages.base_pitch + 0.15, 0.0) > 0
    assert stages.needed(stages.base_pitch + 0.15, 0.0) < stages.needed(
        stages.base_pitch + 0.25, 0.0
    )
    assert stages.needed(0.0, 0.0) is None  # a four-leg stance is no handstand


def test_handover_waits_for_liftoff_then_a_stage_the_policy_reached(stages):
    k = _planned(stages, policy_stage=3)
    k.start(k.start_pose)
    upright = stages.base_pitch
    assert not k.done(0.5, upright, 0.0)  # before lift-off, whatever the IMU says
    assert not k.done(1.1, upright + 0.3, 0.0)  # too far for stage 3
    assert k.done(1.2, upright + 0.02, 0.0)


def test_handover_when_the_kick_is_past_its_best(stages):
    k = _planned(stages, policy_stage=0, worsen_stages=2)
    k.start(k.start_pose)
    base = stages.base_pitch
    leans = [0.40, 0.25, 0.15, 0.16, 0.30]
    results = [
        k.done(1.1 + 0.025 * i, base + lean, 0.0) for i, lean in enumerate(leans)
    ]
    assert results[:4] == [False] * 4 and results[4]


def test_handover_at_the_latest_after_the_plan_plus_grace(stages):
    k = _planned(stages, policy_stage=0, grace_s=0.25)
    k.start(k.start_pose)
    assert not k.done(2.2, 0.0, 0.0)
    assert k.done(2.25, 0.0, 0.0)


def test_the_shipped_plan_starts_from_the_deploy_stance_and_ends_at_the_handstand(
    cfg, settings
):
    assert os.path.exists(settings.kickup_plan)
    k = planned_kickup(settings, 0)
    torch.testing.assert_close(
        k.start_pose, torch.tensor(settings.stance_dof_pos), atol=0.02, rtol=0
    )
    end = k.command(k.duration).q
    assert (end - cfg.default_dof_pos).abs().max() < 0.2
    with np.load(settings.kickup_plan) as plan:
        assert str(plan["status"]) == "solved"
        assert abs(float(plan["q"][2, -1]) - k.stages.base_pitch) < math.radians(3.0)


def test_the_robot_side_never_imports_the_training_env_or_config():
    """The course rule: the deploy may not import the env / config files.
    Load the config and build the controller as deploy.py does, in a fresh
    interpreter, and look at what got imported."""
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent("""
        import sys, torch
        from go2_deploy.deploy_config import DeployConfig
        from go2_deploy.go2stand.controller import build_controller
        from go2_deploy.utility.import_custom_impl import load_custom_impl

        impl = load_custom_impl("go2stand")
        cfg = DeployConfig(impl)
        ctl = build_controller(cfg, impl.Controller, lambda o: torch.zeros(12), 12)
        ctl.act(torch.zeros(cfg.obs_dim()))
        training = ("gym.envs", "learning")
        leaked = sorted(m for m in sys.modules if m.startswith(training))
        print("LEAKED", leaked)
    """)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert "LEAKED []" in result.stdout, result.stdout
