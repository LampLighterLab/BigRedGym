"""go2stand deploy vs the simulator it was trained in.

The deploy (go2_deploy/go2stand) re-implements two things the policy depends
on: the actor observation built from a LowState, and the PD-target pipeline.
Both are checked here against a constructed Go2Stand env, so a change on
either side that breaks parity fails a test instead of a robot. No Unitree
SDK needed.
"""

import math
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from go2_deploy.go2stand.config import Go2StandDeployConfig, SIM_OBS_NAME
from go2_deploy.go2stand.controller import Go2StandController, ObsLayout, Phase
from go2_deploy.go2stand.kickup import CurriculumStages, KickupCommand, PlannedKickup
from go2_deploy.go2stand.pipeline import TargetPipeline
from go2_deploy.utility import deploy_utility
from gym.envs.go2.go2stand_config import Go2StandCfg, Go2StandRunnerCfg
from gym.utils.task_registry import task_registry
import gym.envs  # noqa: F401

N = 8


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


@pytest.fixture
def cfg():
    return Go2StandDeployConfig()


def test_deploy_observation_layout_is_the_trained_actors():
    cfg = Go2StandDeployConfig()
    assert [SIM_OBS_NAME[o] for o in cfg.obs_vector] == list(
        Go2StandRunnerCfg.actor.obs
    )


def test_an_actor_input_the_robot_cannot_supply_is_refused(monkeypatch):
    monkeypatch.setattr(
        Go2StandRunnerCfg.actor,
        "obs",
        list(Go2StandRunnerCfg.actor.obs) + ["foot_slip"],
    )
    with pytest.raises(ValueError, match="deploy counterpart"):
        Go2StandDeployConfig()


def test_rate_gains_and_default_pose_are_the_trained_ones(env, cfg):
    assert cfg.ctrl_freq == pytest.approx(1.0 / env.dt)
    # Training scales kp / kd per episode around the nominal (domain
    # randomization); the deploy must sit at that nominal, mid-range.
    ranges = env.cfg.domain_randomization.episode.scale_ranges
    for gains, nominal, key in (
        (env.p_gains, cfg.kp, "p_gains"),
        (env.d_gains, cfg.kd, "d_gains"),
    ):
        low, high = ranges[key]
        ratio = gains.cpu() / nominal
        assert (ratio >= low - 1e-6).all() and (ratio <= high + 1e-6).all()
    torch.testing.assert_close(env.default_dof_pos[0].cpu(), cfg.default_dof_pos)


def test_pipeline_matches_the_simulators(env):
    pipe = TargetPipeline.from_env(env)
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
            obs_vec_size=sum(cfg.obs_sizes[o] for o in cfg.obs_vector),
            last_action=torch.stack([env.dof_pos_target[i].cpu(), torch.zeros(12)]),
        )
        obs = deploy_utility.lowstate_to_obs(controller, _lowstate(env, i))
        torch.testing.assert_close(obs, sim_obs[i], rtol=1e-5, atol=1e-5)


class _Actor:
    def __init__(self, action):
        self.action = action
        self.calls = 0

    def act_inference(self, obs):
        self.calls += 1
        return self.action.unsqueeze(0)


class _Kickup:
    def __init__(self, cfg, duration=0.5):
        self.stance = cfg.stance_dof_pos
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
    obs = torch.zeros(sum(cfg.obs_sizes[o] for o in cfg.obs_vector))
    obs[3:6] = gravity
    obs[6:18] = q_offset / torch.as_tensor(cfg.DeployScaling.dof_pos_obs)
    return obs


def _controller(env, cfg, kickup=None, action=None):
    actor = _Actor(torch.zeros(12) if action is None else action)
    handstand_g = env._target_projected_gravity[0].cpu()
    return (
        Go2StandController(
            cfg, actor, TargetPipeline.from_env(env), handstand_g, kickup
        ),
        actor,
        handstand_g,
    )


def test_stance_eases_from_the_measured_pose_without_a_jump(env, cfg):
    ctl, actor, _ = _controller(env, cfg)
    measured = cfg.stance_dof_pos - cfg.default_dof_pos + 0.2
    upright = torch.tensor([0.0, 0.0, -1.0])
    first, fallen = ctl.act(_obs(cfg, measured, upright))
    assert not fallen
    torch.testing.assert_close(first, ctl.pipeline.track(measured))
    ticks = int(cfg.stance_ramp_s * cfg.ctrl_freq) + 2
    for _ in range(ticks):
        target, _ = ctl.act(_obs(cfg, measured, upright))
    torch.testing.assert_close(
        target, ctl.pipeline.track(cfg.stance_dof_pos - cfg.default_dof_pos)
    )
    assert ctl.stance_settled and actor.calls == 0


def test_b_without_a_kickup_is_refused(env, cfg, capsys):
    ctl, actor, _ = _controller(env, cfg)
    upright = torch.tensor([0.0, 0.0, -1.0])
    for _ in range(int(cfg.stance_ramp_s * cfg.ctrl_freq) + 2):
        ctl.act(_obs(cfg, torch.zeros(12), upright))
    ctl.request_kickup()
    assert "no kick-up" in capsys.readouterr().out
    ctl.act(_obs(cfg, torch.zeros(12), upright))
    assert ctl.phase == Phase.STANCE and actor.calls == 0


def test_b_before_the_stance_settles_is_refused(env, cfg, capsys):
    ctl, _, _ = _controller(env, cfg, kickup=_Kickup(cfg))
    ctl.act(_obs(cfg, torch.zeros(12), torch.tensor([0.0, 0.0, -1.0])))
    ctl.request_kickup()
    assert "wait" in capsys.readouterr().out
    assert not ctl._kickup_requested


def test_kickup_hands_over_to_the_policy_without_a_jump(env, cfg):
    kickup = _Kickup(cfg)
    ctl, actor, handstand_g = _controller(
        env, cfg, kickup, action=torch.full((12,), 10.0)
    )
    upright = torch.tensor([0.0, 0.0, -1.0])
    stance = cfg.stance_dof_pos - cfg.default_dof_pos
    for _ in range(int(cfg.stance_ramp_s * cfg.ctrl_freq) + 2):
        ctl.act(_obs(cfg, stance, upright))
    ctl.request_kickup()
    last = None
    while ctl.phase != Phase.BALANCE:
        last, _ = ctl.act(_obs(cfg, stance, upright))
        # Every kick-up tick sends the kick-up's speeds and torques along.
        assert ctl.feedforward is not None
        torch.testing.assert_close(ctl.feedforward[1], kickup.hold * 2)
    torch.testing.assert_close(last, kickup.final - cfg.default_dof_pos)
    first, fallen = ctl.act(_obs(cfg, kickup.final - cfg.default_dof_pos, handstand_g))
    assert not fallen and actor.calls == 1
    assert ctl.feedforward is None  # the policy commands positions only
    # A saturating action still only moves one slew step from the kick-up's
    # last target: the pipeline continued from what was really commanded.
    assert ((first - last).abs() <= ctl.pipeline.step + 1e-6).all()


def test_stance_eases_in_the_kickups_holding_torque(env, cfg):
    kickup = _Kickup(cfg)
    ctl, _, _ = _controller(env, cfg, kickup)
    upright = torch.tensor([0.0, 0.0, -1.0])
    stance = cfg.stance_dof_pos - cfg.default_dof_pos
    ctl.act(_obs(cfg, stance, upright))
    torch.testing.assert_close(ctl.feedforward[1], torch.zeros(12))  # no jump
    for _ in range(int(cfg.stance_ramp_s * cfg.ctrl_freq) + 2):
        ctl.act(_obs(cfg, stance, upright))
    torch.testing.assert_close(ctl.feedforward[1], kickup.hold)
    torch.testing.assert_close(ctl.feedforward[0], torch.zeros(12))


def test_kickup_is_told_the_measured_pitch_and_rate(env, cfg):
    kickup = _Kickup(cfg)
    ctl, _, _ = _controller(env, cfg, kickup)
    upright = torch.tensor([0.0, 0.0, -1.0])
    for _ in range(int(cfg.stance_ramp_s * cfg.ctrl_freq) + 2):
        ctl.act(_obs(cfg, torch.zeros(12), upright))
    ctl.request_kickup()
    pitch = 1.2
    obs = _obs(
        cfg, torch.zeros(12), torch.tensor([math.sin(pitch), 0.0, -math.cos(pitch)])
    )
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
        obs = _obs(
            cfg, torch.zeros(12), torch.tensor([math.sin(pitch), 0.0, -math.cos(pitch)])
        )
        assert layout.pitch_and_rate(obs)[0] == pytest.approx(pitch, abs=1e-6)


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
def stages():
    return CurriculumStages(Go2StandCfg())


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


PLAN = os.path.join(
    os.path.dirname(Go2StandDeployConfig.kickup_plan), "kickup_plan.npz"
)


@pytest.mark.skipif(not os.path.exists(PLAN), reason="no kick-up plan")
def test_the_shipped_plan_starts_from_the_deploy_stance_and_ends_at_the_handstand(cfg):
    k = PlannedKickup.from_file(PLAN, Go2StandCfg(), policy_stage=0)
    torch.testing.assert_close(k.start_pose, cfg.stance_dof_pos, atol=0.02, rtol=0)
    end = k.command(k.duration).q
    assert (end - cfg.default_dof_pos).abs().max() < 0.2
    with np.load(PLAN) as plan:
        assert str(plan["status"]) == "solved"
        assert abs(float(plan["q"][2, -1]) - k.stages.base_pitch) < math.radians(3.0)


def test_balance_asks_for_an_estop_past_the_trained_tilt(env, cfg):
    ctl, actor, handstand_g = _controller(env, cfg, _Kickup(cfg, duration=0.0))
    ctl.phase = Phase.BALANCE
    _, fallen = ctl.act(_obs(cfg, torch.zeros(12), handstand_g))
    assert not fallen
    upright = torch.tensor([0.0, 0.0, -1.0])  # a four-leg stance is far off it
    assert ctl.tilt(_obs(cfg, torch.zeros(12), upright)) > cfg.fall_tilt
    calls = actor.calls
    _, fallen = ctl.act(_obs(cfg, torch.zeros(12), upright))
    assert fallen and actor.calls == calls
