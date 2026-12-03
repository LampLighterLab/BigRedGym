"""go2stand deploy vs the simulator it was trained in.

The deploy (go2_deploy/go2stand) re-implements two things the policy depends
on: the actor observation built from a LowState, and the PD-target pipeline.
Both are checked here against a constructed Go2Stand env, so a change on
either side that breaks parity fails a test instead of a robot. No Unitree
SDK needed.
"""

from types import SimpleNamespace

import pytest
import torch

from go2_deploy.go2stand.config import Go2StandDeployConfig, SIM_OBS_NAME
from go2_deploy.go2stand.controller import Go2StandController, Phase
from go2_deploy.go2stand.pipeline import TargetPipeline
from go2_deploy.utility import deploy_utility
from gym.envs.go2.go2stand_config import Go2StandRunnerCfg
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
        self.final = cfg.default_dof_pos + 0.05
        self.duration = duration

    def start(self, q_abs):
        self.q0 = q_abs.clone()

    def target(self, t):
        s = min(t / self.duration, 1.0)
        return self.q0 + s * (self.final - self.q0)

    def done(self, t):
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
    torch.testing.assert_close(last, kickup.final - cfg.default_dof_pos)
    first, fallen = ctl.act(_obs(cfg, kickup.final - cfg.default_dof_pos, handstand_g))
    assert not fallen and actor.calls == 1
    # A saturating action still only moves one slew step from the kick-up's
    # last target: the pipeline continued from what was really commanded.
    assert ((first - last).abs() <= ctl.pipeline.step + 1e-6).all()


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
