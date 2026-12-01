import math
from types import SimpleNamespace

import pytest
import torch

from gym.envs.go2.go2payload import Go2Payload


def test_lin_vel_tracking_charges_the_same_shortfall_at_any_speed():
    task = Go2Payload.__new__(Go2Payload)
    task.cfg = SimpleNamespace(reward_settings=SimpleNamespace(tracking_sigma=0.25))
    task.commands = torch.tensor([[0.5, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    task.base_lin_vel = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.0, 0.0, 0.0]])

    reward = task._reward_tracking_lin_vel()

    torch.testing.assert_close(reward[0], reward[1])
    assert reward[1] == pytest.approx(torch.exp(torch.tensor(-1.0)).item() - 0.1)
    assert reward[2] == pytest.approx(1.0)


def _stride_task(forward_speed, frequency, limit=0.6):
    task = Go2Payload.__new__(Go2Payload)
    task.cfg = SimpleNamespace(control=SimpleNamespace(stride_amplitude_max=limit))
    task.commands = torch.tensor([[forward_speed, 0.0, 0.0]])
    task.phase_frequency = torch.tensor([[frequency]])
    task.base_height_target = torch.tensor([[0.30]])
    task.gait_reference = torch.zeros(1, 12)
    task._gait_phase_offsets = torch.tensor([0.0, torch.pi, torch.pi, 0.0])
    return task


def _foot_x(thigh, calf, link=0.213):
    """Unitree leg forward kinematics: foot x relative to the thigh joint."""
    return -link * torch.sin(thigh) - link * torch.sin(thigh + calf)


def test_stride_moves_stance_foot_back_by_the_distance_the_body_travels():
    speed, frequency = 0.5, 2.0
    task = _stride_task(speed, frequency)
    task.default_dof_pos = torch.tensor([[0.0, 0.96, -1.36] * 4])
    # The reference stands at the commanded 0.30 m pose, not the default.
    pose = task.default_dof_pos + task._height_posture_offset()
    thigh = {}
    for name, phase in (("touchdown", 0.0), ("liftoff", torch.pi)):
        task.phase = torch.tensor([[phase]])
        # Front-left leg has no phase offset; calf is unchanged by the sweep.
        thigh[name] = pose[0, 1] + task._stride_offset()[0, 1]
    calf = pose[0, 2]
    travel = _foot_x(thigh["touchdown"], calf) - _foot_x(thigh["liftoff"], calf)

    # Half a cycle of stance at 0.5 m/s and 2 Hz.
    assert travel.item() == pytest.approx(speed / (2 * frequency), rel=0.05)


def test_stride_is_zero_when_stopped_reverses_and_saturates():
    task = _stride_task(0.0, 2.0)
    task.phase = torch.zeros(1, 1)
    assert not task._stride_offset().any()

    forward, reverse = _stride_task(1.0, 2.0), _stride_task(-1.0, 2.0)
    forward.phase = reverse.phase = torch.zeros(1, 1)
    torch.testing.assert_close(forward._stride_offset(), -reverse._stride_offset())

    fast = _stride_task(5.0, 1.0)
    fast.phase = torch.zeros(1, 1)
    assert fast._stride_offset()[0, 1::3].abs().max() == pytest.approx(0.6)


def test_configs_saved_before_the_stride_keep_stepping_in_place():
    task = _stride_task(1.0, 2.0)
    task.cfg.control = SimpleNamespace()
    task.phase = torch.zeros(1, 1)
    assert not task._stride_offset().any()


def _smoothing_task(**control):
    task = Go2Payload.__new__(Go2Payload)
    task.cfg = SimpleNamespace(control=SimpleNamespace(**control))
    task.dt = 0.02
    task.num_actuators = 12
    task._init_action_smoothing()
    return task


def test_action_smoothing_matches_the_deploy_runner_ema():
    task = _smoothing_task(action_ema_time_const=0.02)
    # deploy_config.py: alpha = -expm1(-(1 / ctrl_freq) / ema_time_const)
    assert task._action_ema_alpha == pytest.approx(1 - math.exp(-1.0))

    previous, new = torch.full((1, 12), 0.2), torch.full((1, 12), 1.0)
    # dof_pos_history holds 3 steps; the newest applied target comes first.
    task.dof_pos_history = torch.cat((previous, torch.zeros(1, 24)), dim=1)
    alpha = task._action_ema_alpha
    torch.testing.assert_close(
        task._smooth_dof_pos_target(new), alpha * new + (1 - alpha) * previous
    )


@pytest.mark.parametrize("control", [{}, {"action_ema_time_const": 0.0}])
def test_smoothing_is_off_when_disabled_or_absent_from_saved_configs(control):
    task = _smoothing_task(**control)
    task.dof_pos_history = torch.full((1, 36), 0.2)
    new = torch.full((1, 12), 1.0)
    torch.testing.assert_close(task._smooth_dof_pos_target(new), new)


def test_raw_action_rate_sees_jitter_the_ema_hides():
    task = _smoothing_task(action_ema_time_const=0.02)
    task.dof_pos_history = torch.zeros(1, 36)
    task.raw_action = torch.zeros(1, 12)
    task.last_raw_action = torch.zeros(1, 12)
    task._previous_dof_pos_target = torch.zeros(1, 12)
    # Alternating 25 Hz jitter, applied the way step() does it.
    for sign in (1.0, -1.0, 1.0, -1.0):
        task.dof_pos_target = torch.full((1, 12), 0.1 * sign)
        task._pre_decimation_step()
        task.dof_pos_history = task.dof_pos_history.roll(12)
        task.dof_pos_history[:, :12] = task.dof_pos_target

    torch.testing.assert_close(task._reward_raw_action_rate(), torch.tensor([-0.04]))
    applied = task.dof_pos_history[:, :12] - task.dof_pos_history[:, 12:24]
    assert applied.square().mean() < 0.5 * 0.04


def _foot_task(foot_z, contact_fz=(0.0,) * 4, foot_vx=(0.0,) * 4):
    """FL and RR at mid-swing, FR and RL at mid-stance; feet are bodies 0-3."""
    task = Go2Payload.__new__(Go2Payload)
    task.cfg = SimpleNamespace(reward_settings=SimpleNamespace(swing_height=0.08))
    task.phase = torch.full((1, 1), 1.5 * torch.pi)
    task._gait_phase_offsets = torch.tensor([0.0, torch.pi, torch.pi, 0.0])
    task.feet_indices = torch.arange(4)
    task._rigid_body_pos = torch.zeros(1, 4, 3)
    task._rigid_body_pos[..., 2] = torch.tensor(foot_z)
    task._rigid_body_lin_vel = torch.zeros(1, 4, 3)
    task._rigid_body_lin_vel[..., 0] = torch.tensor(foot_vx)
    task.contact_forces = torch.zeros(1, 4, 3)
    task.contact_forces[..., 2] = torch.tensor(contact_fz)
    return task


def test_swing_height_penalizes_dragging_swing_feet_only():
    on_ground = 0.022
    dragging = _foot_task([on_ground] * 4)
    # Both swing feet are a full apex short; stance feet don't count.
    torch.testing.assert_close(dragging._reward_swing_height(), torch.tensor([-0.5]))

    lifted = _foot_task([on_ground + 0.10, on_ground, on_ground, on_ground + 0.08])
    torch.testing.assert_close(lifted._reward_swing_height(), torch.tensor([0.0]))


def test_swing_height_target_lands_softly():
    task = _foot_task([0.022] * 4)
    # FL leg phase over its swing (pi, 2 pi): liftoff, mid-swing, touchdown.
    phases = torch.tensor([1.0, 1.25, 1.5, 1.9375, 2.0 - 1e-4]) * torch.pi
    height = []
    for phase in phases:
        task.phase = phase.reshape(1, 1)
        height.append(task._swing_height_target()[0, 0])
    height = torch.stack(height)
    torch.testing.assert_close(height[2], torch.tensor(0.08))
    torch.testing.assert_close(height[1], torch.tensor(0.04))
    # A plain half-sine still asks for 1.6 cm here and lands at 1 m/s at 2 Hz.
    assert height[3] < 0.004
    assert height[[0, 4]].abs().max() < 1e-6

    task.phase = torch.full((1, 1), 0.5 * torch.pi)  # FL mid-stance
    assert task._swing_height_target()[0, 0] == 0.0


def test_feet_slip_counts_light_contact_but_not_airborne_feet():
    # FL drags under light load, FR is a planted stance foot, RR moves in air.
    task = _foot_task(
        [0.022] * 4, contact_fz=(5.0, 80.0, 80.0, 0.0), foot_vx=(1.0, 0.0, 0.0, 2.0)
    )
    torch.testing.assert_close(task._reward_feet_slip(), torch.tensor([-0.25]))


def _delay_task(action_delay_range):
    task = Go2Payload.__new__(Go2Payload)
    control = SimpleNamespace(decimation=4)
    if action_delay_range is not None:
        control.action_delay_range = action_delay_range
    task.cfg = SimpleNamespace(control=control)
    task.dt = 0.02
    task.num_envs = 3
    task.device = "cpu"
    task.dof_pos_target = torch.zeros(3, 12)
    task._init_action_delay()
    return task


def test_action_delay_holds_the_previous_target_for_its_substeps():
    task = _delay_task([0.0, 0.02])
    assert task._action_delay_bounds == (0, 4)
    task.action_delay[:] = torch.tensor([[0], [2], [4]])
    task._previous_dof_pos_target[:] = -1.0
    task.dof_pos_target = torch.ones(3, 12)
    task._substep = 0

    applied = torch.stack([task._pd_position_target()[:, 0] for _ in range(4)])
    expected = torch.tensor(
        [[1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [1.0, 1.0, -1.0]]
    )
    torch.testing.assert_close(applied, expected)


def test_action_delay_is_off_in_saved_configs_and_capped_at_one_policy_step():
    assert _delay_task(None)._action_delay_bounds == (0, 0)
    with pytest.raises(ValueError, match="one policy step"):
        _delay_task([0.0, 0.03])


def test_reset_resamples_delay_within_bounds_only_for_resetting_envs():
    task = _delay_task([0.005, 0.015])
    task.action_delay[:] = 7
    mask = torch.tensor([True, False, True])
    # Skip Go2Trot's phase sampling; only the delay matters here.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Go2Payload.__mro__[1], "_reset_system", lambda self, m: None)
        for _ in range(20):
            task._reset_system(mask)
            assert task.action_delay[1] == 7
            assert ((task.action_delay[mask] >= 1) & (task.action_delay[mask] <= 3)).all()


def test_sim2real_randomization_ranges():
    from gym.envs.go2.go2payload_config import Go2PayloadCfg

    dr = Go2PayloadCfg.domain_randomization
    assert dr.startup.contact_friction_range == [0.4, 1.25]
    assert dr.startup.link_mass_scale_range == [0.9, 1.2]
    assert dr.episode.scale_ranges == {"p_gains": [0.8, 1.1], "d_gains": [0.8, 1.2]}


def test_policy_runs_at_50hz_over_200hz_physics():
    from gym.envs.go2.go2payload_config import Go2PayloadCfg, Go2PayloadRunnerCfg
    from gym.utils.task_registry import task_registry

    cfg = Go2PayloadCfg()
    task_registry.convert_frequencies_to_params(cfg, Go2PayloadRunnerCfg())

    assert cfg.control.decimation == 4
    assert cfg.control.ctrl_dt == pytest.approx(0.02)
    assert cfg.sim_dt == pytest.approx(0.005)


def test_every_sensed_actor_observation_is_noisy():
    from gym.envs.go2.go2payload_config import Go2PayloadRunnerCfg

    actor = Go2PayloadRunnerCfg.actor
    # Commands, phase and the previous action are exact on hardware too.
    sensed = set(actor.obs) - {
        "commands",
        "dof_pos_target",
        "phase_obs",
        "phase_frequency",
    }
    for name in sensed:
        assert getattr(actor.noise, name, 0.0) > 0.0, name


def test_gyro_and_joint_velocity_noise_cover_hardware():
    from gym.envs.go2.go2payload_config import Go2PayloadRunnerCfg

    noise = Go2PayloadRunnerCfg.actor.noise
    # White noise puts sqrt(0.6) of its std above 10 Hz at 50 Hz sampling;
    # the 11/30 hardware log had ~0.2 rad/s gyro and ~1.1 rad/s joint
    # velocity there beyond what the robot's motion explains.
    assert noise.base_ang_vel * 0.6**0.5 >= 0.2
    assert noise.dof_vel * 0.6**0.5 >= 1.1
