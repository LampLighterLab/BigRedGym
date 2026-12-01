"""Go2 gait-conditioned task: gait timing, contact schedule, rewards, commands."""

import pytest
import torch

from gym.envs.go2.go2gait import GAIT_OFFSETS, Go2Gait, smooth_stance
from gym.envs.go2.go2gait_config import (
    Go2GaitCfg,
    Go2GaitFreeRunnerCfg,
    Go2GaitRunnerCfg,
    Go2GaitTrotCfg,
)
from gym.utils.task_registry import select_backend, task_registry


def _make_task(cfg, num_envs=4):
    cfg.seed = 3
    cfg.env.num_envs = num_envs
    cfg.push_robots.toggle = False
    cfg.domain_randomization.startup.contact_friction_range = None
    cfg.domain_randomization.startup.link_mass_scale_range = None
    cfg.domain_randomization.episode.scale_ranges = {}
    task_registry.convert_frequencies_to_params(cfg, Go2GaitRunnerCfg())
    backend = select_backend(cfg, "cpu", "mujoco")
    return Go2Gait(cfg, "cpu", True, backend), backend


@pytest.fixture
def task():
    env, backend = _make_task(Go2GaitCfg())
    try:
        yield env
    finally:
        backend.close()


def _foot_phases(task, gait, cycle=0.0):
    task.gait_offsets[:] = torch.tensor(GAIT_OFFSETS[gait])
    task.phase[:] = 2 * torch.pi * cycle
    task._update_foot_phases()
    return task.foot_phase[0]


@pytest.mark.parametrize(
    "gait, together",
    [
        ("trot", [(0, 3), (1, 2)]),  # diagonals: FL+RR, FR+RL
        ("pace", [(0, 2), (1, 3)]),  # sides: FL+RL, FR+RR
        ("bound", [(0, 1), (2, 3)]),  # front pair, rear pair
    ],
)
def test_two_beat_gaits_pair_the_right_feet(task, gait, together):
    phase = _foot_phases(task, gait)
    for first, second in together:
        assert phase[first] == pytest.approx(phase[second])
    (a, _), (b, _) = together
    assert abs(phase[a] - phase[b]) == pytest.approx(0.5)


def test_pronk_moves_all_feet_together(task):
    phase = _foot_phases(task, "pronk", cycle=0.3)
    assert torch.allclose(phase, torch.full((4,), 0.3))


def test_stance_is_the_first_half_of_each_cycle():
    phase = torch.tensor([0.25, 0.75, 0.0, 0.5, 0.999])
    stance = smooth_stance(phase, 0.07)
    assert stance[0] == pytest.approx(1.0, abs=1e-3)
    assert stance[1] == pytest.approx(0.0, abs=1e-3)
    # Both stance/swing edges sit at one half, including across the wrap.
    assert stance[2] == pytest.approx(0.5, abs=1e-3)
    assert stance[3] == pytest.approx(0.5, abs=1e-3)
    assert stance[4] == pytest.approx(0.5, abs=0.02)


def test_contact_rewards_only_penalize_the_scheduled_phase(task):
    _foot_phases(task, "pronk", cycle=0.25)  # every foot mid-stance
    assert torch.all(task.desired_contact > 0.99)
    task.contact_forces[:, task.feet_indices, 2] = 100.0
    assert task._reward_swing_force().abs().max() < 0.01
    task._rigid_body_lin_vel[:, task.feet_indices, 0] = 1.0
    assert torch.all(task._reward_stance_slip() < -0.9)

    _foot_phases(task, "pronk", cycle=0.75)  # every foot mid-swing
    assert torch.all(task._reward_swing_force() < -0.99)
    assert task._reward_stance_slip().abs().max() < 0.01


def test_footswing_reward_peaks_at_the_commanded_height(task):
    _foot_phases(task, "pronk", cycle=0.75)  # mid-swing: target is the peak
    radius = task.cfg.reward_settings.foot_radius
    task.footswing_height_command[:] = 0.08
    feet = task._rigid_body_pos[:, task.feet_indices]
    feet[..., 2] = radius + 0.08
    task._rigid_body_pos[:, task.feet_indices] = feet
    at_target = task._reward_footswing_height()
    feet[..., 2] = radius
    task._rigid_body_pos[:, task.feet_indices] = feet
    dragging = task._reward_footswing_height()
    assert torch.all(at_target > -1e-3)
    assert torch.all(dragging < at_target - 1.0)


def _place_feet(task, yaw, footholds):
    """Put the base at (1, 2) with the given yaw and the feet at body-frame xy."""
    task.root_states[:, :2] = torch.tensor([1.0, 2.0])
    task.base_quat[:] = torch.tensor(
        [0.0, 0.0, torch.sin(torch.tensor(yaw / 2)), torch.cos(torch.tensor(yaw / 2))]
    )
    c, s = torch.cos(torch.tensor(yaw)), torch.sin(torch.tensor(yaw))
    xy = torch.tensor(footholds)
    world = torch.stack((c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]), 1)
    feet = task._rigid_body_pos[:, task.feet_indices]
    feet[..., :2] = world + task.root_states[:, None, :2]
    task._rigid_body_pos[:, task.feet_indices] = feet


def test_raibert_reward_is_zero_on_the_nominal_footholds(task):
    nominal = task.cfg.reward_settings.raibert_nominal_footholds
    task.commands[:] = 0.0
    _foot_phases(task, "trot", cycle=0.1)
    _place_feet(task, yaw=0.7, footholds=nominal)
    assert task._reward_raibert_heuristic().abs().max() < 1e-6

    moved = [list(f) for f in nominal]
    moved[2][0] += 0.1  # rear-left foot tucked 10 cm forward
    _place_feet(task, yaw=0.7, footholds=moved)
    assert task._reward_raibert_heuristic() == pytest.approx(
        torch.full((task.num_envs,), -0.01), abs=1e-5
    )


def test_raibert_target_leads_at_touchdown_and_trails_at_liftoff(task):
    nominal = torch.tensor(task.cfg.reward_settings.raibert_nominal_footholds)
    task.commands[:] = torch.tensor([1.0, 0.0, 0.0])
    task.phase_frequency[:] = 2.0  # half period 0.25 s, so a 0.25 m stride
    for cycle, shift in ((0.0, 0.125), (0.5, -0.125)):
        _foot_phases(task, "pronk", cycle=cycle)
        footholds = nominal.clone()
        footholds[:, 0] += shift
        _place_feet(task, yaw=0.0, footholds=footholds.tolist())
        assert task._reward_raibert_heuristic().abs().max() < 1e-6


def test_calf_contacts_are_penalized_in_every_variant():
    assert "calf" in Go2GaitCfg.asset.penalize_contacts_on
    for runner_cfg in (Go2GaitRunnerCfg, Go2GaitFreeRunnerCfg):
        assert runner_cfg.critic.reward.weights.collision > 0


def test_commands_are_resampled_within_their_ranges(task):
    ranges = task.cfg.commands.ranges
    task._resample_commands(torch.ones(task.num_envs, dtype=torch.bool))
    known = torch.tensor(list(GAIT_OFFSETS.values()))
    assert all((known == row).all(dim=1).any() for row in task.gait_offsets)
    for buffer, (low, high) in (
        (task.phase_frequency, ranges.gait_frequency),
        (task.footswing_height_command, ranges.footswing_height),
        (task.base_height_command, ranges.base_height),
    ):
        assert torch.all((buffer >= low) & (buffer <= high))


def test_trot_specialist_only_samples_trot():
    env, backend = _make_task(Go2GaitTrotCfg(), num_envs=16)
    try:
        env._resample_commands(torch.ones(16, dtype=torch.bool))
        assert torch.all(env.gait_offsets == torch.tensor(GAIT_OFFSETS["trot"]))
    finally:
        backend.close()


def test_there_is_no_joint_reference(task):
    for _ in range(3):
        task.step()
    assert torch.all(task.gait_reference == 0.0)


@pytest.mark.parametrize(
    "runner_cfg, actor_size",
    [(Go2GaitRunnerCfg(), 59), (Go2GaitFreeRunnerCfg(), 46)],
)
def test_observation_sizes(task, runner_cfg, actor_size):
    assert task.get_states(runner_cfg.actor.obs).shape == (task.num_envs, actor_size)


def test_gait_free_baseline_drops_only_the_gait_rewards():
    gait = Go2GaitRunnerCfg.critic.reward.weights
    free = Go2GaitFreeRunnerCfg.critic.reward.weights
    for name in ("swing_force", "stance_slip", "footswing_height", "raibert_heuristic"):
        assert getattr(gait, name) > 0 and getattr(free, name) == 0
    for name in ("tracking_lin_vel", "tracking_ang_vel", "tracking_base_height"):
        assert getattr(gait, name) == getattr(free, name) > 0
