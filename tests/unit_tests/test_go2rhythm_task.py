"""Go2Rhythm: periodic height reference, tempo switches, stance rewards, obs."""

import json
import math
import sys

import pytest
import torch

import gym.envs  # noqa: F401  (registers tasks)
from gym.envs.go2.go2rhythm import GRAVITY, Go2Rhythm
from gym.envs.go2.go2rhythm_config import (
    Go2RhythmCfg,
    Go2RhythmReactiveRunnerCfg,
    Go2RhythmRunnerCfg,
)
from gym.utils.task_registry import select_backend, task_registry
from scripts import evaluate_go2rhythm

NUM_ENVS = 8


def _cfgs():
    cfg = Go2RhythmCfg()
    runner_cfg = Go2RhythmRunnerCfg()
    cfg.seed = 5
    cfg.env.num_envs = NUM_ENVS
    cfg.domain_randomization.startup.contact_friction_range = None
    cfg.domain_randomization.startup.link_mass_scale_range = None
    cfg.domain_randomization.episode.scale_ranges = {}
    return cfg, runner_cfg


@pytest.fixture
def task():
    torch.manual_seed(5)
    cfg, runner_cfg = _cfgs()
    task_registry.convert_frequencies_to_params(cfg, runner_cfg)
    backend = select_backend(cfg, "cpu", "mujoco")
    try:
        env = Go2Rhythm(cfg, "cpu", True, backend)
    except Exception:
        backend.close()
        raise
    try:
        yield env
    finally:
        env._backend.close()


def _reference(task):
    return task.squat_center - task.squat_amp * torch.cos(task.squat_phase)


def test_both_policies_are_registered_with_matching_critics():
    assert {"go2rhythm", "go2rhythm_reactive"} <= set(task_registry.task_classes)
    c_cfg = task_registry.train_cfgs["go2rhythm"]
    b_cfg = task_registry.train_cfgs["go2rhythm_reactive"]
    assert c_cfg.critic.obs == b_cfg.critic.obs
    assert "height_target_offset" in b_cfg.actor.obs
    assert "height_target_offset" not in c_cfg.actor.obs
    assert "squat_phase_obs" not in b_cfg.actor.obs


def test_actor_observation_sizes(task):
    c_obs = task.get_states(Go2RhythmRunnerCfg.actor.obs)
    b_obs = task.get_states(Go2RhythmReactiveRunnerCfg.actor.obs)
    assert c_obs.shape == (NUM_ENVS, 47)
    assert b_obs.shape == (NUM_ENVS, 43)
    assert torch.isfinite(c_obs).all() and torch.isfinite(b_obs).all()


def test_reference_is_a_cosine_inside_the_height_band(task):
    low, high = Go2RhythmCfg.commands.squat_height_band
    nominal = Go2RhythmCfg.commands.squat_nominal_center
    for _ in range(3):
        torch.testing.assert_close(task.base_height_command, _reference(task))
        command = task.base_height_command
        assert torch.all((command >= low - 1e-6) & (command <= high + 1e-6))
        torch.testing.assert_close(task.height_target_offset, command - nominal)
        torch.testing.assert_close(
            task.squat_center_offset, task.squat_center - nominal
        )
        task.step()
    assert torch.all(task.commands == 0.0)


def test_phase_advances_at_the_squat_frequency(task):
    before = task.squat_phase.clone()
    task.step()
    expected = (before + 2 * math.pi * task.squat_freq * task.dt) % (2 * math.pi)
    torch.testing.assert_close(task.squat_phase, expected)


def test_tempo_switch_keeps_the_reference_continuous(task):
    task.cfg.commands.tempo_switch_prob = 1.0
    task.squat_amp[:] = 0.02  # feasible at every training tempo
    task._update_rhythm_reference()
    reference = task.base_height_command.clone()
    phase = task.squat_phase.clone()
    task._resample_commands(torch.ones(NUM_ENVS, dtype=torch.bool))
    task._update_rhythm_reference()
    torch.testing.assert_close(task.squat_phase, phase)
    torch.testing.assert_close(task.base_height_command, reference)


def test_amplitude_respects_the_acceleration_cap(task):
    cap = Go2RhythmCfg.commands.max_norm_accel
    for _ in range(20):
        task._sample_rhythm(torch.ones(NUM_ENVS, dtype=torch.bool))
        norm_accel = task.squat_amp * (2 * math.pi * task.squat_freq) ** 2 / GRAVITY
        assert torch.all(norm_accel <= cap + 1e-5)


def test_stance_rewards_have_expected_shape_and_sign(task):
    task.step()
    contact = task._reward_stance_contact()
    slip = task._reward_foot_slip()
    assert contact.shape == slip.shape == (NUM_ENVS,)
    assert torch.all((contact == 0) | (contact == 1))  # all four feet, or nothing
    assert torch.all(slip <= 0)


def test_foot_placement_is_high_in_the_nominal_posture(task):
    # The reset spawns the nominal posture, whose feet sit at the IK offset.
    placement = task._reward_foot_placement()
    assert placement.shape == (NUM_ENVS,)
    assert torch.all((placement > 0.8) & (placement <= 1.0))


def test_ik_pd_sets_actuated_targets_relative_to_default_pose(task):
    low, high = task.command_ranges["base_height"]
    task.base_height_command[:, 0] = torch.linspace(low - 0.1, high + 0.1, NUM_ENVS)
    task.squat_amp.zero_()
    task.projected_gravity[:, :2] = 0.0
    task.dof_vel_target.fill_(1.0)
    controller = evaluate_go2rhythm.StandingIkPd(task)
    controller.set_targets()

    default = task.default_dof_pos.index_select(1, task.actuated_dof_indices)
    expected = task._leg_posture(task.base_height_command.clamp(low, high))
    torch.testing.assert_close(task.dof_pos_target + default, expected)
    assert torch.count_nonzero(task.dof_vel_target) == 0
    assert torch.all(task.tau_ff[:, task._calf_actuators] > 0.0)

    task.base_height_command[:] = 0.27
    task.projected_gravity[:, 0] = 0.05  # Nose-down tilt requires front extension.
    controller.set_targets()
    calf_angles = task.dof_pos_target + default
    front = [task.actuated_dof_names.index(f"F{side}_calf_joint") for side in "LR"]
    rear = [task.actuated_dof_names.index(f"R{side}_calf_joint") for side in "LR"]
    assert torch.all(calf_angles[:, front] > calf_angles[:, rear])


def test_ik_pd_tracks_ik_velocity_and_modulates_support_load(task):
    task.projected_gravity[:, :2] = 0
    task.base_height_command.fill_(0.27)
    task.squat_amp.zero_()
    controller = evaluate_go2rhythm.StandingIkPd(task)
    controller.set_targets()
    previous = task.dof_pos_target.clone()

    task.base_height_command.fill_(0.272)
    controller.set_targets()
    expected = (task.dof_pos_target - previous) / task.dt
    torch.testing.assert_close(task.dof_vel_target, expected)
    static_torque = task.tau_ff.clone()

    task.squat_amp.fill_(0.04)
    task.squat_freq.fill_(1.5)
    task.squat_phase.zero_()
    controller.set_targets()
    scale = 1 + 0.04 * (math.tau * 1.5) ** 2 / GRAVITY
    torch.testing.assert_close(task.tau_ff, static_torque * scale)
    assert torch.count_nonzero(task.dof_vel_target) == 0


def test_checkpoint_free_evaluation_uses_shared_metrics(monkeypatch, tmp_path):
    output = tmp_path / "ik-pd.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_go2rhythm.py",
            "--controller",
            "ik-pd",
            "--freqs",
            "0.75",
            "--amps",
            "0.02",
            "--seconds",
            "16",
            "--protocol",
            "both",
            "--output",
            str(output),
        ],
    )
    evaluate_go2rhythm.main()

    for version, protocol in (
        ("v1", evaluate_go2rhythm.PROTOCOL),
        ("v2", evaluate_go2rhythm.PROTOCOL_V2),
    ):
        report = json.loads(output.with_suffix(f".{version}.json").read_text())
        assert report["protocol"] == protocol
        assert report["controller"] == "ik-pd"
        assert report["checkpoint"] is None
        assert report["checkpoint_sha256"] is None
        [result] = report["results"]
        assert result["n_beats"] >= 2
        assert result["survived"]
        assert 0.8 <= result["gain"] <= 1.2
        assert result["sync_pass"]
        assert result["safety_pass"]
        assert result["frac_steps_all_feet_down"] > 0.95


def test_foot_placement_keeps_a_slope_far_from_nominal(task):
    # The reset base is level and unrotated, so world x is base x.
    nominal = task._rigid_body_pos.clone()
    values = []
    for shift in (0.2, 0.3, 0.4):
        task._rigid_body_pos[:] = nominal
        task._rigid_body_pos[:, task.feet_indices, 0] += shift
        values.append(task._reward_foot_placement())
    task._rigid_body_pos[:] = nominal
    assert torch.all(values[0] > values[1]) and torch.all(values[1] > values[2])
    assert torch.all(values[2] < 0)


def test_orientation_reward_penalizes_a_few_degrees_of_tilt(task):
    flat = task._reward_orientation()
    torch.testing.assert_close(flat, torch.full_like(flat, 2.0), atol=1e-3, rtol=0)
    level = task.projected_gravity.clone()
    values = []
    for deg in (3.0, 7.0, 15.0):
        rad = math.radians(deg)
        task.projected_gravity[:] = torch.tensor([math.sin(rad), 0.0, -math.cos(rad)])
        values.append(task._reward_orientation())
    task.projected_gravity[:] = level
    assert torch.all(values[0] > 1.7)  # small tilts stay cheap
    assert torch.all(values[1] < 1.2)  # stance_v5's 7 deg pitch costs over 40 %
    assert torch.all(values[2] < values[1])


def test_reset_spawns_with_the_feet_on_the_ground(task):
    foot_z = task._rigid_body_pos[:, task.feet_indices, 2]
    radius = Go2RhythmCfg.reward_settings.foot_radius
    assert torch.all(foot_z < radius + 0.01)
    assert torch.all(foot_z > radius - 0.01)


def test_default_stance_puts_the_feet_under_the_thighs_around_the_com(task):
    feet_x = task._rigid_body_pos[:, task.feet_indices, 0]
    thigh_x = task._rigid_body_pos[:, task._thigh_bodies, 0]
    torch.testing.assert_close(feet_x, thigh_x, atol=0.01, rtol=0.0)
    com_x = float(task._backend._datas[0].subtree_com[1][0])
    support_center = float(feet_x[0].mean())
    assert abs(com_x - support_center) < 0.02
