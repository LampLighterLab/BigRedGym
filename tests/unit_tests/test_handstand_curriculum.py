"""Reset geometry, success-based progression, replay, and checkpoint resume."""

from types import SimpleNamespace

import pytest
import torch

from gym.envs.base.mujoco_cpu_backend import MuJocoCPUBackend
from gym.envs.go2.handstand_curriculum import (
    FOOT_RADIUS,
    GO2_HIP_X,
    GO2_FOOT_Y,
    LEG_LENGTH,
)
from gym.envs.go2.go2handstand import Go2Handstand
from gym.envs.go2.go2handstand_config import Go2HandstandCfg, Go2HandstandRunnerCfg
from gym.utils.task_registry import task_registry
from gym.utils.torch_quat import quat_apply
from tests.unit_tests.test_go2_handstand import task


@pytest.fixture
def env():
    cfg = Go2HandstandCfg()
    cfg.seed = 7
    cfg.env.num_envs = 8
    task_registry.convert_frequencies_to_params(cfg, Go2HandstandRunnerCfg())
    backend = MuJocoCPUBackend()
    try:
        yield Go2Handstand(cfg, "cpu", True, backend)
    finally:
        backend.close()


def test_each_reset_level_has_valid_grounded_geometry_and_matching_pd_targets(env):
    c = env.cfg.handstand_curriculum
    c.replay_fraction = c.standing_fraction = 0
    for level in range(len(c.pitch_degrees)):
        env.curriculum_level = level
        env._reset_idx(torch.ones(8, dtype=torch.bool))
        joints = env.dof_pos.index_select(1, env.actuated_dof_indices).reshape(8, 4, 3)
        assert torch.all(env.dof_pos >= env.dof_pos_limits[:, 0])
        assert torch.all(env.dof_pos <= env.dof_pos_limits[:, 1])
        feet = env._rigid_body_pos[:, env.feet_indices] - env.root_states[:, None, :3]
        thigh, calf = joints[:, :, 1], joints[:, :, 2]
        expected = torch.zeros_like(feet)
        expected[:, :, 0] = torch.tensor(GO2_HIP_X) - LEG_LENGTH * (
            thigh.sin() + (thigh + calf).sin()
        )
        expected[:, :, 1] = torch.tensor(GO2_FOOT_Y)
        expected[:, :, 2] = -LEG_LENGTH * (thigh.cos() + (thigh + calf).cos())
        expected = quat_apply(env.base_quat[:, None].expand(-1, 4, -1), expected)
        torch.testing.assert_close(feet, expected, atol=2e-6, rtol=1e-5)
        heights = (
            env._rigid_body_pos[:, env.feet_indices, 2] - env.env_origins[:, None, 2]
        )
        torch.testing.assert_close(
            heights.amin(dim=1), torch.full((8,), FOOT_RADIUS + c.ground_clearance)
        )
        if level < 5:
            assert torch.all(heights[:, 2:] > FOOT_RADIUS + 0.05)
        else:
            torch.testing.assert_close(
                heights, torch.full_like(heights, FOOT_RADIUS + c.ground_clearance)
            )
        torch.testing.assert_close(
            env.dof_pos_target + env.default_dof_pos, joints.flatten(1)
        )
        expected_stage = 2 if level < 2 else (0 if level == 5 else 1)
        assert torch.all(env.handstand_stage == expected_stage)
        # Inspect actual native collision distances; no geometry starts buried.
        for data in env._backend._datas:
            assert all(contact.dist > -0.003 for contact in data.contact)
    assert env._backend._models[0].opt.gravity[2] == pytest.approx(-9.81)


def test_curriculum_requires_two_successful_batches_and_excludes_replay(env):
    c = env.cfg.handstand_curriculum
    c.min_episodes = 4
    env._episode_active[:] = True
    env._primary_reset[:] = True
    env._reset_level[:] = 0
    env.timed_out[:] = True
    env._best_hold[:] = 0
    env._best_hold[:4] = 2.1
    mask = torch.tensor([True] * 4 + [False] * 4)
    env._record_handstand_episodes(mask)
    assert env.curriculum_level == 0
    env._record_handstand_episodes(mask)
    assert env.curriculum_level == 1
    # Old-level episodes in flight cannot advance the new level.
    env._record_handstand_episodes(mask)
    assert env._curriculum_episodes == 0
    env._reset_level[:] = 1
    env._primary_reset[:] = False
    env._record_handstand_episodes(mask)
    assert env._curriculum_episodes == 0
    # A failing batch resets the consecutive-pass count.
    env._primary_reset[:] = True
    env._best_hold.zero_()
    env._record_handstand_episodes(mask)
    assert env._curriculum_passes == 0
    assert env.curriculum_level == 1


def test_hold_is_continuous_and_rejects_termination():
    env = task()
    env.num_envs = 1
    env.device = "cpu"
    env._init_handstand_curriculum()
    env.handstand_stage[:] = 2
    env.terminated = torch.zeros(1, dtype=torch.bool)
    env.timed_out = torch.zeros_like(env.terminated)
    for _ in range(100):
        env._update_handstand_hold()
    assert env._hold_time.item() == pytest.approx(1.0)
    env.terminated[:] = True
    env._update_handstand_hold()
    assert env._hold_time.item() == 0
    assert env._best_hold.item() == pytest.approx(1.0)
    env.terminated[:] = False
    env._update_handstand_hold()
    assert env._hold_time.item() == pytest.approx(0.01)


def test_mixture_retains_primary_replay_and_standing(env):
    env.curriculum_level = 3
    levels, primary = [], []
    for _ in range(40):
        env._reset_idx(torch.ones(8, dtype=torch.bool))
        levels.extend(env._reset_level.tolist())
        primary.extend(env._primary_reset.tolist())
    assert -1 in levels and 0 in levels and 3 in levels
    assert all((level == 3) == is_primary for level, is_primary in zip(levels, primary))


def test_checkpoint_restores_curriculum_and_handles_old_checkpoints(env, tmp_path):
    from learning.runners.on_policy_runner import OnPolicyRunner

    runner = OnPolicyRunner.__new__(OnPolicyRunner)
    actor, critic = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
    runner.alg = SimpleNamespace(
        actor=actor,
        critic=critic,
        optimizer=torch.optim.Adam(actor.parameters()),
        critic_optimizer=torch.optim.Adam(critic.parameters()),
    )
    # Rollouts can replace derived buffers with inference tensors.
    with torch.inference_mode():
        env.step()
    runner.env, runner.log_dir, runner.it = env, str(tmp_path), 7
    runner.device = "cpu"
    env.curriculum_level = 3
    env._curriculum_episodes = 40
    env._curriculum_successes = 30
    env._curriculum_passes = 1
    runner.save()
    env.curriculum_level = 0
    env._curriculum_episodes = 0
    runner.load(tmp_path / "model_7.pt")
    assert runner.it == 7
    assert env.curriculum_level == 3
    assert env._curriculum_episodes == 40
    assert env._curriculum_successes == 30
    assert env._curriculum_passes == 1
    assert torch.all(env._reset_level[env._primary_reset] == 3)
    saved = torch.load(tmp_path / "model_7.pt", weights_only=True)
    del saved["environment_training_state"]
    torch.save(saved, tmp_path / "old.pt")
    runner.load(tmp_path / "old.pt")
    assert env.curriculum_level == 3

    # Playback must be able to step after reset in load_training_state_dict
    # creates inference tensors. A one-step episode also exercises playback reset.
    from scripts.play import play

    env.max_episode_length = 1
    playback = SimpleNamespace(
        actor_cfg={"actions": ["dof_pos_target"], "disable_actions": False},
        get_inference_actions=lambda: torch.zeros(env.num_envs, 12),
        set_actions=lambda names, actions, disabled: env.set_states(names, actions),
    )
    play(env, playback)
    assert torch.all(env.episode_length_buf == 0)


def test_disabled_curriculum_starts_standing(env):
    env.cfg.handstand_curriculum.enabled = False
    env._reset_idx(torch.ones(8, dtype=torch.bool))
    assert torch.all(env.handstand_stage == 0)
    assert torch.all(env._reset_level == -1)
    assert torch.all(env.projected_gravity[:, 2] < -0.99)


def test_robustness_holds_only_sensors_and_resets_the_packet_cache():
    cfg, train = Go2HandstandCfg(), Go2HandstandRunnerCfg()
    cfg.env.num_envs = 2
    cfg.seed = 7
    cfg.robustness.enabled = True
    cfg.robustness.max_repeat_probability = 1
    cfg.handstand_curriculum.initial_level = 5
    task_registry.convert_frequencies_to_params(cfg, train)
    backend = MuJocoCPUBackend()
    try:
        env = Go2Handstand(cfg, "cpu", True, backend)
        clean = env.get_states(train.actor.obs)
        noisy = env.corrupt_actor_observation(train.actor.obs, clean)
        assert not torch.equal(noisy[:, :30], clean[:, :30])

        changed = clean.clone()
        changed[:, 30:] += 1
        repeated = env.corrupt_actor_observation(train.actor.obs, changed)
        torch.testing.assert_close(repeated[:, :30], noisy[:, :30])
        torch.testing.assert_close(repeated[:, 30:], changed[:, 30:])
        torch.testing.assert_close(
            noisy[:, 3:6].norm(dim=1),
            torch.ones(cfg.env.num_envs),
        )

        mask = torch.ones(cfg.env.num_envs, dtype=torch.bool)
        env.cfg.handstand_curriculum.enabled = False
        env._reset_idx(mask)
        expected = torch.tensor(cfg.robustness.handoff_previous_target)
        torch.testing.assert_close(
            env.dof_pos_target + env.default_dof_pos,
            expected.expand(cfg.env.num_envs, -1),
        )
        assert not env._sensor_previous_valid.any()
        previous = env.dof_pos_target.clone()
        env.dof_pos_target.fill_(1.5)
        env.step()
        assert torch.all(
            (env.dof_pos_target - previous).abs() <= env._target_slew + 1e-6
        )
        assert torch.isfinite(env._reward_handstand_takeoff_progress()).all()
    finally:
        backend.close()


def test_transfer_reset_adds_tilt_and_keeps_feet_coplanar():
    cfg, train = Go2HandstandCfg(), Go2HandstandRunnerCfg()
    cfg.env.num_envs = 16
    cfg.seed = 17
    cfg.robustness.enabled = True
    cfg.robustness.four_foot_only = True
    cfg.robustness.transfer_enabled = True
    cfg.handstand_curriculum.pitch_degrees = [0.0] * 6
    cfg.handstand_curriculum.replay_fraction = 0
    cfg.handstand_curriculum.standing_fraction = 0
    cfg.handstand_curriculum.ground_clearance = -0.0005
    task_registry.convert_frequencies_to_params(cfg, train)
    backend = MuJocoCPUBackend()
    try:
        env = Go2Handstand(cfg, "cpu", True, backend)
        assert env.projected_gravity[:, :2].abs().max() < 0.001
        env.curriculum_level = 5
        env._reset_idx(torch.ones(cfg.env.num_envs, dtype=torch.bool))
        assert env.projected_gravity[:, :2].abs().max() > 0.04
        for data in backend._datas:
            feet = [
                data.body(f"{leg}_foot").xpos[2] for leg in ("FL", "FR", "RL", "RR")
            ]
            assert max(feet) - min(feet) < 0.002
    finally:
        backend.close()


def test_training_caps_policy_requests_and_terminates_an_empty_interval(env):
    nominal = env.default_dof_pos
    env._applied_target.copy_(env.dof_pos - nominal)
    env.dof_vel.zero_()
    previous = env._applied_target.clone()
    env.dof_pos_target.fill_(20.0)
    env._apply_training_target()

    assert not env._infeasible_target.any()
    assert ((env.dof_pos_target - previous).abs() <= env._target_slew + 1e-6).all()
    assert (env._reward_handstand_request_error() < 0).all()

    env._applied_target[0, 0] -= 10.0
    env._apply_training_target()
    env._check_terminations_and_timeouts()
    assert env._infeasible_target[0]
    assert not env._infeasible_target[1:].any()
    assert env.terminated[0]
    assert env._reward_handstand_command_failure()[0] * env.dt == pytest.approx(-1.0)


def test_floor_contact_on_head_is_penalized_without_termination(env):
    # Pitch the robot nose down near the floor so the head cylinder intersects it.
    env.root_states[0, 2] = 0.30
    env.root_states[0, 3:7] = torch.tensor([0.0, 0.7071068, 0.0, 0.7071068])
    env._backend.set_all_root_states()
    env._apply_training_target()
    env._backend.step(torch.zeros_like(env.torques))
    env._post_physics_step()
    assert env._head_contact[0]
    env._check_terminations_and_timeouts()
    assert not env.terminated[0]

    env.contact_forces.zero_()
    env._post_physics_step()
    env._check_terminations_and_timeouts()
    assert not env.terminated[0]
    assert env._reward_handstand_head_contact()[0] == pytest.approx(-1.0)
    assert Go2HandstandRunnerCfg.critic.reward.weights.handstand_head_contact == 8.0

    env._apply_training_target()
    assert env._reward_handstand_head_contact()[0] == 0.0


def test_measured_joint_excursion_terminates_training(env):
    env._apply_training_target()
    env.dof_pos[0, 0] = env.dof_pos_limits[0, 1] + 0.02
    env._post_physics_step()
    env._check_terminations_and_timeouts()
    assert env._joint_limit_violation[0]
    assert env._reward_handstand_joint_margin()[0] < 0
    assert env.terminated[0]


def test_reset_curriculum_starts_fixed_then_varies_friction_and_pose():
    cfg = Go2HandstandCfg()
    cfg.seed = 42
    cfg.env.num_envs = 16
    cfg.robustness.enabled = True
    cfg.robustness.four_foot_only = True
    cfg.robustness.transfer_enabled = True
    cfg.robustness.reset_curriculum = True
    cfg.handstand_curriculum.pitch_degrees = [0.0] * 6
    cfg.domain_randomization.startup.contact_friction_range = [0.75, 0.75]
    cfg.domain_randomization.startup.link_mass_scale_range = None
    cfg.domain_randomization.episode.scale_ranges = {}
    task_registry.convert_frequencies_to_params(cfg, Go2HandstandRunnerCfg())
    backend = MuJocoCPUBackend()
    try:
        env = Go2Handstand(cfg, "cpu", True, backend)
        mask = torch.ones(env.num_envs, dtype=torch.bool)
        env._reset_idx(mask)
        first_pose = env.root_states.clone()
        first_joints = env.dof_pos.clone()
        env._reset_idx(mask)
        torch.testing.assert_close(env.root_states, first_pose)
        torch.testing.assert_close(env.dof_pos, first_joints)
        torch.testing.assert_close(
            backend.contact_friction, torch.full((env.num_envs,), 0.75)
        )
        assert torch.count_nonzero(env.root_states[:, 3:6]) == 0

        env.curriculum_level = 5
        env._reset_idx(mask)
        friction = backend.contact_friction
        assert friction.min() >= 0.25 and friction.max() <= 1.35
        assert friction.max() - friction.min() > 0.5
        assert env.projected_gravity[:, :2].abs().max() > 0.04
        assert env.projected_gravity[:, :2].abs().max() <= 0.106
        assert torch.count_nonzero(env.dof_vel) == 0
    finally:
        backend.close()


def test_pitch_feedback_is_bounded_and_gated_by_support(env):
    env.cfg.robustness.pitch_feedback = True
    env._init_pitch_feedback()
    env._head_contact.zero_()
    env.contact_forces.zero_()
    env.contact_forces[:, env.feet_indices[:2], 2] = 50.0
    original = env.dof_pos_target.clone()

    env.projected_gravity[:] = torch.tensor([0.0, 0.0, -1.0])
    env.base_ang_vel[:, 1] = 2.0
    env._apply_pitch_feedback()
    torch.testing.assert_close(env.dof_pos_target, original)

    env.projected_gravity[:] = torch.tensor([1.0, 0.0, 0.0])
    env._apply_pitch_feedback()
    forward = env.dof_pos_target - original
    assert torch.count_nonzero(forward) > 0
    assert forward.abs().max() <= env.cfg.robustness.pitch_feedback_max_rad + 1e-7
    unused = [i for i in range(12) if i not in env._pitch_actuators]
    assert torch.count_nonzero(forward[:, unused]) == 0
    assert env._pitch_blend.max() <= env.dt / env.cfg.robustness.pitch_feedback_ramp_s

    env.dof_pos_target.copy_(original)
    env._pitch_blend.zero_()
    env.base_ang_vel[:, 1] = -2.0
    env._apply_pitch_feedback()
    torch.testing.assert_close(
        env.dof_pos_target - original, -forward, atol=1e-7, rtol=1e-5
    )

    env.dof_pos_target.copy_(original)
    env.contact_forces[:, env.feet_indices[0], 2] = 0.0
    env._apply_pitch_feedback()
    torch.testing.assert_close(env.dof_pos_target, original)
    assert env._pitch_blend.count_nonzero() == 0
