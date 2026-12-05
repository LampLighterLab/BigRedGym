"""Go2Height: commanded base-height state, observations, rewards, and teleop."""

import pytest
import torch

from gym.envs.go2.go2height import Go2Height
from gym.envs.go2.go2height_config import Go2HeightCfg, Go2HeightRunnerCfg
from gym.envs.go2.go2trot_config import Go2TrotRunnerCfg
from gym.utils.interfaces.teleop_bindings import TeleopCommands
from gym.utils.task_registry import select_backend, task_registry

NUM_ENVS = 4


def _cfgs():
    cfg = Go2HeightCfg()
    runner_cfg = Go2HeightRunnerCfg()
    cfg.seed = 3
    cfg.env.num_envs = NUM_ENVS
    cfg.push_robots.toggle = False
    cfg.domain_randomization.startup.contact_friction_range = None
    cfg.domain_randomization.startup.link_mass_scale_range = None
    cfg.domain_randomization.episode.scale_ranges = {}
    return cfg, runner_cfg


def _make(cfg, runner_cfg):
    task_registry.convert_frequencies_to_params(cfg, runner_cfg)
    backend = select_backend(cfg, "cpu", "mujoco")
    try:
        return Go2Height(cfg, "cpu", True, backend)
    except Exception:
        backend.close()
        raise


@pytest.fixture
def task():
    torch.manual_seed(3)
    env = _make(*_cfgs())
    try:
        yield env
    finally:
        env._backend.close()


def _all():
    return torch.ones(NUM_ENVS, dtype=torch.bool)


def test_height_command_is_a_persistent_per_env_state(task):
    low, high = Go2HeightCfg.commands.ranges.base_height
    command = task.base_height_command

    assert command.shape == (NUM_ENVS, 1)
    assert command.dtype == torch.float
    assert command.device == task.base_height.device
    # The constructor's reset already sampled every environment.
    assert torch.all((command >= low) & (command <= high))

    task.step()
    task._reset_idx(_all())
    assert task.base_height_command is command
    assert task.commands.shape == (NUM_ENVS, 3)


def test_reset_resamples_only_masked_height_commands(task):
    task.base_height_command[:] = -1.0
    velocity = task.commands.clone()
    mask = torch.tensor([True, False, True, False])

    task._reset_idx(mask)

    low, high = Go2HeightCfg.commands.ranges.base_height
    assert torch.all(task.base_height_command[~mask] == -1.0)
    torch.testing.assert_close(task.commands[~mask], velocity[~mask])
    resampled = task.base_height_command[mask]
    assert torch.all((resampled >= low) & (resampled <= high))


def test_periodic_command_resampling_includes_height(task):
    task.base_height_command[:] = -1.0
    steps = int(task.cfg.commands.resampling_time / task.dt)
    task.episode_length_buf[:] = steps - 1
    task.step()
    assert torch.all(task.base_height_command > 0.0)


def _base_height_from_feet(task, posture):
    """Place the robot in the air with ``posture`` and measure base-to-sole."""
    task.dof_pos[:] = posture
    task.dof_vel[:] = 0.0
    task.root_states[:] = 0.0
    task.root_states[:, 2] = 1.0
    task.root_states[:, 6] = 1.0
    task._backend.reset_state(_all())
    feet_z = task._rigid_body_pos[:, task.feet_indices, 2]
    foot_radius = task.cfg.reward_settings.foot_radius
    return task.root_states[:, 2] - feet_z.min(dim=1).values + foot_radius


def test_leg_posture_reaches_commanded_heights_in_the_mujoco_model(task):
    # Full-DOF and actuated orders coincide for Go2.
    assert torch.equal(task.actuated_dof_indices, torch.arange(task.num_dof))
    low, high = Go2HeightCfg.commands.ranges.base_height
    heights = torch.tensor([low, 0.25, high, low]).unsqueeze(1)

    measured = _base_height_from_feet(task, task._leg_posture(heights))

    torch.testing.assert_close(measured, heights.flatten(), atol=1e-4, rtol=0.0)


def test_leg_posture_is_the_default_posture_at_the_nominal_height(task):
    nominal = _base_height_from_feet(task, task.default_dof_pos.expand(NUM_ENVS, -1))
    torch.testing.assert_close(
        task._leg_posture(nominal.unsqueeze(1)),
        task.default_dof_pos.expand(NUM_ENVS, -1),
        atol=1e-5,
        rtol=0.0,
    )


@pytest.mark.parametrize(
    "height_range",
    [
        [0.15, 0.45],  # Beyond the leg's reach.
        [0.15, 0.42],  # Reachable only past the calf extension limit.
        [0.3, 0.2],
        [0.0, 0.38],
    ],
)
def test_unreachable_height_ranges_fail_at_construction(height_range):
    cfg, runner_cfg = _cfgs()
    cfg.commands.ranges.base_height = height_range
    with pytest.raises(ValueError, match="base_height command range"):
        _make(cfg, runner_cfg)


def test_reference_reward_follows_the_commanded_height(task):
    task.base_height_command[:] = torch.tensor([[0.15], [0.2], [0.3], [0.38]])
    posture = task._leg_posture(task.base_height_command) + task.gait_reference
    task.dof_pos[:] = posture
    torch.testing.assert_close(task._reward_reference_traj(), torch.ones(NUM_ENVS))

    # The fixed nominal posture no longer maximizes the crouched reference.
    task.dof_pos[:] = task.default_dof_pos + task.gait_reference
    assert task._reward_reference_traj()[0] < 0.6


def test_observations_include_the_scaled_height_command(task):
    actor_obs = Go2HeightRunnerCfg.actor.obs
    critic_obs = Go2HeightRunnerCfg.critic.obs
    assert actor_obs == Go2TrotRunnerCfg.actor.obs + ["base_height_command"]
    assert critic_obs == Go2TrotRunnerCfg.critic.obs + ["base_height_command"]

    scale = Go2HeightCfg.scaling.base_height_command
    assert scale == Go2HeightCfg.scaling.base_height
    torch.testing.assert_close(
        task.get_state("base_height_command"), task.base_height_command / scale
    )
    widths = {name: task.get_state(name).shape[1] for name in actor_obs}
    assert widths["base_height_command"] == 1
    assert task.get_states(actor_obs).shape == (NUM_ENVS, sum(widths.values()))
    assert torch.isfinite(task.get_states(critic_obs)).all()


def test_height_reward_is_selected_and_conflicting_floor_reward_removed(task):
    weights = Go2HeightRunnerCfg.critic.reward.weights
    assert weights.tracking_base_height > 0.0
    assert weights.min_base_height == 0.0

    task.base_height_command[:] = task.base_height
    torch.testing.assert_close(
        task._reward_tracking_base_height(), torch.ones(NUM_ENVS)
    )


def test_teleop_arrows_walk_the_full_trained_range(task):
    low, high = Go2HeightCfg.commands.ranges.base_height
    teleop = TeleopCommands(task)
    assert torch.all(task.base_height_command == high)
    velocity = task.commands.clone()

    for _ in range(5):
        teleop.apply("down")
    torch.testing.assert_close(
        task.base_height_command, torch.full((NUM_ENVS, 1), low), atol=1e-6, rtol=0
    )
    teleop.apply("down")
    assert torch.all(task.base_height_command == low)

    for _ in range(6):
        teleop.apply("up")
    assert torch.all(task.base_height_command == high)
    torch.testing.assert_close(task.commands, velocity)
