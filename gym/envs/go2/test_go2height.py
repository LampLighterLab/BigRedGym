import math

import pytest
import torch

from gym.envs.go2.go2height import Go2Height
from gym.envs.go2.go2height_config import Go2HeightCfg
from gym.utils.helpers import class_to_dict


def _height_task(base_height, command):
    task = Go2Height.__new__(Go2Height)
    task.cfg = Go2HeightCfg()
    task.base_height = torch.tensor(base_height).unsqueeze(1)
    task.base_height_command = torch.tensor(command).unsqueeze(1)
    return task


def test_height_tracking_peaks_at_zero_error_and_falls_symmetrically():
    scale = Go2HeightCfg.reward_settings.base_height_tracking_scale
    sigma = Go2HeightCfg.reward_settings.tracking_sigma
    errors = [0.0, 0.02, -0.02, scale, -scale, 0.23]
    task = _height_task([0.3 + e for e in errors], [0.3] * len(errors))

    reward = task._reward_tracking_base_height()

    assert reward.shape == (len(errors),)
    assert reward[0].item() == pytest.approx(1.0)
    # Symmetric in the sign of the error.
    assert reward[1].item() == pytest.approx(reward[2].item())
    assert reward[3].item() == pytest.approx(reward[4].item())
    # One tracking scale of error, by hand: exp(-1 / sigma) - 0.2.
    assert reward[3].item() == pytest.approx(math.exp(-1.0 / sigma) - 0.2)
    # A full-range error still has a slope instead of a flat zero reward.
    assert reward[5].item() == pytest.approx(
        math.exp(-((0.23 / scale) ** 2) / sigma) - 0.2 * 0.23 / scale, abs=1e-6
    )
    assert reward[0] > reward[1] > reward[3] > reward[5]


def test_height_tracking_compares_measurement_to_each_environments_command():
    task = _height_task([0.15, 0.38], [0.15, 0.15])
    reward = task._reward_tracking_base_height()
    assert reward[0].item() == pytest.approx(1.0)
    assert reward[1].item() < 0.0


def test_resampling_updates_only_masked_height_commands_within_range():
    torch.manual_seed(0)
    task = Go2Height.__new__(Go2Height)
    task.cfg = Go2HeightCfg()
    task.num_envs = 256
    task.device = "cpu"
    task.command_ranges = class_to_dict(task.cfg.commands.ranges)
    task.commands = torch.zeros(task.num_envs, 3)
    task.base_height_command = torch.full((task.num_envs, 1), -1.0)
    buffer = task.base_height_command
    mask = torch.arange(task.num_envs) % 2 == 0

    task._resample_commands(mask)

    low, high = Go2HeightCfg.commands.ranges.base_height
    assert task.base_height_command is buffer
    assert torch.all(task.base_height_command[~mask] == -1.0)
    assert torch.all(task.commands[~mask] == 0.0)
    sampled = task.base_height_command[mask]
    assert torch.all((sampled >= low) & (sampled <= high))
    # Uniform samples span the range rather than collapsing to one value.
    assert sampled.min() < low + 0.1 * (high - low)
    assert sampled.max() > high - 0.1 * (high - low)
