import torch

from learning.modules.utils.normalize import RunningMeanStd


def test_update_moments():
    rms = RunningMeanStd(num_items=3)
    running_mean = 0.95 * torch.ones(3)
    running_var = 0.2 * torch.ones(3)
    batch_mean = 0.35 * torch.ones(3)
    batch_var = 0.1 * torch.ones(3)

    new_mean, new_var, total_count = rms._update_mean_var_from_moments(
        running_mean,
        running_var,
        torch.tensor(10.0),
        batch_mean,
        batch_var,
        batch_count=5,
    )

    torch.testing.assert_close(new_mean, 0.75 * torch.ones(3))
    torch.testing.assert_close(new_var, (3.7 / 15.0) * torch.ones(3))
    assert total_count == 15


def test_forward_updates_statistics_and_normalizes_input():
    rms = RunningMeanStd(num_items=2)
    normalized = rms(torch.ones(2, 2))

    expected = (
        (1.0 / 3.0) / torch.sqrt(torch.tensor(5.0 / 9.0 + rms.epsilon))
    ) * torch.ones_like(normalized)
    torch.testing.assert_close(normalized, expected)


def test_running_mean_uses_values_even_when_counts_nearly_match():
    rms = RunningMeanStd(num_items=1)
    mean, _, count = rms._update_mean_var_from_moments(
        torch.tensor([2.0]), torch.tensor([4.0]), torch.tensor(1001.0),
        torch.tensor([6.0]), torch.tensor([9.0]), 1000,
    )
    assert count == 2001
    torch.testing.assert_close(mean, torch.tensor([2.0 + 4000.0 / 2001.0]))


def test_rollout_count_and_large_finite_values():
    rms = RunningMeanStd(num_items=1)
    rollout = torch.zeros(4, 8, 1)
    rollout[0, 0, 0] = 1e30
    normalized = rms(rollout)
    assert rms.count == 33
    assert torch.isfinite(rms.running_var).all()
    assert torch.isfinite(normalized).all()
    assert normalized.abs().max() <= 10
