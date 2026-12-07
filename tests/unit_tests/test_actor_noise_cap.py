"""Go2StandActor.max_noise_std: a ceiling on the exploration std, off by
default."""

import torch

from gym.envs.go2.go2stand_runner import Go2StandActor


def _actor(**kwargs):
    return Go2StandActor(
        3, 2, 3, hidden_dims=[8], init_noise_std=1.0, normalize_obs=False, **kwargs
    )


def test_no_cap_by_default():
    actor = _actor()
    with torch.no_grad():
        actor.std[:] = torch.tensor([0.2, 6.0])
    actor.update_distribution(torch.zeros(4, 3))
    torch.testing.assert_close(actor.action_std[0], torch.tensor([0.2, 6.0]))


def test_the_cap_limits_only_the_actions_above_it():
    actor = _actor(max_noise_std=1.0)
    with torch.no_grad():
        actor.std[:] = torch.tensor([0.2, 6.0])
    actor.update_distribution(torch.zeros(4, 3))
    torch.testing.assert_close(actor.action_std[0], torch.tensor([0.2, 1.0]))


def test_entropy_cannot_push_a_capped_std_further():
    actor = _actor(max_noise_std=1.0)
    with torch.no_grad():
        actor.std[:] = torch.tensor([0.5, 1.5])
    actor.update_distribution(torch.zeros(4, 3))
    actor.entropy.mean().backward()
    assert actor.std.grad[0] != 0.0  # below the cap: entropy still acts
    assert actor.std.grad[1] == 0.0  # above it: nothing moves it
