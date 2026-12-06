import torch
from tensordict import TensorDict

from gym.envs.go2.go2osc_config import Go2OscRunnerCfg
from learning.algorithms.ppo2 import PPO2
from learning.modules.critic import Critic
from learning.modules.estimated_state_actor import EstimatedStateActor


def test_estimator_receives_no_force_ground_truth_and_learns_both_targets():
    assert "measured_grf" not in Go2OscRunnerCfg.actor.obs
    assert "target_grf" not in Go2OscRunnerCfg.actor.obs
    assert "measured_grf" in Go2OscRunnerCfg.critic.obs

    actor = EstimatedStateActor(391, 12, [32], normalize_obs=False)
    critic = Critic(67, [32], normalize_obs=False)
    algorithm = PPO2(
        actor,
        critic,
        batch_size=2,
        max_gradient_steps=1,
        velocity_loss_coef=1.0,
        grf_loss_coef=4.0,
        schedule="fixed",
    )
    observations = torch.randn(2, 2, 391)
    data = TensorDict(
        {
            "actor_obs": observations,
            "actions": actor.act(observations).detach(),
            "advantages": torch.ones(2, 2),
            "velocity_target": torch.zeros(2, 2, 2),
            "grf_target": torch.zeros(2, 2, 4),
        },
        batch_size=(2, 2),
    )
    before = actor.grf_estimator[0].weight.detach().clone()
    algorithm.update_actor(data)

    assert algorithm.mean_velocity_loss > 0
    assert algorithm.mean_grf_loss > 0
    assert not torch.equal(before, actor.grf_estimator[0].weight)
    assert (actor.estimate(observations)[1] >= 0).all()
