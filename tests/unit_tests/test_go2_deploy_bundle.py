"""Policy bundles keep the task-specific configuration and estimator API."""

import pytest
import torch

from go2_deploy.deploy_config import DeployConfig
from go2_deploy.policy_bundle import export_bundle, load_bundle
from go2_deploy.rl_controller import RLController
from go2_deploy.utility.import_custom_impl import load_custom_impl


class Actor(torch.nn.Module):
    num_actions = 12

    def __init__(self, num_obs):
        super().__init__()
        self.num_obs = num_obs

    def forward(self, obs):
        return obs[:self.num_actions]


class EstimatedActor(Actor):
    def estimate(self, obs):
        return obs[:2], obs[2:6]


@pytest.mark.parametrize(
    "task, actor_type, control_rate",
    [
        ("go2trot", Actor, 100),
        ("go2osc", EstimatedActor, 50),
        ("go2osc_impulse", EstimatedActor, 50),
    ],
)
def test_bundle_selects_task_and_preserves_actor_output(tmp_path, task, actor_type, control_rate):
    impl = load_custom_impl(task)
    source_cfg = DeployConfig(impl)
    export_bundle(actor_type(source_cfg.obs_dim()), source_cfg, tmp_path)

    policy, cfg = load_bundle(tmp_path)
    assert cfg.task_name == task
    assert cfg.ctrl_freq == control_rate
    assert cfg.obs_vector == source_cfg.obs_vector

    obs = torch.ones(cfg.obs_dim())
    controller = RLController(cfg, policy)
    action = controller.act(obs)
    assert action.shape == (12,)
    if actor_type is EstimatedActor:
        torch.testing.assert_close(controller.last_velocity, obs[:2])
        torch.testing.assert_close(controller.last_grf, obs[2:6])
    if task == "go2osc":
        assert not cfg.custom_impl.hardware_approved
        with pytest.raises(RuntimeError, match="Hardware configuration not approved"):
            cfg.custom_impl.validate_hardware(cfg)
    elif task == "go2osc_impulse":
        cfg.custom_impl.validate_hardware(cfg)
