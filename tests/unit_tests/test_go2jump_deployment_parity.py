"""Real CPU task against the unchanged deployment observation/EMA boundary.

No SDK or MainController is constructed. This is numerical interface parity,
not motor safety or evidence of a learned jump.
"""

import math
from copy import deepcopy
from types import SimpleNamespace

import torch

from go2_deploy.utility.deploy_utility import lowstate_to_obs
from gym.envs.base.domain_randomization import apply_domain_randomization_override
from gym.envs.go2.go2jump_config import Go2JumpAlignedCfg, Go2JumpAlignedRunnerCfg
from gym.utils.task_registry import task_registry
from tests.unit_tests.test_go2jump_deployment import controller, tick


def _lowstate_from_task(env):
    # The permutation is self-inverse: construct SDK order from canonical state.
    order = torch.tensor([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])
    position = env.dof_pos[0, order].tolist()
    velocity = env.dof_vel[0, order].tolist()
    return SimpleNamespace(
        imu_state=SimpleNamespace(
            gyroscope=env.base_ang_vel[0].tolist(),
            quaternion=env.root_states[0, [6, 3, 4, 5]].tolist(),
        ),
        motor_state=[
            SimpleNamespace(q=q, dq=dq)
            for q, dq in zip(position, velocity, strict=True)
        ],
    )


def test_two_operator_cycles_match_deployment_observations_and_applied_actions():
    cfg, runner_cfg = deepcopy((Go2JumpAlignedCfg(), Go2JumpAlignedRunnerCfg()))
    cfg.env.num_envs = 1
    cfg.seed = 17
    cfg.push_robots.toggle = False
    apply_domain_randomization_override(cfg, "off")
    task_registry.convert_frequencies_to_params(cfg, runner_cfg)
    env = task_registry.make_env(
        "go2jump", cfg, device="cpu", headless=True, backend="mujoco"
    )
    custom = controller()
    mask = torch.ones(1, dtype=torch.bool)
    alpha = -math.expm1(-env.dt / 0.095)
    try:
        env.set_interactive_mode(True)
        torch.testing.assert_close(env.phase, torch.zeros_like(env.phase))
        accepted_count = 0
        for index in range(23):
            actions = ()
            if index in (1, 10, 11):
                actions = ("reset",)
            elif index in (4, 13, 14):
                actions = ("trigger",)
            if index == 6:
                custom.cfg.custom_impl.set_pending_goal(custom, 0.65)
                env.set_pending_goal(mask, torch.full((1, 1), 0.65))
            tick(custom, 10.0 + index * env.dt, *actions)
            if index in (1, 10):
                old_action, old_phase = env.dof_pos_target.clone(), env.phase.clone()
                env.rearm(mask)
                torch.testing.assert_close(env.dof_pos_target, old_action)
                torch.testing.assert_close(env.phase, old_phase)
            if index in (4, 13, 14):
                accepted = env.trigger(mask, env.pending_goal_height.clone())
                assert bool(accepted[0]) == (index != 14)
                accepted_count += int(accepted.sum())

            actual = env.get_states(runner_cfg.actor.obs)[0]
            expected = lowstate_to_obs(custom, _lowstate_from_task(env))
            torch.testing.assert_close(actual, expected, rtol=3e-6, atol=3e-6)

            raw = torch.sin(torch.arange(12) * 0.37 + index * 0.19)[None] * 0.1
            old_applied = env.dof_pos_target.clone()
            env.set_states(runner_cfg.actor.actions, raw)
            # Input assignment must not expose the new raw command as history.
            torch.testing.assert_close(env.dof_pos_target, old_applied)
            scale = torch.tensor(custom.cfg.DeployScaling.dof_pos_target)
            custom.last_action[1] = custom.last_action[0].clone()
            custom.last_action[0] = (
                alpha * raw[0] * scale + (1 - alpha) * custom.last_action[1]
            )
            env.step()
            torch.testing.assert_close(
                env.dof_pos_target[0], custom.last_action[0], rtol=2e-6, atol=2e-7
            )
            assert torch.isfinite(env.root_states).all()
            assert not env.terminated.any(), "parity trajectory physically failed"
        assert accepted_count == 2
    finally:
        env._backend.close()
