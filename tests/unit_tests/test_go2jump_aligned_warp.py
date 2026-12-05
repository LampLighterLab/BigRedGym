"""Short native-Warp controller/reset oracle, not a learned-jump test."""

import math
from copy import deepcopy

import pytest
import torch

from gym.envs.base.domain_randomization import apply_domain_randomization_override
from gym.envs.go2.go2jump_config import Go2JumpAlignedCfg, Go2JumpAlignedRunnerCfg
from gym.utils.task_registry import task_registry


@pytest.mark.warp
def test_native_aligned_ema_clock_and_masked_reset():
    if not torch.cuda.is_available():
        pytest.skip("native Warp verification requires CUDA")
    cfg, runner_cfg = deepcopy((Go2JumpAlignedCfg(), Go2JumpAlignedRunnerCfg()))
    cfg.env.num_envs = 2
    cfg.seed = 17
    cfg.push_robots.toggle = False
    apply_domain_randomization_override(cfg, "off")
    task_registry.convert_frequencies_to_params(cfg, runner_cfg)
    env = task_registry.make_env(
        "go2jump", cfg, device="cuda:0", headless=True, backend="mujoco"
    )
    try:
        env.set_interactive_mode(True)
        both = torch.ones(2, device=env.device, dtype=torch.bool)
        env.rearm(both)
        assert env.trigger(both, torch.full((2, 1), 0.55, device=env.device)).all()
        alpha = -math.expm1(-0.01 / 0.095)
        raw = torch.tensor([[0.1] * 12, [-0.1] * 12], device=env.device)
        expected = torch.zeros_like(raw)
        for index in range(3):
            env.set_states(runner_cfg.actor.actions, raw)
            expected.lerp_(raw * env.scales["dof_pos_target"], alpha)
            env.step()
            torch.testing.assert_close(env.dof_pos_target, expected)
            torch.testing.assert_close(
                env.time_since_trigger,
                torch.full((2, 1), (index + 1) * 0.01, device=env.device),
            )
            assert torch.isfinite(env.root_states).all()
            assert not env.terminated.any()
            settling = env._reward_jump_touchdown_stability()
            assert settling.device == env.root_states.device
            assert settling.shape == (2,)
            assert torch.isfinite(settling).all()
            assert not settling.any()  # No flight/touchdown in these stance steps.
        untouched_action = env.dof_pos_target[1].clone()
        untouched_phase = env.phase[1].clone()
        first = torch.tensor([True, False], device=env.device)
        env._reset_idx(first)
        assert not env.dof_pos_target[0].any()
        assert not env.raw_dof_pos_target[0].any()
        assert not env.phase[0].any()
        assert env.time_since_trigger[0, 0] == -1
        torch.testing.assert_close(env.dof_pos_target[1], untouched_action)
        torch.testing.assert_close(env.phase[1], untouched_phase)
        env.rearm(~first)
        torch.testing.assert_close(env.dof_pos_target[1], untouched_action)
        torch.testing.assert_close(env.phase[1], untouched_phase)
        assert env.time_since_trigger[1, 0] == -1
        # Synthetic live sensor tensors isolate the height gate on CUDA; this
        # is not a claim that a physically lowered robot can stay supported.
        env.contact_forces.zero_()
        env.contact_forces[:, env.feet_indices, 2] = 10.0
        env.root_states[:, 3:13] = 0.0
        env.root_states[:, 6] = 1.0
        env.root_states[:, 2] = torch.tensor([0.319, 0.24], device=env.device)
        torch.testing.assert_close(
            env._jump_measurements()[-1],
            torch.tensor([True, False], device=env.device),
        )
        env.root_states[0, 2] = 0.38
        assert not env._jump_measurements()[-1].any()
    finally:
        env._backend.close()
