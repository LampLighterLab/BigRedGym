"""Real Warp task wiring; this does not measure learned jump quality."""

import pytest
import torch

from gym.envs.base.domain_randomization import apply_domain_randomization_override
from gym.envs.go2.go2jump_config import Go2JumpCfg, Go2JumpRunnerCfg
from gym.utils.task_registry import task_registry


@pytest.mark.warp
def test_jump_warp_nominal_support_trigger_and_deadline():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    pytest.importorskip("mujoco_warp")
    cfg, runner_cfg = Go2JumpCfg(), Go2JumpRunnerCfg()
    cfg.env.num_envs = 4
    cfg.seed = 17
    apply_domain_randomization_override(cfg, "off")
    task_registry.convert_frequencies_to_params(cfg, runner_cfg)
    env = task_registry.make_env("go2jump", cfg, device="cuda:0", headless=True)
    try:
        env.set_interactive_mode(True)
        for _ in range(100):
            env.dof_pos_target.zero_()
            env.step()
            assert torch.isfinite(env.root_states).all()
            assert not env.terminated.any()
            if env.ready.all():
                break
        assert env.ready.all()
        assert not env._reward_jump_launch_velocity().any()
        assert not env._reward_jump_launch_delay().any()
        mask = torch.ones(4, dtype=torch.bool, device=env.device)
        goals = torch.full((4, 1), 0.55, device=env.device)
        assert env.trigger(mask, goals).all()
        for _ in range(160):
            env.dof_pos_target.zero_()
            env.step()
            assert torch.isfinite(env.get_states(runner_cfg.actor.obs)).all()
            assert torch.isfinite(env.torques).all()
            velocity = env._reward_jump_launch_velocity()
            delay = env._reward_jump_launch_delay()
            assert torch.isfinite(velocity).all() and torch.isfinite(delay).all()
            assert (velocity >= 0).all() and (delay <= 0).all()
            assert (velocity + 1.1 * delay <= 1e-6).all()
            if (env.outcome != 0).all():
                break
        assert (env.outcome == 3).all(), "standing still must hit event deadline"
        assert not env.active.any()
        assert not env.terminated.any()
        assert env.timed_out.all()
    finally:
        env._backend.close()
