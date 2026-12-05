"""Real CPU task against the unchanged deployment observation/EMA boundary.

No SDK or MainController is constructed. This is numerical interface parity,
not motor safety or evidence of a learned jump.
"""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from go2_deploy.rl_controller import RLController
from go2_deploy.utility.deploy_utility import action_to_lowcmd, lowstate_to_obs
from gym.envs.base.domain_randomization import apply_domain_randomization_override
from go2_deploy.utility.import_custom_impl import load_custom_impl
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


@pytest.mark.parametrize(
    "task, ema", [("go2jump", False), ("go2jump_standing_reference", True)]
)
def test_two_operator_cycles_match_deployment_observations_and_applied_actions(
    task, ema
):
    cfg, runner_cfg = deepcopy(task_registry.get_cfgs(task))
    cfg.env.num_envs = 1
    cfg.seed = 17
    cfg.push_robots.toggle = False
    apply_domain_randomization_override(cfg, "off")
    task_registry.convert_frequencies_to_params(cfg, runner_cfg)
    env = task_registry.make_env(
        task, cfg, device="cpu", headless=True, backend="mujoco"
    )
    custom = controller(load_custom_impl(task))
    custom.default_lowcmd = SimpleNamespace(
        motor_cmd=[SimpleNamespace() for _ in range(12)]
    )
    policy = RLController(custom.cfg, policy=lambda obs: obs[:12])
    mask = torch.ones(1, dtype=torch.bool)
    assert cfg.control.action_ema_enabled is ema and custom.cfg.exp_moving_avg is ema
    assert (env.p_gains == custom.cfg.kp).all() and (env.d_gains == custom.cfg.kd).all()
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
            scaled = policy.act(raw[0])
            custom.last_action[1] = custom.last_action[0].clone()
            alpha = custom.cfg.ema_smoothing_factor if ema else 1.0
            custom.last_action[0] = alpha * scaled + (1 - alpha) * custom.last_action[1]
            env.step()
            torch.testing.assert_close(
                env.dof_pos_target[0], custom.last_action[0], rtol=2e-6, atol=2e-7
            )
            command = action_to_lowcmd(custom, custom.last_action[0])
            targets = torch.tensor([motor.q for motor in command.motor_cmd])
            canonical = env.default_dof_pos.flatten() + env.dof_pos_target[0]
            torch.testing.assert_close(
                targets, canonical[[3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]]
            )
            assert all(m.kp == 30 and m.kd == 2 for m in command.motor_cmd)
            assert torch.isfinite(env.root_states).all()
            assert not env.terminated.any(), "parity trajectory physically failed"
        assert accepted_count == 2
    finally:
        env._backend.close()


def test_wireless_start_and_jump_using_remote_packets(tmp_path, monkeypatch):
    import sys
    from unittest.mock import Mock, patch

    from go2_deploy import combos, launcher

    c = controller()
    # Substitute DDS import types only. The course parser and handler run normally.
    channel = SimpleNamespace(ChannelSubscriber=object, ChannelFactoryInitialize=object)
    with patch.dict(
        sys.modules,
        {
            "unitree_sdk2py.core": SimpleNamespace(channel=channel),
            "unitree_sdk2py.core.channel": channel,
            "unitree_sdk2py.idl.unitree_go.msg.dds_": SimpleNamespace(LowState_=object),
        },
    ):
        from go2_deploy.unitree_remote_controller import (
            RCHandler,
            UnitreeRemoteController,
        )

    c.remote_controller = UnitreeRemoteController(c.cfg)
    c.request_custom_ctrl = Mock()
    rc = RCHandler(c)
    packet = bytearray(40)
    packet[2] = combos.START
    detector = combos.ComboDetector()
    assert not detector.update(combos.held(packet, combos.START), 0)
    assert detector.update(combos.held(packet, combos.START), 1)
    assert not combos.held(packet, combos.STOP)
    (tmp_path / "deploy_meta.json").touch()
    monkeypatch.setattr(launcher, "deploy_pids", lambda: [])
    monkeypatch.setattr(launcher, "log", lambda msg: None)
    spawn = Mock()
    monkeypatch.setattr(launcher.subprocess, "run", spawn)
    launcher.start("testnic", str(tmp_path))
    assert "-m go2_deploy.deploy testnic --bundle" in spawn.call_args.args[0][-1]

    packet[2], packet[3] = 0, 1  # A requests custom control
    c.remote_controller.parse(packet)
    rc._process_input()
    c.request_custom_ctrl.assert_called_once_with()
    for i, buttons in enumerate([0, 8, 0, 4]):  # neutral, Select, release, Start
        packet[2], packet[3] = buttons, 0
        c.remote_controller.parse(packet)
        c.cfg.custom_impl.update_custom_buffers(c, i * 0.01)
    assert c.time_since_trigger == 0 and c.goal_height == 0.55
