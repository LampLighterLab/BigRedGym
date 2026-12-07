"""Offline integration/analytic oracles only; never construct MainController."""

import math
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
import torch

from go2_deploy.deploy_config import DeployConfig
from go2_deploy.state import State
from go2_deploy.utility import deploy_utility
from go2_deploy.utility.import_custom_impl import load_custom_impl


def controller(impl=None):
    impl = load_custom_impl("go2jump") if impl is None else impl
    cfg = DeployConfig(impl)
    cfg.exp_moving_avg = impl.EMA_ENABLED
    c = SimpleNamespace(
        cfg=cfg,
        obs_vec_size=47,
        kp_mult=1.0,
        kd_mult=1.0,
        _state=State.CUSTOM_CTRL,
        remote_controller=SimpleNamespace(
            Lx=0.0,
            Ly=0.0,
            Rx=0.0,
            Ry=0.0,
            **{
                name: [0, 1]
                for name in ("L1", "L2", "R1", "R2", "B", "Y", "Select", "Start", "F3")
            },
        ),
        last_lowstate_msg_lock=threading.Lock(),
        last_action=torch.zeros(2, 12),
        last_command=torch.tensor([999.0, 999.0, 999.0]),
        **impl.get_custom_buffers_dict(),
    )
    return c


def tick(c, t, *actions, axis=0.0):
    bindings = c.cfg.custom_impl.BUTTON_BINDINGS
    for action, button in bindings.items():
        # Deliberately bogus packet previous value: only current matters.
        setattr(c.remote_controller, button, [int(action in actions), 1])
    setattr(c.remote_controller, c.cfg.custom_impl.HEIGHT_AXIS, axis)
    c.cfg.custom_impl.update_custom_buffers(c, t)


def enable(c, t=10.0):
    tick(c, t)
    tick(c, t + 0.01, "reset")
    tick(c, t + 0.02)


def message():
    return SimpleNamespace(
        imu_state=SimpleNamespace(
            gyroscope=[0.3, -0.6, 0.9],
            quaternion=[math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0],
        ),
        motor_state=[SimpleNamespace(q=i * 0.1, dq=i * -0.2) for i in range(12)],
        touchdown=True,
        ready=True,
        base_height=999.0,
    )


def test_discovery_defaults_and_exact_47_actor_vector():
    c = controller()
    enable(c)
    tick(c, 10.125, "trigger", axis=1.0)
    tick(c, 10.25)
    c.last_action[0] = torch.arange(12) * 0.03 - 0.1
    c.last_action[1] = -99  # not raw actor output or older history
    ordered = torch.tensor([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])
    expected = torch.cat(
        (
            torch.tensor([1.0, -2.0, 3.0]),
            torch.tensor([0.0, -1.0, 0.0]),
            torch.tensor([0.125, 0.551]),
            (ordered * 0.1 - torch.tensor([0.0, 0.75, -1.5] * 4))
            / torch.tensor([1.0472, 2.53075, 0.94247] * 4),
            ordered * -0.2 / torch.tensor([2.0, 2.0, 4.0] * 4),
            (torch.arange(12) * 0.03 - 0.1) / torch.tensor([0.2, 0.3, 0.3] * 4),
            torch.tensor([0.0, -1.0, 2.0]),
        )
    )
    actual = deploy_utility.lowstate_to_obs(c, message())
    assert c.cfg.obs_dim() == 47 and actual.shape == (47,)
    assert c.cfg.custom_impl.task_name == "go2jump"
    torch.testing.assert_close(actual, expected, atol=3e-7, rtol=1e-6)
    c.cfg.custom_impl.validate_runtime(c)


def test_sdk_free_discovery_in_fresh_process():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from go2_deploy.deploy_config import DeployConfig
from go2_deploy.utility import deploy_utility
from go2_deploy.utility.import_custom_impl import load_custom_impl
assert DeployConfig(load_custom_impl('go2jump')).obs_dim() == 47
assert not any(n.startswith('unitree_sdk') for n in sys.modules)
assert 'go2_deploy.main_controller' not in sys.modules
""",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_proprioception_command_layout_and_scaling_match_current_training():
    from gym.envs.go2.go2jump_config import Go2JumpCfg, Go2JumpRunnerCfg

    c = controller()
    assert c.cfg.obs_vector == Go2JumpRunnerCfg.actor.obs
    for name in (
        "base_ang_vel",
        "time_since_trigger",
        "goal_height",
        "dof_pos_obs",
        "dof_vel",
        "dof_pos_target",
    ):
        torch.testing.assert_close(
            torch.as_tensor(getattr(c.cfg.DeployScaling, name)),
            torch.as_tensor(getattr(Go2JumpCfg.scaling, name)),
            rtol=0,
            atol=0,
        )
    nominal = Go2JumpCfg.init_state.default_joint_angles
    torch.testing.assert_close(
        c.cfg.default_dof_pos,
        torch.tensor(
            [nominal["hip_joint"], nominal["thigh_joint"], nominal["calf_joint"]] * 4
        ),
    )


def test_action_residual_scaling_nominal_and_canonical_mapping_without_sdk():
    c = controller()
    raw = torch.arange(12, dtype=torch.float) / 10
    residual = raw * torch.tensor([0.2, 0.3, 0.3] * 4)
    target = deploy_utility.action_to_target_pos(c, residual)
    torch.testing.assert_close(target, residual + torch.tensor([0.0, 0.75, -1.5] * 4))
    torch.testing.assert_close(deploy_utility.target_pos_to_action(c, target), residual)
    sdk = target[deploy_utility.QGYM_TO_UNITREE_JOINT_IDX]
    torch.testing.assert_close(sdk, target[[3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]])
    torch.testing.assert_close(sdk[deploy_utility.UNITREE_TO_QGYM_JOINT_IDX], target)


@pytest.mark.parametrize(
    "name,value",
    [
        ("ctrl_freq", 50),
        ("kp", 80),
        ("kd", 3),
        ("exp_moving_avg", True),
        ("kp", float("nan")),
    ],
)
def test_runtime_settings_warn_without_blocking(name, value, capsys):
    c = controller()
    setattr(c.cfg, name, value)
    tick(c, 0)
    deploy_utility.lowstate_to_obs(c, message())
    assert "WARNING:" in capsys.readouterr().out
    tick(c, 0.01)
    deploy_utility.lowstate_to_obs(c, message())
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "mutation",
    [
        lambda c: setattr(c, "kp_mult", 1.1),
        lambda c: setattr(c, "kd_mult", 0.9),
        lambda c: setattr(c, "obs_vec_size", 48),
        lambda c: c.cfg.obs_vector.reverse(),
        lambda c: setattr(c.cfg, "obs_vector", ["base_ang_vel"]),
        lambda c: c.cfg.obs_sizes.update(goal_height=2),
        lambda c: setattr(c.cfg, "default_dof_pos", torch.zeros(12)),
        lambda c: setattr(c.cfg.DeployScaling, "phase_obs", 2),
        lambda c: setattr(c.cfg.DeployScaling, "dof_pos_target", [0.3] * 12),
        lambda c: setattr(c.cfg.custom_impl, "custom_obs_sizes", {"phase_obs": 2}),
        lambda c: setattr(c, "phase_frequency", 3),
    ],
)
def test_runtime_structure_mismatches_warn(mutation, capsys):
    c = controller()
    mutation(c)
    c.cfg.custom_impl.validate_runtime(c)
    deploy_utility.lowstate_to_obs(c, message())
    assert "WARNING:" in capsys.readouterr().out


@pytest.mark.parametrize(
    "piece",
    [
        "base_ang_vel",
        "projected_gravity",
        "time_since_trigger",
        "goal_height",
        "dof_pos_obs",
        "dof_vel",
        "dof_pos_target",
        "phase_obs",
        "phase_frequency",
    ],
)
def test_every_scale_mismatch_warns(piece, capsys):
    c = controller()
    setattr(c.cfg.DeployScaling, piece, 99.0)
    deploy_utility.lowstate_to_obs(c, message())
    assert f"scaling mismatch: {piece}" in capsys.readouterr().out


def test_timer_latching_no_touchdown_or_readiness_dependency_and_no_queue():
    c = controller()
    enable(c)
    tick(c, 10.1, "trigger", axis=1)
    assert c.time_since_trigger == 0 and c.goal_height == pytest.approx(0.551)
    tick(c, 11, "trigger", axis=1)  # held trigger; axis remains rate-controlled
    assert c.jump_pending_goal_height == pytest.approx(0.552)
    assert c.goal_height == pytest.approx(0.551) and c.jump_trigger_time == 10.1
    tick(c, 12)
    tick(c, 13, "trigger", axis=-1)  # active rejects, pending changes
    assert c.jump_pending_goal_height == pytest.approx(0.551)
    assert c.goal_height == pytest.approx(0.551)
    c.touchdown = c.ready = True  # intentionally ignored synthetic sensor claims
    tick(c, 100)
    assert c.time_since_trigger == pytest.approx(89.9)
    tick(c, 101, "reset")
    assert c.time_since_trigger == -1 and c.goal_height == pytest.approx(0.551)
    tick(c, 102)
    assert c.time_since_trigger == -1  # rejected trigger was never queued
    tick(c, 103, "trigger")
    assert c.time_since_trigger == 0 and c.goal_height == pytest.approx(0.551)


def test_phase_initializes_at_zero_and_never_resets_on_trigger_or_rearm():
    c = controller()
    tick(c, 123)
    assert c.phase == 0
    tick(c, 123.125, "reset")
    assert c.phase == pytest.approx(math.pi / 2)
    tick(c, 123.25)
    tick(c, 123.375, "trigger")
    assert c.phase == pytest.approx(3 * math.pi / 2)
    tick(c, 123.625, "reset")
    assert c.phase == pytest.approx(math.pi / 2)


def test_entry_requires_all_released_then_explicit_reset_and_fresh_trigger():
    c = controller()
    tick(c, 0, "reset", "trigger")
    tick(c, 1, "trigger")  # one released is insufficient
    assert not c.jump_inputs_enabled
    tick(c, 2)
    tick(c, 3, "trigger")  # first entry not automatically armed
    assert c.time_since_trigger == -1
    tick(c, 4)
    tick(c, 5, "reset")
    tick(c, 6)
    tick(c, 7, "trigger")
    assert c.time_since_trigger == 0


def test_observed_mode_exit_disarms_without_resetting_timer_or_faking_readiness():
    c = controller()
    enable(c)
    tick(c, 11, "trigger")
    c._state = State.INTERMEDIATE
    tick(c, 12, "reset", axis=1)
    assert not c.jump_armed and c.time_since_trigger == 1
    assert c.jump_pending_goal_height == 0.55
    c._state = State.CUSTOM_CTRL
    tick(c, 13, "reset", "trigger")
    tick(c, 14)
    tick(c, 15, "trigger")
    assert c.time_since_trigger == 4  # still previous event, not rearmed
    tick(c, 16)
    tick(c, 17, "reset")
    tick(c, 18)
    tick(c, 19, "trigger")
    assert c.time_since_trigger == 0


def test_reset_priority_suppresses_height_and_height_edit_precedes_latch():
    c = controller()
    enable(c)
    tick(c, 11, "reset", "trigger", axis=1)
    assert c.time_since_trigger == -1 and c.jump_pending_goal_height == 0.55
    tick(c, 12)
    tick(c, 13, "trigger", axis=1)
    assert c.goal_height == pytest.approx(0.551)


def test_observed_edges_ignore_packet_previous_and_consume_hold_once():
    c = controller()
    enable(c)
    tick(c, 11, "trigger")
    tick(c, 12, "trigger")
    assert c.jump_trigger_time == 11
    tick(c, 13)
    tick(c, 14, "trigger")
    assert c.jump_trigger_time == 11
    # An unsampled pulse has no effect and is not replayed via packet history.
    c.remote_controller.Start = [0, 1]
    c.cfg.custom_impl.update_custom_buffers(c, 15)
    assert c.jump_trigger_time == 11


def test_reset_hold_suppresses_later_trigger_edge_without_queueing():
    c = controller()
    enable(c)
    tick(c, 11, "reset", axis=1)
    tick(c, 12, "reset", "trigger", axis=-1)
    assert c.time_since_trigger == -1 and c.jump_trigger_time is None
    assert c.jump_pending_goal_height == 0.55
    tick(c, 13, "trigger")  # releasing reset must not replay held trigger
    assert c.time_since_trigger == -1
    tick(c, 14)
    tick(c, 15, "trigger")
    assert c.time_since_trigger == 0


def test_pending_goal_bounds_and_independent_per_controller_state():
    first = controller()
    second = controller(first.cfg.custom_impl)
    enable(first)
    for i in range(200):
        tick(first, 11 + i * 0.01, axis=1)
    assert first.jump_pending_goal_height == 0.65
    for i in range(300):
        tick(first, 21 + i * 0.01, axis=-1)
    assert first.jump_pending_goal_height == 0.45
    assert second.jump_pending_goal_height == 0.55
    assert second.jump_last_time is None and second.jump_previous_levels == {}


@pytest.mark.parametrize("height", [0.44, 0.66, float("nan"), float("inf")])
def test_external_goal_validation(height):
    c = controller()
    with pytest.raises(ValueError):
        c.cfg.custom_impl.set_pending_goal(c, height)
    c.goal_height = height
    with pytest.raises(ValueError):
        deploy_utility.lowstate_to_obs(c, message())


@pytest.mark.parametrize("t", [9, float("nan"), float("inf")])
def test_time_validation_does_not_advance_state(t):
    c = controller()
    tick(c, 10)
    with pytest.raises(ValueError):
        tick(c, t)
    assert c.jump_last_time == 10 and c.phase == 0


@pytest.mark.parametrize(
    "bindings",
    [
        {"trigger": "R2"},
        {"trigger": "R2", "reset": "R2"},
        {"trigger": "bogus", "reset": "L2"},
        {"trigger": "Start", "reset": "Select", "height_plus": "R1"},
        *[
            {"trigger": name, "reset": "L2"}
            for name in ("A", "X", "F1", "Up", "Down", "Left", "Right")
        ],
    ],
)
def test_invalid_bindings_fail_explicitly(bindings):
    c = controller()
    c.cfg.custom_impl.BUTTON_BINDINGS = bindings
    with pytest.raises(ValueError):
        tick(c, 0)


def test_remapping_only_table_changes_behavior_and_live_changes_inhibit():
    c = controller()
    impl = c.cfg.custom_impl
    impl.BUTTON_BINDINGS = dict(impl.BUTTON_BINDINGS, trigger="B")
    enable(c)
    c.remote_controller.Start = [1, 0]  # old default is irrelevant
    tick(c, 11)
    assert c.time_since_trigger == -1
    tick(c, 12, "trigger")
    assert c.time_since_trigger == 0
    impl.BUTTON_BINDINGS = dict(impl.BUTTON_BINDINGS, reset="Y")
    tick(c, 13, "reset")  # held at remap cannot rearm
    assert c.time_since_trigger == 1 and not c.jump_armed
    tick(c, 14)
    tick(c, 15, "reset")
    assert c.time_since_trigger == -1 and c.jump_armed


def test_reset_preserves_pending_and_last_goal_until_next_accepted_trigger():
    c = controller()
    enable(c)
    tick(c, 11, "trigger")
    tick(c, 12)
    tick(c, 13, axis=1)
    tick(c, 14, "reset")
    assert c.goal_height == 0.55
    assert c.jump_pending_goal_height == pytest.approx(0.551)
    assert c.time_since_trigger == -1
    tick(c, 15)
    tick(c, 16, "trigger")
    assert c.goal_height == pytest.approx(0.551)


def test_unobserved_mode_excursion_cannot_be_detected_by_existing_hooks():
    c = controller()
    enable(c)
    c._state = State.EMERGENCY_STOP
    c._state = State.CUSTOM_CTRL  # no hook ran while outside custom mode
    tick(c, 11, "trigger")
    # Explicit limitation, NOT a reliable mode-transition safety guarantee.
    assert c.time_since_trigger == 0


@pytest.mark.parametrize(
    "name,value",
    [
        ("time_since_trigger", 0.1),
        ("time_since_trigger", float("nan")),
        ("jump_trigger_time", 20.0),
        ("jump_phase_origin", 11.0),
        ("phase", float("inf")),
        ("jump_pending_goal_height", 0.9),
    ],
)
def test_invalid_external_custom_state_fails_direct_observation(name, value):
    c = controller()
    tick(c, 10)
    setattr(c, name, value)
    with pytest.raises(ValueError):
        deploy_utility.lowstate_to_obs(c, message())


def test_default_mapping_is_only_start_select_and_raw_ly():
    impl = controller().cfg.custom_impl
    assert impl.BUTTON_BINDINGS == {"trigger": "Start", "reset": "Select"}
    assert (impl.HEIGHT_AXIS, impl.HEIGHT_DEAD_ZONE, impl.HEIGHT_RATE) == (
        "Ly",
        0.15,
        0.10,
    )


@pytest.mark.parametrize("axis", [0, 0.10, -0.10, 0.15, -0.15])
def test_centered_deadzone_never_edits_height(axis):
    c = controller()
    enable(c)
    tick(c, 11, axis=axis)
    tick(c, 12, axis=axis)
    assert c.jump_pending_goal_height == 0.55


@pytest.mark.parametrize(
    "axis,normalized", [(1, 1), (-1, -1), (0.575, 0.5), (-0.575, -0.5)]
)
def test_proportional_rate_actual_dt_and_gap_cap(axis, normalized):
    c = controller()
    enable(c, t=0)
    tick(c, 0.025, axis=axis)  # actual 5 ms, not the nominal 10 ms
    assert c.jump_pending_goal_height == pytest.approx(0.55 + normalized * 0.1 * 0.005)
    tick(c, 0.035, axis=axis)  # nominal control period
    assert c.jump_pending_goal_height == pytest.approx(0.55 + normalized * 0.1 * 0.015)
    tick(c, 1000, axis=axis)  # no catch-up for an unsampled gap
    assert c.jump_pending_goal_height == pytest.approx(0.55 + normalized * 0.1 * 0.025)
    tick(c, 1000, axis=axis)  # duplicate timestamp contributes zero
    assert c.jump_pending_goal_height == pytest.approx(0.55 + normalized * 0.1 * 0.025)


def test_first_tick_and_entry_require_centered_axis_and_released_buttons():
    c = controller()
    tick(c, 100, axis=1)
    assert c.jump_pending_goal_height == 0.55
    assert not c.jump_inputs_enabled and not c.jump_armed
    tick(c, 101, "reset", axis=0)
    tick(c, 102, axis=0.151)
    assert not c.jump_inputs_enabled
    tick(c, 103, axis=-0.15)
    assert c.jump_inputs_enabled and not c.jump_armed
    tick(c, 104, "trigger")
    assert c.time_since_trigger == -1
    tick(c, 105, "reset")
    tick(c, 106)
    tick(c, 107, "trigger", axis=1)
    assert c.goal_height == pytest.approx(0.551)


@pytest.mark.parametrize(
    "setting,value",
    [("HEIGHT_AXIS", "Rx"), ("HEIGHT_DEAD_ZONE", 0.2), ("HEIGHT_RATE", 0.05)],
)
def test_live_axis_settings_changes_disarm_require_neutral_reset_and_fresh_trigger(
    setting, value
):
    c = controller()
    enable(c)
    tick(c, 11, "trigger")
    impl = c.cfg.custom_impl
    setattr(impl, setting, value)
    tick(c, 12, "reset", "trigger", axis=1)
    assert not c.jump_inputs_enabled and not c.jump_armed
    assert c.time_since_trigger == 1 and c.goal_height == 0.55
    assert c.jump_pending_goal_height == 0.55
    tick(c, 13, axis=1)
    assert not c.jump_inputs_enabled
    tick(c, 14)
    tick(c, 15, "trigger")
    assert c.time_since_trigger == 4
    tick(c, 16, "reset")
    tick(c, 17, "trigger")
    assert c.time_since_trigger == 0 and c.goal_height == 0.55


def test_mode_entry_and_exit_never_integrate_unsampled_height():
    c = controller()
    enable(c)
    tick(c, 11, "trigger")
    c._state = State.INTERMEDIATE
    tick(c, 100, axis=1)
    c._state = State.CUSTOM_CTRL
    tick(c, 200, axis=1)
    assert c.jump_pending_goal_height == 0.55
    assert c.time_since_trigger == 189 and c.goal_height == 0.55
    tick(c, 300)
    tick(c, 400, axis=1)
    assert c.jump_pending_goal_height == pytest.approx(0.551)
    assert c.goal_height == 0.55


def test_raw_axis_not_velocity_fields_command_limits_or_other_axes():
    c = controller()
    enable(c)
    c.cfg.command_limits = {"lin_vel_x": float("nan")}
    c.remote_controller.lin_vel_x = float("inf")
    c.remote_controller.lin_vel_y = -999
    c.remote_controller.yaw_vel = 999
    c.remote_controller.Lx = float("nan")
    c.remote_controller.Rx = float("inf")
    c.remote_controller.Ry = -999
    tick(c, 11)
    assert c.jump_pending_goal_height == 0.55
    tick(c, 12, "trigger", axis=1)
    assert c.goal_height == pytest.approx(0.551)


@pytest.mark.parametrize(
    "axis", [float("nan"), float("inf"), -float("inf"), 1.001, -1.001]
)
@pytest.mark.parametrize("active", [False, True])
def test_invalid_raw_axis_direct_update_advances_no_custom_state(axis, active):
    c = controller()
    enable(c)
    if active:
        tick(c, 11, "trigger")
    before = {
        name: getattr(c, name) for name in c.cfg.custom_impl.get_custom_buffers_dict()
    }
    c.remote_controller.Ly = axis
    c.remote_controller.Select = [1, 0]
    with pytest.raises(ValueError, match="raw axis"):
        c.cfg.custom_impl.update_custom_buffers(c, 12)
    assert {name: getattr(c, name) for name in before} == before


def test_missing_raw_axis_fails_without_fallback_or_state_advance():
    c = controller()
    enable(c)
    del c.remote_controller.Ly
    before = {
        name: getattr(c, name) for name in c.cfg.custom_impl.get_custom_buffers_dict()
    }
    with pytest.raises(AttributeError, match="Ly"):
        c.cfg.custom_impl.update_custom_buffers(c, 100)
    assert {name: getattr(c, name) for name in before} == before


@pytest.mark.parametrize(
    "name,value",
    [
        ("HEIGHT_AXIS", "lin_vel_x"),
        ("HEIGHT_AXIS", "bogus"),
        ("HEIGHT_DEAD_ZONE", -0.01),
        ("HEIGHT_DEAD_ZONE", 1),
        ("HEIGHT_DEAD_ZONE", float("nan")),
        ("HEIGHT_DEAD_ZONE", float("inf")),
        ("HEIGHT_RATE", 0),
        ("HEIGHT_RATE", -0.1),
        ("HEIGHT_RATE", 0.101),
        ("HEIGHT_RATE", float("nan")),
        ("HEIGHT_RATE", float("inf")),
    ],
)
def test_invalid_axis_settings_fail_update_and_direct_observation(name, value):
    c = controller()
    setattr(c.cfg.custom_impl, name, value)
    with pytest.raises(ValueError, match=name):
        tick(c, 0)
    assert c.jump_last_time is None and c.jump_phase_origin is None
    with pytest.raises(ValueError, match=name):
        deploy_utility.lowstate_to_obs(c, message())


def test_disabled_filter_ignores_unused_ema_coefficients():
    c = controller()
    c.cfg.ema_time_const = 0.1
    c.cfg.ema_smoothing_factor = 0.1
    enable(c)
    assert c.jump_armed


@pytest.mark.parametrize(
    "field,value",
    [
        ("exp_moving_avg", False),
        ("ema_time_const", 0.020),
        ("ema_smoothing_factor", 1.0),
    ],
)
def test_standing_reference_warns_on_wrong_onboard_filter(field, value, capsys):
    c = controller(load_custom_impl("go2jump_standing_reference"))
    setattr(c.cfg, field, value)
    tick(c, 0)
    assert "95 ms action EMA" in capsys.readouterr().out
