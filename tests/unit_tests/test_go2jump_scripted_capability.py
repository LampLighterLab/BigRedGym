"""Pure math/selection oracles only: never construct or step a simulator."""

import importlib.util
import inspect
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest


PATH = (
    Path(__file__).resolve().parents[2]
    / "docs/plans/supplements/go2jump_deployment_contract/scripted_capability.py"
)
SPEC = importlib.util.spec_from_file_location("scripted_jump_capability", PATH)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)
NAMES = [
    f"{leg}_{joint}_joint"
    for leg in ("FL", "FR", "RL", "RR")
    for joint in ("hip", "thigh", "calf")
]


def results():
    return [
        {
            "profile": profile,
            "replica": replica,
            "max_height_m": 0.3 + index / 100,
            "stop": "first_done_physics",
        }
        for index, profile in enumerate(probe.PROFILES)
        for replica in (0, 1)
    ]


def test_exact_budget_and_frozen_warp_profiles():
    assert len(probe.PROFILES) == 7
    assert {(p["depth"], p["extension_s"]) for p in probe.PROFILES[1:]} == {
        (d, t) for d in (0.90, 1.05, 1.20) for t in (0.08, 0.16)
    }
    selected = probe.select_cpu(results())
    assert selected["profiles"] == probe.PROFILES[-2:][::-1]
    assert len(probe.frozen_profiles(selected)) * 2 == 6
    assert selected["promotion"] is False


def test_selection_retains_failures_and_incomplete_denominators():
    rows = results()
    rows[-1]["max_height_m"] = None
    selected = probe.select_cpu(rows)
    assert selected["profiles"] == [probe.PROFILES[-2], probe.PROFILES[-3]]
    assert all(r["stops"] == ["first_done_physics"] * 2 for r in selected["ranking"])
    with pytest.raises(ValueError):
        probe.select_cpu(rows[:-1])
    rows[-1]["max_height_m"] = float("nan")
    assert probe.select_cpu(rows)["ranking"][-1]["complete_pair"] is False


def test_ties_use_grid_order_and_selection_is_strict():
    rows = results()
    for row in rows:
        row["max_height_m"] = 0.3
    selected = probe.select_cpu(rows)
    assert selected["profiles"] == probe.PROFILES[1:3]
    selected["profiles"] = [probe.PROFILES[1]] * 2
    with pytest.raises(ValueError):
        probe.frozen_profiles(selected)


@pytest.mark.parametrize("profile", probe.PROFILES)
def test_schedule_targets_and_endpoint_timing(profile):
    nominal = probe.posture(NAMES, 0.75)
    np.testing.assert_allclose(probe.schedule(profile, 2.0, NAMES), nominal)
    for tick in range(300):
        target = probe.schedule(profile, tick / 100, NAMES)
        assert np.isfinite(target).all()
        assert np.all(target[::3] == 0)
        np.testing.assert_allclose(target[2::3], -2 * target[1::3])
    if profile == probe.PROFILES[0]:
        np.testing.assert_allclose(probe.schedule(profile, 0.6, NAMES), nominal)
    else:
        np.testing.assert_allclose(
            probe.schedule(profile, 0.39, NAMES), probe.posture(NAMES, profile["depth"])
        )
        np.testing.assert_allclose(
            probe.schedule(profile, 0.60 + profile["extension_s"] - 0.01, NAMES),
            probe.posture(NAMES, 0.50),
        )


def test_inverse_anisotropic_scaling_does_not_clamp_actor_action():
    nominal = probe.posture(NAMES, 0.75)
    scale = np.tile([0.2, 0.3, 0.3], 4)
    absolute = probe.posture(NAMES, 1.20)
    raw = probe.actor_command(absolute, nominal, scale)
    np.testing.assert_allclose(nominal + scale * raw, absolute)
    assert abs(raw).max() == pytest.approx(3)
    for invalid in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            probe.actor_command(absolute, nominal, invalid)


def test_ninety_percent_band_fails_bad_targets_without_clamping():
    lower, upper = probe.safe_band([[-2, 2], [-1, 3]])
    np.testing.assert_allclose(lower, [-1.8, -0.8])
    np.testing.assert_allclose(upper, [1.8, 2.8])
    target = np.array([1.81, 0.0])
    with pytest.raises(ValueError):
        probe.validate_target(target, lower, upper)
    assert target[0] == 1.81
    for invalid in ([[0, 0]], [[1, -1]], [[0, float("inf")]]):
        with pytest.raises(ValueError):
            probe.safe_band(invalid)
    with pytest.raises(ValueError):
        probe.validate_target([float("nan"), 0], lower, upper)


def test_no_trigger_or_nonfinite_trace_cannot_claim_flight():
    assert probe.summarize([], 5, 0.01)["max_height_m"] is None
    result = probe.summarize([{"finite": False, "post_trigger": False}], 5, 0.01)
    assert result["finite_trace"] is False
    assert result["independent_real_flight"] is False


def test_physical_flight_uses_last_support_not_event_flags_or_best_rebound():
    rows = []
    for index, (height, velocity, support) in enumerate(
        [
            (0.33, 1.0, True),
            (0.34, 0.8, False),
            (0.35, -0.1, False),
            (0.34, -0.2, True),
            (0.40, 2.0, False),
            (0.50, 1.0, False),
        ]
    ):
        root = np.zeros(13)
        root[2], root[9] = height, velocity
        row = {
            "root": root,
            "pre_root": root.copy(),
            "pre_foot_normal_N": np.ones(4) * 10,
            "foot_normal_N": np.ones(4) * (10 if support else 0),
            "nonfoot_norm_N": np.zeros(1),
            "tilt_rad": 0.0,
            "actor_action": np.zeros(12),
            "clipped": np.zeros(12, bool),
            "post_trigger": True,
            "finite": True,
            "time_s": (index + 1) * 0.005,
            "outcome": 0,
            "launch_complete": False,
            "apex_recorded": False,
            "touchdown": False,
            "_recovery_complete": False,
        }
        rows.append(row)
    result = probe.summarize(rows, 5, 0.01)
    assert result["independent_real_flight"] is True
    assert result["task_qualifying_launch"] is False
    first = result["first_detachment"]
    assert first["release_height_m"] == 0.33
    assert first["release_vz_m_s"] == 1.0
    assert first["peak_height_m"] == 0.35
    assert first["apex_observed"] is True
    assert first["returned_to_support"] is True
    assert first["vreq_m_s"] == pytest.approx(np.sqrt(2 * 9.81 * 0.22))
    assert result["max_height_m"] == 0.50
    assert result["independent_recovery"] is False


def test_actual_core_config_api_and_urdf_safe_knots_without_simulation():
    from gym import GYM_ROOT_DIR
    from gym.envs.base.domain_randomization import (
        apply_domain_randomization_override,
    )
    from gym.envs.go2.go2jump import Go2Jump
    from gym.envs.go2.go2jump_config import (
        Go2JumpAlignedCfg,
        Go2JumpAlignedRunnerCfg,
    )
    from gym.utils.task_registry import task_registry

    cfg, runner = Go2JumpAlignedCfg(), Go2JumpAlignedRunnerCfg()
    task_registry.convert_frequencies_to_params(cfg, runner)
    assert cfg.control.ctrl_dt == probe.CONTROL_DT
    assert cfg.sim_dt == probe.PHYSICS_DT
    assert cfg.control.decimation == 2
    assert cfg.control.action_ema_tau == 0.095
    assert set(cfg.control.stiffness.values()) == {80.0}
    assert set(cfg.control.damping.values()) == {2.0}
    assert cfg.jump.controller_contract == "deploy_v1"
    assert cfg.jump.auto_trigger_delay == 0.3
    assert list(inspect.signature(Go2Jump.trigger).parameters) == [
        "self",
        "mask",
        "goal_height",
    ]
    assert list(inspect.signature(Go2Jump.rearm).parameters) == ["self", "mask"]
    assert list(inspect.signature(Go2Jump.set_pending_goal).parameters) == [
        "self",
        "mask",
        "heights",
    ]
    cfg.push_robots.toggle = False
    apply_domain_randomization_override(cfg, "off")
    assert cfg.domain_randomization.startup.contact_friction_range is None
    assert cfg.domain_randomization.startup.link_mass_scale_range is None
    assert cfg.domain_randomization.episode.scale_ranges == {}
    urdf = Path(cfg.asset.file.format(GYM_ROOT_DIR=GYM_ROOT_DIR))
    joints = {joint.attrib["name"]: joint for joint in ET.parse(urdf).findall("joint")}
    limits = [
        [float(joints[name].find("limit").attrib[key]) for key in ("lower", "upper")]
        for name in NAMES
    ]
    lower, upper = probe.safe_band(limits)
    for depth in (0.50, 0.75, 0.90, 1.05, 1.20):
        probe.validate_target(probe.posture(NAMES, depth), lower, upper)
