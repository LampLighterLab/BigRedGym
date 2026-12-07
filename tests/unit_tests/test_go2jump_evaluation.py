"""Synthetic evaluator diagnostics; no simulator or learned-policy evidence."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from scripts.evaluate_go2jump import (
    FAMILIES,
    LaunchDiagnostics,
    TouchdownDiagnostics,
    evaluate_case,
    restore_launch_runtime,
    reward_families,
    select_landing_qualification,
    select_launch_exit_mode,
    select_launch_score_form,
    select_launch_reward_accounting,
    select_scheduled_training_trigger,
    velocity_sampling_masks,
)


@pytest.mark.parametrize("settling", [False, True])
def test_reward_families_preserve_legacy_and_include_touchdown_stability(settling):
    terms = {term for names in FAMILIES.values() for term in names}
    cfg = {"weights": dict.fromkeys(terms, 1.0), "termination_weight": {}}
    if settling:
        cfg["weights"]["jump_touchdown_stability"] = 5.0
    actual = reward_families(cfg)
    assert ("touchdown_stability" in actual) == settling
    assert {term for names in actual.values() for term in names} == set(cfg["weights"])
    assert all(actual[name] == names for name, names in FAMILIES.items())
    cfg["weights"]["unknown_reward"] = 1.0
    with pytest.raises(ValueError, match="Study reward terms differ"):
        reward_families(cfg)


@pytest.mark.parametrize(
    "missing",
    [
        None,
        "launch_score_form",
        "launch_exit_mode",
        "landing_qualification",
        "launch_reward_accounting",
    ],
)
@pytest.mark.parametrize(
    "study_kind",
    [
        "fresh_touchdown_stability",
        "settling_all_reward_plateau",
        "scheduled_trigger_readiness_fresh",
        "scheduled_trigger_readiness_plateau",
    ],
)
def test_fresh_touchdown_metadata_requires_all_runtime_selectors(
    tmp_path, missing, study_kind
):
    metadata = {
        "study_kind": study_kind,
        "branch": "concave_launch",
        "launch_score_form": "concave",
        "launch_exit_mode": "contact_and_velocity",
        "landing_qualification": "valid_launch",
        "launch_reward_accounting": "best_progress",
    }
    if missing is not None:
        del metadata[missing]
    (tmp_path / "branch_metadata.json").write_text(json.dumps(metadata))
    if missing is None:
        assert (
            select_launch_reward_accounting(tmp_path)["launch_reward_accounting"]
            == "best_progress"
        )
    else:
        with pytest.raises(ValueError, match=missing):
            select_launch_reward_accounting(tmp_path)


@pytest.mark.parametrize(
    "key,value",
    [
        ("branch", "concave_control"),
        ("launch_score_form", "quadratic"),
        ("launch_exit_mode", "contact"),
        ("landing_qualification", "legacy"),
        ("launch_reward_accounting", "integrated"),
    ],
)
def test_settling_plateau_metadata_rejects_selector_disagreement(tmp_path, key, value):
    metadata = {
        "study_kind": "settling_all_reward_plateau",
        "branch": "concave_launch",
        "launch_score_form": "concave",
        "launch_exit_mode": "contact_and_velocity",
        "landing_qualification": "valid_launch",
        "launch_reward_accounting": "best_progress",
    }
    metadata[key] = value
    (tmp_path / "branch_metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        select_launch_reward_accounting(tmp_path)


@pytest.mark.parametrize(
    "metadata,expected",
    [
        (None, "permissive"),
        ({"study_kind": "fresh_touchdown_stability"}, "permissive"),
        (
            {
                "study_kind": "scheduled_trigger_readiness_fresh",
                "scheduled_training_trigger": "ready_or_terminate",
            },
            "ready_or_terminate",
        ),
        (
            {
                "study_kind": "scheduled_trigger_readiness_plateau",
                "scheduled_training_trigger": "ready_or_terminate",
            },
            "ready_or_terminate",
        ),
    ],
)
def test_training_trigger_selector_legacy_and_v36(tmp_path, metadata, expected):
    if metadata is not None:
        (tmp_path / "branch_metadata.json").write_text(json.dumps(metadata))
    assert (
        select_scheduled_training_trigger(tmp_path)["scheduled_training_trigger"]
        == expected
    )


@pytest.mark.parametrize("mode", [None, "permissive", "unknown"])
@pytest.mark.parametrize(
    "kind",
    ["scheduled_trigger_readiness_fresh", "scheduled_trigger_readiness_plateau"],
)
def test_v36_requires_matching_training_trigger_selector(tmp_path, mode, kind):
    metadata = {"study_kind": kind}
    if mode is not None:
        metadata["scheduled_training_trigger"] = mode
    (tmp_path / "branch_metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="scheduled_training_trigger"):
        select_scheduled_training_trigger(tmp_path)


def test_physics_diagnostics_hold_cap_support_loss_and_finished_mask():
    stable = torch.ones(2, dtype=torch.bool)
    env = SimpleNamespace(
        root_states=torch.zeros(2, 13),
        contact_forces=torch.full((2, 4, 3), 6.0),
        feet_indices=torch.arange(4),
        touchdown=torch.ones(2, dtype=torch.bool),
        _touchdown_stability_best=torch.ones(2),
        _touchdown_stability_pulse=torch.zeros(2),
        _jump_measurements=lambda: (None, None, None, None, None, stable),
    )
    diagnostics = TouchdownDiagnostics(torch.zeros(2), 0.005)
    for _ in range(60):
        diagnostics.observe(env)
    first = diagnostics.summary(0)
    assert first["max_stability_hold_s"] == pytest.approx(0.2)
    assert first["max_physical_post_touchdown_stable_hold_s"] == pytest.approx(0.3)
    diagnostics.live[0] = False
    env.root_states[0] = float("nan")
    env.contact_forces[0] = float("nan")
    env._touchdown_stability_best[0] = float("nan")
    stable[1] = False
    env.contact_forces[1, :, 2] = 5.0
    env.root_states[1, 9] = 2.0
    for _ in range(5):
        diagnostics.observe(env)
    assert diagnostics.summary(0) == first
    assert diagnostics.summary(1)["post_touchdown_support_loss_episodes"] == 1
    env.contact_forces[1, 0, 2] = 5.01
    diagnostics.observe(env)
    env.contact_forces[1, 0, 2] = 0.0
    diagnostics.observe(env)
    assert diagnostics.summary(1)["post_touchdown_support_loss_episodes"] == 1
    diagnostics.observe(env)
    row = diagnostics.summary(1)
    assert row["post_touchdown_support_loss_episodes"] == 2
    assert row["max_post_touchdown_upward_world_velocity_m_s"] == 2.0
    assert "NOT proof" in row["support_loss_interpretation"]
    env.root_states[1, 9] = float("nan")
    with pytest.raises(RuntimeError, match="physics root state"):
        diagnostics.observe(env)


@pytest.fixture
def evaluation_env():
    from gym.envs.base.domain_randomization import apply_domain_randomization_override
    from gym.envs.go2.go2jump import Go2Jump
    from gym.envs.go2.go2jump_config import Go2JumpAlignedCfg, Go2JumpAlignedRunnerCfg
    from gym.utils.helpers import class_to_dict
    from gym.utils.task_registry import select_backend, task_registry

    cfg, train = Go2JumpAlignedCfg(), Go2JumpAlignedRunnerCfg()
    cfg.env.num_envs = 2
    cfg.seed = 123
    cfg.jump.settle_time = 10.0  # Deliberately never physically ready at trigger.
    cfg.push_robots.toggle = False
    apply_domain_randomization_override(cfg, "off")
    task_registry.convert_frequencies_to_params(cfg, train)
    env = Go2Jump(cfg, "cpu", True, select_backend(cfg, "cpu"))
    runner = _zero_action_runner(env, class_to_dict(train.critic.reward))
    try:
        yield env, runner
    finally:
        env._backend.close()


def _zero_action_runner(env, reward_cfg):

    def rewards(weights, modifier, mask):
        return {
            name: getattr(env, f"_reward_{name}")() * weight * modifier * mask
            for name, weight in weights.items()
        }

    return SimpleNamespace(
        critic_cfg={"reward": reward_cfg},
        actor_cfg={"actions": ["dof_pos_target"]},
        get_inference_actions=lambda: torch.zeros(env.num_envs, 12),
        set_actions=lambda names, actions: env.set_state(names[0], actions),
        get_rewards=rewards,
    )


def test_legacy_evaluation_keeps_readiness_gate_and_visible_requested_goal(monkeypatch):
    from gym.envs.base.domain_randomization import apply_domain_randomization_override
    from gym.envs.go2.go2jump import Go2Jump
    from gym.envs.go2.go2jump_config import Go2JumpCfg, Go2JumpRunnerCfg
    from gym.utils.helpers import class_to_dict
    from gym.utils.task_registry import select_backend, task_registry

    cfg, train = Go2JumpCfg(), Go2JumpRunnerCfg()
    cfg.env.num_envs = 1
    cfg.seed = 17
    cfg.jump.settle_time = 10.0
    cfg.push_robots.toggle = False
    apply_domain_randomization_override(cfg, "off")
    task_registry.convert_frequencies_to_params(cfg, train)
    env = Go2Jump(cfg, "cpu", True, select_backend(cfg, "cpu"))
    runner = _zero_action_runner(env, class_to_dict(train.critic.reward))
    requests, goals = [], []
    original = env.trigger

    def trigger(mask, heights):
        requests.append(mask.clone())
        goals.append(env.goal_height.clone())
        return original(mask, heights)

    monkeypatch.setattr(env, "trigger", trigger)
    try:
        case = evaluate_case(env, runner, 0.65, 0.6)
        assert not any(mask.any() for mask in requests)
        assert all(float(goal[0, 0]) == pytest.approx(0.65) for goal in goals)
        assert case["counts"]["readiness_failure"] == 1
        assert case["counts"]["trigger_failure"] == 0
        assert case["readiness_failure_denominator"] == 1
        assert case["rates_all_replicas"]["readiness_failure"] == 1.0
        assert case["trigger_protocol"]["selection"] == "immediately_when_ready"
    finally:
        env._backend.close()


def test_aligned_rejected_trigger_is_not_retried(evaluation_env, monkeypatch):
    env, runner = evaluation_env
    requests = []

    def reject(mask, heights):
        if mask.any():
            requests.append(mask.clone())
        return torch.zeros_like(mask)

    monkeypatch.setattr(env, "trigger", reject)
    case = evaluate_case(env, runner, 0.65, 0.6)
    assert len(requests) == 1
    assert requests[0].all()
    assert case["counts"]["trigger_failure"] == 2
    assert case["counts"]["readiness_failure"] == 0


def test_aligned_evaluation_fixed_delay_once_goal_latch_and_warmup_done(
    evaluation_env, monkeypatch
):
    env, runner = evaluation_env
    original_reset, original_rearm, original_trigger = env.reset, env.rearm, env.trigger
    rearms, triggers, goals = [], [], []

    def reset():
        original_reset()
        env.to_be_reset[1] = True
        env.terminated[1] = True
        env.outcome[1] = 2

    def rearm(mask):
        rearms.append(mask.clone())
        original_rearm(mask)

    def trigger(mask, heights):
        if mask.any():
            assert not env.ready.any()
            assert env.goal_height[0, 0] == pytest.approx(0.55)
            assert env.pending_goal_height[0, 0] == pytest.approx(0.65)
            triggers.append(mask.clone())
        return original_trigger(mask, heights)

    def actions():
        goals.append(float(env.goal_height[0, 0]))
        return torch.zeros(2, 12)

    monkeypatch.setattr(env, "reset", reset)
    monkeypatch.setattr(env, "rearm", rearm)
    monkeypatch.setattr(env, "trigger", trigger)
    runner.get_inference_actions = actions
    case = evaluate_case(env, runner, 0.65, 0.6, physics_diagnostics=True)
    assert len(rearms) == len(triggers) == 1
    assert rearms[0].tolist() == triggers[0].tolist() == [True, False]
    assert case["replicas"][0]["trigger_time_s"] == pytest.approx(0.3)
    assert case["replicas"][0]["ready_at_trigger"] is False
    assert case["replicas"][1]["ready_at_trigger"] is None
    assert goals[:30] == pytest.approx([0.55] * 30)
    assert goals[30:] == pytest.approx([0.65] * 30)
    assert case["replicas"][1]["observed_seconds"] == 0.0
    assert case["replicas"][1]["physical_failure"]
    assert (
        case["replicas"][1]["touchdown_diagnostics"]["post_touchdown_physics_samples"]
        == 0
    )
    assert case["counts"]["trigger_failure"] == 1
    assert case["counts"]["readiness_failure"] == 0
    assert case["readiness_failure_denominator"] == 0
    assert case["counts"]["not_ready_at_trigger_failure"] == 0
    assert case["rates_all_replicas"]["readiness_failure"] is None
    assert "_update_jump_state" not in vars(env)


def test_physics_observer_does_not_change_trajectory_rewards_or_rng(evaluation_env):
    env, runner = evaluation_env
    torch.manual_seed(17)
    plain = evaluate_case(env, runner, 0.65, 0.6)
    state = env.root_states.clone()
    rng = torch.random.get_rng_state().clone()
    torch.manual_seed(17)
    observed = evaluate_case(env, runner, 0.65, 0.6, physics_diagnostics=True)
    # A repeated native MuJoCo reset can differ at roundoff in tiny quaternion
    # components; observer reads must not produce physically distinct states.
    torch.testing.assert_close(env.root_states, state, rtol=1e-6, atol=1e-12)
    assert torch.equal(torch.random.get_rng_state(), rng)
    for row in observed["replicas"]:
        del row["touchdown_diagnostics"]
    assert observed == plain
    assert "_update_jump_state" not in vars(env)


def test_physics_observer_restored_on_policy_failure(evaluation_env):
    env, runner = evaluation_env
    original = env._update_jump_state

    def fail():
        raise RuntimeError("synthetic policy failure")

    runner.get_inference_actions = fail
    with pytest.raises(RuntimeError, match="synthetic policy failure"):
        evaluate_case(env, runner, 0.65, 0.6, physics_diagnostics=True)
    assert env._update_jump_state == original
    assert "_update_jump_state" not in vars(env)


@pytest.mark.parametrize(
    "study,mode",
    [
        ("launch_progress_integrated", "integrated"),
        ("launch_progress_best", "best_progress"),
    ],
)
def test_v24_accounting_restored_with_all_selectors_before_reset(tmp_path, study, mode):
    metadata = {
        "study_kind": study,
        "branch": "concave_launch",
        "launch_score_form": "concave",
        "launch_exit_mode": "contact_and_velocity",
        "landing_qualification": "valid_launch",
        "launch_reward_accounting": mode,
    }
    path = tmp_path / "branch_metadata.json"
    path.write_text(json.dumps(metadata))
    calls = []
    env = SimpleNamespace(
        set_launch_score_form=lambda v: calls.append(("score", v)),
        set_launch_exit_mode=lambda v: calls.append(("exit", v)),
        set_landing_qualification=lambda v: calls.append(("landing", v)),
        set_launch_reward_accounting=lambda v: calls.append(("accounting", v)),
        reset=lambda: calls.append(("reset", None)),
    )
    selected = select_launch_reward_accounting(tmp_path)
    assert selected["provenance"]["branch"] == "concave_launch"
    assert (
        selected["provenance"]["sha256"]
        == hashlib.sha256(path.read_bytes()).hexdigest()
    )
    restore_launch_runtime(
        env,
        select_launch_score_form(tmp_path),
        select_launch_exit_mode(tmp_path),
        select_landing_qualification(tmp_path),
        selected,
    )
    env.reset()
    assert calls == [
        ("score", "concave"),
        ("exit", "contact_and_velocity"),
        ("landing", "valid_launch"),
        ("accounting", mode),
        ("reset", None),
    ]


@pytest.mark.parametrize(
    "study", ["launch_progress_integrated", "launch_progress_best"]
)
@pytest.mark.parametrize("value", [None, "wrong", 1, [], "opposite"])
def test_v24_missing_or_invalid_accounting_rejected(tmp_path, study, value):
    metadata = {
        "study_kind": study,
        "branch": "concave_launch",
        "launch_score_form": "concave",
        "launch_exit_mode": "contact_and_velocity",
        "landing_qualification": "valid_launch",
    }
    if value is not None:
        metadata["launch_reward_accounting"] = (
            ("best_progress" if study == "launch_progress_integrated" else "integrated")
            if value == "opposite"
            else value
        )
    (tmp_path / "branch_metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="launch_reward_accounting"):
        select_launch_reward_accounting(tmp_path)


def test_progress_accounting_cannot_hide_under_old_or_wrong_branch(tmp_path):
    metadata = {
        "study_kind": "launch_progress_best",
        "branch": "concave_control",
        "launch_score_form": "quadratic",
        "launch_exit_mode": "contact_and_velocity",
        "landing_qualification": "valid_launch",
        "launch_reward_accounting": "best_progress",
    }
    path = tmp_path / "branch_metadata.json"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="concave_launch"):
        select_launch_reward_accounting(tmp_path)
    metadata["study_kind"] = "old_study"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="disagree"):
        select_launch_reward_accounting(tmp_path)


@pytest.mark.parametrize("branch", [None, "control", "half", "concave_launch"])
def test_accounting_explicit_legacy_integrated_provenance(tmp_path, branch):
    if branch is not None:
        metadata = {"branch": branch}
        if branch == "concave_launch":
            metadata.update(
                launch_score_form="concave",
                launch_exit_mode="contact_and_velocity",
                landing_qualification="valid_launch",
            )
        (tmp_path / "branch_metadata.json").write_text(json.dumps(metadata))
    selected = select_launch_reward_accounting(tmp_path)
    assert selected["launch_reward_accounting"] == "integrated"
    assert "legacy_integrated" in selected["provenance"]["selection"]


def test_progress_diagnostics_preserve_common_physics_integrals():
    diagnostics = LaunchDiagnostics(torch.zeros(1), "best_progress")
    diagnostics.velocity_integral[0] = 0.75
    diagnostics.launch_duration[0] = 0.5
    diagnostics.linear_score_integral[0] = 0.2
    diagnostics.quadratic_score_integral[0] = 0.3
    diagnostics.concave_score_integral[0] = 0.4
    summary = diagnostics.summary(0)
    assert summary["launch_reward_accounting"] == "best_progress"
    assert summary["selected_launch_credit"] == 0.75
    assert "not a comparable" in summary["selected_credit_caveat"]
    assert summary["raw_launch_velocity_integral_s"] == 0.75
    assert summary["raw_launch_linear_score_integral_s"] == pytest.approx(0.2)
    assert summary["raw_launch_quadratic_score_integral_s"] == pytest.approx(0.3)
    assert summary["raw_launch_concave_score_integral_s"] == pytest.approx(0.4)


def test_control_sampling_masks_match_launch_phase_and_stop_after_done():
    count = 11
    live = torch.ones(count, dtype=torch.bool)
    active = live.clone()
    outcome = torch.zeros(count, dtype=torch.long)
    normals = torch.full((count, 4), 6.0)
    flight = torch.zeros_like(live)
    touchdown = torch.zeros_like(live)
    forbidden = torch.zeros_like(live)
    recovered = torch.zeros_like(live)
    live[1] = False
    active[2] = False  # Pending readiness, not launch.
    outcome[3] = 1  # Active recovery contributes only to the active maximum.
    outcome[4] = 2
    normals[5] = 5.0  # Strictly greater than threshold, not >=.
    flight[6] = True
    touchdown[7] = True
    forbidden[8] = True
    recovered[9] = True
    normals[10] = torch.tensor([-20.0, 0.0, 5.01, 0.0])
    running, supported = velocity_sampling_masks(
        live, active, outcome, normals, 5.0, flight, touchdown, forbidden, recovered
    )
    assert running.nonzero().flatten().tolist() == [0, 3, 5, 6, 7, 10]
    assert supported.nonzero().flatten().tolist() == [0, 10]


def test_maxima_and_duration_weighted_raw_score_have_separate_sampling():
    diagnostics = LaunchDiagnostics(torch.zeros(2))
    live = torch.tensor([True, True])
    diagnostics.update(
        live,
        torch.tensor([True, True]),
        torch.tensor([True, False]),
        torch.tensor([0.5, -1.0]),
        torch.tensor([0.002, 0.0]),
        torch.tensor([-0.01, 0.0]),
        torch.tensor([0.004, 0.0]),
        torch.tensor([0.002, 0.0]),
        torch.tensor([0.006, 0.0]),
    )
    # First world finishes: active was cleared at this boundary, but its final
    # step's substep integrals still count. No physical maximum is inferred.
    diagnostics.update(
        live,
        torch.tensor([False, True]),
        torch.tensor([False, False]),
        torch.tensor([8.0, 2.0]),
        torch.tensor([0.016, 0.0]),
        torch.tensor([-0.02, 0.0]),
        torch.tensor([0.018, 0.0]),
        torch.tensor([0.016, 0.0]),
        torch.tensor([0.020, 0.0]),
    )
    # Another world's continuation cannot contaminate the first done snapshot.
    diagnostics.update(
        torch.tensor([False, True]),
        torch.tensor([False, True]),
        torch.tensor([False, False]),
        torch.tensor([99.0, 1.0]),
        torch.tensor([99.0, 0.0]),
        torch.tensor([-99.0, 0.0]),
        torch.tensor([99.0, 0.0]),
        torch.tensor([99.0, 0.0]),
        torch.tensor([99.0, 0.0]),
    )
    first = diagnostics.summary(0)
    assert first["launch_normalized_score"] == pytest.approx(0.6)
    assert first["supported_launch_duration_s"] == pytest.approx(0.03)
    assert first["raw_launch_velocity_integral_s"] == pytest.approx(0.018)
    assert first["raw_launch_linear_score_integral_s"] == pytest.approx(0.022)
    assert first["raw_launch_quadratic_score_integral_s"] == pytest.approx(0.018)
    assert first["launch_linear_normalized_score"] == pytest.approx(0.022 / 0.03)
    assert first["launch_quadratic_normalized_score"] == pytest.approx(0.6)
    assert first["raw_launch_concave_score_integral_s"] == pytest.approx(0.026)
    assert first["launch_concave_normalized_score"] == pytest.approx(0.026 / 0.03)
    assert first["active_control_samples"] == 1
    assert first["supported_preflight_control_samples"] == 1
    assert first[
        "max_active_upward_world_base_velocity_control_sampled_m_s"
    ] == pytest.approx(0.5)
    assert first[
        "max_supported_preflight_upward_world_base_velocity_control_sampled_m_s"
    ] == pytest.approx(0.5)
    second = diagnostics.summary(1)
    assert second["launch_normalized_score"] is None
    assert second["launch_linear_normalized_score"] is None
    assert second["launch_quadratic_normalized_score"] is None
    assert second["launch_concave_normalized_score"] is None
    assert (
        second["max_supported_preflight_upward_world_base_velocity_control_sampled_m_s"]
        is None
    )
    assert second["max_active_upward_world_base_velocity_control_sampled_m_s"] == 2.0


def test_no_samples_is_null_but_sampled_downward_velocity_is_zero():
    diagnostics = LaunchDiagnostics(torch.zeros(2))
    assert diagnostics.summary(0)["launch_normalized_score"] is None
    diagnostics.update(
        torch.tensor([True, True]),
        torch.tensor([False, True]),
        torch.tensor([False, True]),
        torch.tensor([3.0, -1.0]),
        torch.zeros(2),
        torch.zeros(2),
        torch.zeros(2),
        torch.zeros(2),
        torch.zeros(2),
    )
    key = "max_active_upward_world_base_velocity_control_sampled_m_s"
    assert diagnostics.summary(0)[key] is None
    assert diagnostics.summary(1)[key] == 0.0


def test_nonfinite_live_diagnostic_fails_but_finished_world_is_ignored():
    diagnostics = LaunchDiagnostics(torch.zeros(2))
    live = torch.tensor([False, True])
    diagnostics.update(
        live,
        live,
        live,
        torch.tensor([float("nan"), 0.0]),
        torch.zeros(2),
        torch.zeros(2),
        torch.zeros(2),
        torch.zeros(2),
        torch.zeros(2),
    )
    with pytest.raises(RuntimeError, match="raw launch velocity integral"):
        diagnostics.update(
            live,
            live,
            live,
            torch.zeros(2),
            torch.tensor([0.0, float("nan")]),
            torch.zeros(2),
            torch.zeros(2),
            torch.zeros(2),
            torch.zeros(2),
        )


@pytest.mark.parametrize("selected", ["linear", "quadratic", "concave"])
def test_selected_score_is_independent_of_common_scores(selected):
    diagnostics = LaunchDiagnostics(torch.zeros(1))
    mask = torch.ones(1, dtype=torch.bool)
    linear, quadratic = torch.tensor([0.015]), torch.tensor([0.009])
    concave = 2 * linear - quadratic
    diagnostics.update(
        mask,
        mask,
        mask,
        torch.tensor([1.0]),
        {"linear": linear, "quadratic": quadratic, "concave": concave}[selected],
        torch.tensor([-0.02]),
        linear,
        quadratic,
        concave,
    )
    summary = diagnostics.summary(0)
    assert summary["launch_normalized_score"] == pytest.approx(
        {"linear": 0.75, "quadratic": 0.45, "concave": 1.05}[selected]
    )
    assert summary["launch_linear_normalized_score"] == pytest.approx(0.75)
    assert summary["launch_quadratic_normalized_score"] == pytest.approx(0.45)
    assert summary["launch_concave_normalized_score"] == pytest.approx(1.05)


@pytest.mark.parametrize("field", ["linear", "quadratic", "concave"])
def test_nonfinite_common_score_fails(field):
    diagnostics = LaunchDiagnostics(torch.zeros(1))
    mask = torch.ones(1, dtype=torch.bool)
    zero = torch.zeros(1)
    bad = torch.tensor([float("nan")])
    with pytest.raises(RuntimeError, match=f"raw launch {field} score integral"):
        diagnostics.update(
            mask,
            mask,
            mask,
            zero,
            zero,
            zero,
            bad if field == "linear" else zero,
            bad if field == "quadratic" else zero,
            bad if field == "concave" else zero,
        )


@pytest.mark.parametrize(
    "branch,form",
    [
        ("control", "quadratic"),
        ("half", "quadratic"),
        ("linear", "linear"),
        ("sigma_control", "quadratic"),
        ("sigma_reset", "quadratic"),
        ("launch_control", "quadratic"),
        ("launch_x10", "quadratic"),
        ("launch_x100", "quadratic"),
        ("delay_control", "quadratic"),
        ("delay_low", "quadratic"),
        ("exit_contact_velocity", "quadratic"),
        ("exit_velocity", "quadratic"),
        ("qualified_launch_control", "quadratic"),
        ("qualified_launch_x10", "quadratic"),
        ("rollout_control", "quadratic"),
        ("rollout_long", "quadratic"),
        ("concave_control", "quadratic"),
        ("concave_launch", "concave"),
    ],
)
def test_shape_metadata_selection(tmp_path, branch, form):
    path = tmp_path / "branch_metadata.json"
    path.write_text(json.dumps({"branch": branch, "launch_score_form": form}))
    selected = select_launch_score_form(tmp_path)
    assert selected["launch_score_form"] == form
    assert selected["provenance"]["selection"] == "branch_metadata"
    assert selected["provenance"]["path"] == str(path)
    assert len(selected["provenance"]["sha256"]) == 64


def test_no_metadata_is_explicit_legacy_quadratic(tmp_path):
    selected = select_launch_score_form(tmp_path)
    assert selected["launch_score_form"] == "quadratic"
    assert selected["provenance"]["selection"] == "legacy_quadratic_no_branch_metadata"


@pytest.mark.parametrize("branch", ["control", "half"])
def test_old_branch_metadata_is_explicit_legacy_quadratic(tmp_path, branch):
    (tmp_path / "branch_metadata.json").write_text(json.dumps({"branch": branch}))
    selected = select_launch_score_form(tmp_path)
    assert selected["launch_score_form"] == "quadratic"
    assert selected["provenance"]["selection"] == (
        "legacy_quadratic_branch_metadata_without_shape"
    )


@pytest.mark.parametrize(
    "metadata",
    [
        {"branch": "linear"},
        {"branch": "linear", "launch_score_form": "typo"},
        {"branch": "linear", "launch_score_form": None},
        {"branch": "linear", "launch_score_form": "quadratic"},
        {"branch": "control", "launch_score_form": "linear"},
        {"launch_score_form": "linear"},
        {"branch": "unknown"},
        {"branch": "sigma_control"},
        {"branch": "sigma_reset"},
        {"branch": "sigma_reset", "launch_score_form": "linear"},
        {"branch": "launch_control"},
        {"branch": "launch_x10"},
        {"branch": "launch_x100"},
        {"branch": "delay_control"},
        {"branch": "delay_low"},
        {"branch": "delay_low", "launch_score_form": "linear"},
        {"branch": "launch_x100", "launch_score_form": "linear"},
        {"branch": "launch_x10", "launch_score_form": "linear"},
        {"branch": "qualified_launch_control"},
        {"branch": "qualified_launch_x10"},
        {"branch": "qualified_launch_control", "launch_score_form": "linear"},
        {"branch": "qualified_launch_x10", "launch_score_form": "linear"},
        [],
    ],
)
def test_malformed_shape_metadata_fails(tmp_path, metadata):
    (tmp_path / "branch_metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        select_launch_score_form(tmp_path)
    with pytest.raises(ValueError):
        select_launch_exit_mode(tmp_path)


def test_invalid_json_metadata_fails(tmp_path):
    (tmp_path / "branch_metadata.json").write_text("{")
    with pytest.raises(json.JSONDecodeError):
        select_launch_score_form(tmp_path)
    with pytest.raises(json.JSONDecodeError):
        select_launch_exit_mode(tmp_path)


@pytest.mark.parametrize("branch", ["rollout_control", "rollout_long"])
@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("launch_score_form", "linear"),
        ("launch_exit_mode", "contact"),
        ("landing_qualification", "legacy"),
    ],
)
@pytest.mark.parametrize("missing", [True, False])
def test_rollout_metadata_requires_explicit_consistent_selectors(
    tmp_path, branch, field, bad_value, missing
):
    metadata = {
        "branch": branch,
        "launch_score_form": "quadratic",
        "launch_exit_mode": "contact_and_velocity",
        "landing_qualification": "valid_launch",
    }
    if missing:
        del metadata[field]
    else:
        metadata[field] = bad_value
    (tmp_path / "branch_metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        select_landing_qualification(tmp_path)


@pytest.mark.parametrize("branch", ["concave_control", "concave_launch"])
@pytest.mark.parametrize(
    "field", ["launch_score_form", "launch_exit_mode", "landing_qualification"]
)
@pytest.mark.parametrize("missing", [True, False])
def test_concave_metadata_requires_exact_selectors(tmp_path, branch, field, missing):
    metadata = {
        "branch": branch,
        "launch_score_form": "concave" if branch == "concave_launch" else "quadratic",
        "launch_exit_mode": "contact_and_velocity",
        "landing_qualification": "valid_launch",
    }
    path = tmp_path / "branch_metadata.json"
    path.write_text(json.dumps(metadata))
    calls = []
    env = SimpleNamespace(
        num_envs=16,
        set_launch_score_form=lambda v: calls.append(("score", v)),
        set_launch_exit_mode=lambda v: calls.append(("exit", v)),
        set_landing_qualification=lambda v: calls.append(("landing", v)),
        set_launch_reward_accounting=lambda v: calls.append(("accounting", v)),
    )
    restore_launch_runtime(
        env,
        select_launch_score_form(tmp_path),
        select_launch_exit_mode(tmp_path),
        select_landing_qualification(tmp_path),
        select_launch_reward_accounting(tmp_path),
    )
    assert calls == [
        ("score", metadata["launch_score_form"]),
        ("exit", "contact_and_velocity"),
        ("landing", "valid_launch"),
        ("accounting", "integrated"),
    ]
    assert env.num_envs == 16  # Never restore the 4096 training worlds.
    if missing:
        del metadata[field]
    else:
        metadata[field] = {
            "launch_score_form": "quadratic"
            if branch == "concave_launch"
            else "concave",
            "launch_exit_mode": "contact",
            "landing_qualification": "legacy",
        }[field]
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        select_landing_qualification(tmp_path)


@pytest.mark.parametrize("mode", ["contact_and_velocity", "velocity"])
def test_velocity_exit_supported_mask_tracks_reward_eligibility(mode):
    # Flight/touchdown latches (and recovery) must not impose legacy gating.
    count = 10
    live = torch.ones(count, dtype=torch.bool)
    active = live.clone()
    outcome = torch.zeros(count, dtype=torch.long)
    normals = torch.full((count, 4), 6.0)
    flight = torch.ones_like(live)
    touchdown = torch.ones_like(live)
    forbidden = torch.zeros_like(live)
    recovered = torch.ones_like(live)
    complete = torch.zeros_like(live)
    live[1] = False
    active[2] = False
    outcome[3] = 1
    outcome[4] = 2
    normals[5] = 5.0
    forbidden[6] = True
    complete[7] = True
    normals[8] = torch.tensor([-10.0, 0.0, 5.01, 0.0])
    _, supported = velocity_sampling_masks(
        live,
        active,
        outcome,
        normals,
        5.0,
        flight,
        touchdown,
        forbidden,
        recovered,
        mode,
        complete,
    )
    assert supported.nonzero().flatten().tolist() == [0, 8, 9]


def test_velocity_exit_requires_completion_buffer():
    mask = torch.ones(1, dtype=torch.bool)
    with pytest.raises(ValueError, match="require launch_complete"):
        velocity_sampling_masks(
            mask,
            mask,
            torch.zeros(1),
            torch.ones(1, 4),
            5.0,
            ~mask,
            ~mask,
            ~mask,
            ~mask,
            "velocity",
        )


def test_launch_duration_includes_unsupported_eligible_substeps():
    diagnostics = LaunchDiagnostics(torch.zeros(1))
    live = torch.ones(1, dtype=torch.bool)
    diagnostics.update(
        live,
        live,
        ~live,
        torch.tensor([1.0]),
        torch.tensor([0.01]),
        torch.tensor([-0.02]),
        torch.tensor([0.015]),
        torch.tensor([0.01]),
        torch.tensor([0.02]),
    )
    summary = diagnostics.summary(0)
    assert summary["launch_duration_s"] == pytest.approx(0.02)
    assert summary["supported_launch_duration_s"] == summary["launch_duration_s"]
    assert summary["supported_preflight_control_samples"] == 0
    assert summary["launch_normalized_score"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "branch,mode",
    [("exit_contact_velocity", "contact_and_velocity"), ("exit_velocity", "velocity")],
)
def test_exit_metadata_restore_runtime(tmp_path, branch, mode):
    path = tmp_path / "branch_metadata.json"
    path.write_text(
        json.dumps(
            {
                "branch": branch,
                "launch_score_form": "quadratic",
                "launch_exit_mode": mode,
            }
        )
    )
    selected = select_launch_exit_mode(tmp_path)
    assert selected["launch_exit_mode"] == mode
    assert selected["provenance"]["selection"] == "branch_metadata"
    assert selected["provenance"]["path"] == str(path)
    assert selected["provenance"]["branch"] == branch
    assert len(selected["provenance"]["sha256"]) == 64
    calls = []
    env = SimpleNamespace(
        set_launch_score_form=lambda value: calls.append(("score", value)),
        set_launch_exit_mode=lambda value: calls.append(("exit", value)),
        set_landing_qualification=lambda value: calls.append(("landing", value)),
        set_launch_reward_accounting=lambda v: calls.append(("accounting", v)),
    )
    restore_launch_runtime(
        env,
        select_launch_score_form(tmp_path),
        selected,
        select_landing_qualification(tmp_path),
        select_launch_reward_accounting(tmp_path),
    )
    assert calls == [
        ("score", "quadratic"),
        ("exit", mode),
        ("landing", "legacy"),
        ("accounting", "integrated"),
    ]


@pytest.mark.parametrize(
    "branch",
    [
        None,
        "control",
        "half",
        "linear",
        "sigma_control",
        "sigma_reset",
        "launch_control",
        "launch_x10",
        "launch_x100",
        "delay_control",
        "delay_low",
    ],
)
def test_legacy_exit_metadata_explicitly_selects_contact(tmp_path, branch):
    if branch is not None:
        (tmp_path / "branch_metadata.json").write_text(
            json.dumps(
                {
                    "branch": branch,
                    "launch_score_form": "linear"
                    if branch == "linear"
                    else "quadratic",
                }
            )
        )
    selected = select_launch_exit_mode(tmp_path)
    assert selected["launch_exit_mode"] == "contact"
    assert selected["provenance"]["selection"].startswith("legacy_contact_")
    if branch is not None:
        path = tmp_path / "branch_metadata.json"
        metadata = json.loads(path.read_text())
        metadata["launch_exit_mode"] = "contact"
        path.write_text(json.dumps(metadata))
        selected = select_launch_exit_mode(tmp_path)
        assert selected["launch_exit_mode"] == "contact"
        assert selected["provenance"]["selection"] == "branch_metadata"


@pytest.mark.parametrize(
    "branch",
    [
        "exit_contact_velocity",
        "exit_velocity",
        "qualified_launch_control",
        "qualified_launch_x10",
    ],
)
@pytest.mark.parametrize("mode", [None, "contact", "typo", 1, [], {}])
def test_malformed_exit_mode_rejected(tmp_path, branch, mode):
    (tmp_path / "branch_metadata.json").write_text(
        json.dumps(
            {
                "branch": branch,
                "launch_score_form": "quadratic",
                "launch_exit_mode": mode,
            }
        )
    )
    with pytest.raises(ValueError, match="launch_exit_mode"):
        select_launch_exit_mode(tmp_path)


@pytest.mark.parametrize(
    "branch",
    [
        "exit_contact_velocity",
        "exit_velocity",
        "qualified_launch_control",
        "qualified_launch_x10",
    ],
)
def test_new_exit_branch_requires_explicit_mode(tmp_path, branch):
    (tmp_path / "branch_metadata.json").write_text(
        json.dumps(
            {
                "branch": branch,
                "launch_score_form": "quadratic",
            }
        )
    )
    with pytest.raises(ValueError, match="requires launch_exit_mode"):
        select_launch_exit_mode(tmp_path)


@pytest.mark.parametrize(
    "branch,mode",
    [
        ("control", "velocity"),
        ("linear", "contact_and_velocity"),
        ("exit_contact_velocity", "velocity"),
        ("exit_velocity", "contact_and_velocity"),
        ("landing_control", "contact"),
        ("landing_valid_launch", "velocity"),
        ("qualified_launch_control", "contact"),
        ("qualified_launch_x10", "velocity"),
    ],
)
def test_inconsistent_exit_branch_mode_rejected(tmp_path, branch, mode):
    (tmp_path / "branch_metadata.json").write_text(
        json.dumps(
            {
                "branch": branch,
                "launch_score_form": "linear" if branch == "linear" else "quadratic",
                "launch_exit_mode": mode,
            }
        )
    )
    with pytest.raises(ValueError, match="disagree"):
        select_launch_exit_mode(tmp_path)


@pytest.mark.parametrize(
    "branch,mode",
    [
        ("landing_control", "legacy"),
        ("landing_valid_launch", "valid_launch"),
        ("qualified_launch_control", "valid_launch"),
        ("qualified_launch_x10", "valid_launch"),
        ("rollout_control", "valid_launch"),
        ("rollout_long", "valid_launch"),
    ],
)
def test_landing_metadata_restores_before_reset(tmp_path, branch, mode):
    path = tmp_path / "branch_metadata.json"
    path.write_text(
        json.dumps(
            {
                "branch": branch,
                "launch_score_form": "quadratic",
                "launch_exit_mode": "contact_and_velocity",
                "landing_qualification": mode,
            }
        )
    )
    selected = select_landing_qualification(tmp_path)
    assert selected["landing_qualification"] == mode
    assert selected["provenance"]["selection"] == "branch_metadata"
    assert selected["provenance"]["branch"] == branch
    assert selected["provenance"]["path"] == str(path)
    assert len(selected["provenance"]["sha256"]) == 64
    calls = []
    env = SimpleNamespace(
        num_envs=16,
        set_launch_score_form=lambda v: calls.append(("score", v)),
        set_launch_exit_mode=lambda v: calls.append(("exit", v)),
        set_landing_qualification=lambda v: calls.append(("landing", v)),
        set_launch_reward_accounting=lambda v: calls.append(("accounting", v)),
        reset=lambda: calls.append(("reset", None)),
    )
    restore_launch_runtime(
        env,
        select_launch_score_form(tmp_path),
        select_launch_exit_mode(tmp_path),
        selected,
        select_launch_reward_accounting(tmp_path),
    )
    env.reset()
    assert calls == [
        ("score", "quadratic"),
        ("exit", "contact_and_velocity"),
        ("landing", mode),
        ("accounting", "integrated"),
        ("reset", None),
    ]


@pytest.mark.parametrize(
    "branch",
    [
        None,
        "control",
        "half",
        "linear",
        "sigma_control",
        "sigma_reset",
        "launch_control",
        "launch_x10",
        "launch_x100",
        "delay_control",
        "delay_low",
        "exit_contact_velocity",
        "exit_velocity",
    ],
)
def test_older_artifacts_explicitly_infer_legacy_landing(tmp_path, branch):
    path = tmp_path / "branch_metadata.json"
    if branch is not None:
        path.write_text(
            json.dumps(
                {
                    "branch": branch,
                    "launch_score_form": "linear"
                    if branch == "linear"
                    else "quadratic",
                    "launch_exit_mode": {
                        "exit_contact_velocity": "contact_and_velocity",
                        "exit_velocity": "velocity",
                    }.get(branch, "contact"),
                }
            )
        )
    selected = select_landing_qualification(tmp_path)
    assert selected["landing_qualification"] == "legacy"
    assert selected["provenance"]["selection"].startswith("legacy_")
    if branch is not None:
        metadata = json.loads(path.read_text())
        metadata["landing_qualification"] = "legacy"
        path.write_text(json.dumps(metadata))
        assert select_landing_qualification(tmp_path)["provenance"]["selection"] == (
            "branch_metadata"
        )


@pytest.mark.parametrize(
    "branch",
    [
        "landing_control",
        "landing_valid_launch",
        "qualified_launch_control",
        "qualified_launch_x10",
    ],
)
@pytest.mark.parametrize(
    "missing", ["launch_score_form", "launch_exit_mode", "landing_qualification"]
)
def test_landing_branches_require_all_runtime_metadata(tmp_path, branch, missing):
    metadata = {
        "branch": branch,
        "launch_score_form": "quadratic",
        "launch_exit_mode": "contact_and_velocity",
        "landing_qualification": "legacy"
        if branch == "landing_control"
        else "valid_launch",
    }
    del metadata[missing]
    (tmp_path / "branch_metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match=f"requires {missing}"):
        select_landing_qualification(tmp_path)


@pytest.mark.parametrize(
    "branch",
    [
        "landing_control",
        "landing_valid_launch",
        "qualified_launch_control",
        "qualified_launch_x10",
    ],
)
def test_landing_branches_reject_nonquadratic_score(tmp_path, branch):
    (tmp_path / "branch_metadata.json").write_text(
        json.dumps(
            {
                "branch": branch,
                "launch_score_form": "linear",
                "launch_exit_mode": "contact_and_velocity",
                "landing_qualification": "legacy"
                if branch == "landing_control"
                else "valid_launch",
            }
        )
    )
    with pytest.raises(ValueError, match="launch_score_form disagree"):
        select_landing_qualification(tmp_path)


@pytest.mark.parametrize(
    "branch",
    [
        "control",
        "exit_contact_velocity",
        "landing_control",
        "landing_valid_launch",
        "qualified_launch_control",
        "qualified_launch_x10",
    ],
)
@pytest.mark.parametrize("mode", [None, "typo", 1, [], {}, "legacy", "valid_launch"])
def test_landing_metadata_enforces_branch_consistency(tmp_path, branch, mode):
    expected = (
        "valid_launch"
        if branch
        in (
            "landing_valid_launch",
            "qualified_launch_control",
            "qualified_launch_x10",
        )
        else "legacy"
    )
    metadata = {
        "branch": branch,
        "launch_score_form": "quadratic",
        "launch_exit_mode": "contact"
        if branch == "control"
        else "contact_and_velocity",
        "landing_qualification": mode,
    }
    (tmp_path / "branch_metadata.json").write_text(json.dumps(metadata))
    if mode == expected:
        assert select_landing_qualification(tmp_path)["landing_qualification"] == mode
    else:
        with pytest.raises(ValueError, match="landing_qualification disagree"):
            select_landing_qualification(tmp_path)


def test_scheduled_unready_worlds_end_without_manual_command(evaluation_env):
    env, runner = evaluation_env
    env.set_scheduled_training_trigger("ready_or_terminate")
    case = evaluate_case(env, runner, None, 2.0, scheduled=True)
    assert case["counts"]["not_ready_at_trigger_failure"] == env.num_envs
    for row in case["replicas"]:
        assert row["terminated"] and not row["accepted_trigger"]
        assert row["peak_height_m"] is None
        assert row["global_peak_control_sampled_m"] >= row["final_base_height_m"]
