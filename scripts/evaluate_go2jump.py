"""Headless go2jump event measurements; no acceptance/learning-quality gate.

Run from the product root with uv run --frozen python <this file> --help.
Private task buffers are read deliberately for this study, not as a public API.
Each requested height starts fresh episodes. No failed/completed world is reset
inside a case; its first final snapshot is retained while other worlds finish.
Deterministic means mean-policy inference and nominal randomization-off physics,
not a promise of bitwise CPU/Warp equivalence or independent random variation
among identically initialized replicas.
"""

import argparse
import copy
import hashlib
import inspect
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys

import torch

from gym.envs.base.domain_randomization import apply_domain_randomization_override
from gym.utils.helpers import class_to_dict, get_load_path, set_seed
from gym.utils.task_registry import task_registry


FAMILIES = {
    "height": ("jump_apex",),
    "landing": ("jump_landing",),
    "tilt": ("jump_tilt",),
    "drift": ("jump_drift",),
    "postmotion": ("jump_postmotion",),
    "actuation": ("jump_torque", "jump_action_change"),
    "unsafe": ("jump_unsafe", "jump_terminal_unsafe"),
}


def select_launch_score_form(run_dir: Path) -> dict:
    """Resolve runtime-only shape, with explicit legacy quadratic provenance."""
    path = Path(run_dir) / "branch_metadata.json"
    if not path.exists():
        return {
            "launch_score_form": "quadratic",
            "provenance": {"selection": "legacy_quadratic_no_branch_metadata"},
        }
    metadata = json.loads(path.read_text())
    if not isinstance(metadata, dict):
        raise ValueError("Branch metadata must be a JSON object")
    if "branch" not in metadata or metadata["branch"] not in (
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
        "landing_control",
        "landing_valid_launch",
        "qualified_launch_control",
        "qualified_launch_x10",
        "rollout_control",
        "rollout_long",
        "concave_control",
        "concave_launch",
    ):
        raise ValueError("Branch metadata requires a known branch")
    branch = metadata["branch"]
    if "launch_score_form" not in metadata:
        if branch not in ("control", "half"):
            raise ValueError("Nonlegacy branch metadata requires launch_score_form")
        form = "quadratic"
        selection = "legacy_quadratic_branch_metadata_without_shape"
    else:
        form = metadata["launch_score_form"]
        if form not in ("linear", "quadratic", "concave"):
            raise ValueError(f"Invalid launch_score_form: {form!r}")
        expected = {"linear": "linear", "concave_launch": "concave"}.get(
            branch, "quadratic"
        )
        if form != expected:
            raise ValueError("Branch and launch_score_form disagree")
        selection = "branch_metadata"
    return {
        "launch_score_form": form,
        "provenance": {
            "selection": selection,
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "branch": branch,
        },
    }


def select_launch_exit_mode(run_dir: Path) -> dict:
    """Old artifacts explicitly retain contact exit; new forks must declare mode."""
    # Reuse the branch/shape boundary validation, including the known whitelist.
    score = select_launch_score_form(run_dir)
    path = Path(run_dir) / "branch_metadata.json"
    if not path.exists():
        return {
            "launch_exit_mode": "contact",
            "provenance": {"selection": "legacy_contact_no_branch_metadata"},
        }
    metadata = json.loads(path.read_text())
    branch = metadata["branch"]
    expected = {
        "exit_contact_velocity": "contact_and_velocity",
        "exit_velocity": "velocity",
        "landing_control": "contact_and_velocity",
        "landing_valid_launch": "contact_and_velocity",
        "qualified_launch_control": "contact_and_velocity",
        "qualified_launch_x10": "contact_and_velocity",
        "rollout_control": "contact_and_velocity",
        "rollout_long": "contact_and_velocity",
        "concave_control": "contact_and_velocity",
        "concave_launch": "contact_and_velocity",
    }.get(branch, "contact")
    if "launch_exit_mode" not in metadata:
        if branch in (
            "exit_contact_velocity",
            "exit_velocity",
            "landing_control",
            "landing_valid_launch",
            "qualified_launch_control",
            "qualified_launch_x10",
            "rollout_control",
            "rollout_long",
            "concave_control",
            "concave_launch",
        ):
            raise ValueError("Exit branch metadata requires launch_exit_mode")
        mode = "contact"
        selection = "legacy_contact_branch_metadata_without_exit_mode"
    else:
        mode = metadata["launch_exit_mode"]
        if mode != expected:
            raise ValueError("Branch and launch_exit_mode disagree")
        selection = "branch_metadata"
    return {
        "launch_exit_mode": mode,
        "provenance": score["provenance"] | {"selection": selection},
    }


def select_landing_qualification(run_dir: Path) -> dict:
    """Only pre-landing-study artifacts may infer the legacy qualification."""
    exit_selection = select_launch_exit_mode(run_dir)
    path = Path(run_dir) / "branch_metadata.json"
    if not path.exists():
        return {
            "landing_qualification": "legacy",
            "provenance": {"selection": "legacy_no_branch_metadata"},
        }
    metadata = json.loads(path.read_text())
    branch = metadata["branch"]
    expected = (
        "valid_launch"
        if branch
        in (
            "landing_valid_launch",
            "qualified_launch_control",
            "qualified_launch_x10",
            "rollout_control",
            "rollout_long",
            "concave_control",
            "concave_launch",
        )
        else "legacy"
    )
    if "landing_qualification" not in metadata:
        if branch in (
            "landing_control",
            "landing_valid_launch",
            "qualified_launch_control",
            "qualified_launch_x10",
            "rollout_control",
            "rollout_long",
            "concave_control",
            "concave_launch",
        ):
            raise ValueError("Landing branch metadata requires landing_qualification")
        mode = "legacy"
        selection = "legacy_branch_metadata_without_landing_qualification"
    else:
        mode = metadata["landing_qualification"]
        if mode != expected:
            raise ValueError("Branch and landing_qualification disagree")
        selection = "branch_metadata"
    return {
        "landing_qualification": mode,
        "provenance": exit_selection["provenance"] | {"selection": selection},
    }


def select_launch_reward_accounting(run_dir: Path) -> dict:
    """V24/V25 must declare accounting; older artifacts mean integrated."""
    landing = select_landing_qualification(run_dir)
    path = Path(run_dir) / "branch_metadata.json"
    if not path.exists():
        return {
            "launch_reward_accounting": "integrated",
            "provenance": {"selection": "legacy_integrated_no_branch_metadata"},
        }
    metadata = json.loads(path.read_text())
    expected = {
        "launch_progress_integrated": "integrated",
        "launch_progress_best": "best_progress",
        "fresh_launch_progress": "best_progress",
        "fresh_touchdown_stability": "best_progress",
        "settling_all_reward_plateau": "best_progress",
        "scheduled_trigger_readiness_fresh": "best_progress",
        "scheduled_trigger_readiness_plateau": "best_progress",
    }
    study = metadata.get("study_kind")
    if study in expected and metadata["branch"] != "concave_launch":
        raise ValueError("Progress study requires concave_launch branch")
    if "launch_reward_accounting" not in metadata:
        if study in expected:
            raise ValueError("Progress study requires launch_reward_accounting")
        mode = "integrated"
        selection = "legacy_integrated_branch_metadata_without_accounting"
    else:
        mode = metadata["launch_reward_accounting"]
        # A progress intervention without its study identity is not a legacy run.
        if mode != expected.get(study, "integrated"):
            raise ValueError("Study and launch_reward_accounting disagree")
        selection = "branch_metadata"
    return {
        "launch_reward_accounting": mode,
        "provenance": landing["provenance"] | {"selection": selection},
    }


def select_scheduled_training_trigger(run_dir: Path) -> dict:
    """Old artifacts are permissive; V36 must declare its training-only gate."""
    path = Path(run_dir) / "branch_metadata.json"
    if not path.exists():
        return {
            "scheduled_training_trigger": "permissive",
            "provenance": {"selection": "legacy_permissive_no_branch_metadata"},
        }
    metadata = json.loads(path.read_text())
    v36 = metadata.get("study_kind") in {
        "scheduled_trigger_readiness_fresh",
        "scheduled_trigger_readiness_plateau",
    }
    if "scheduled_training_trigger" not in metadata:
        if v36:
            raise ValueError("V36 requires scheduled_training_trigger")
        mode = "permissive"
        selection = "legacy_permissive_branch_metadata_without_gate"
    else:
        mode = metadata["scheduled_training_trigger"]
        if mode != ("ready_or_terminate" if v36 else "permissive"):
            raise ValueError("Study and scheduled_training_trigger disagree")
        selection = "branch_metadata"
    return {
        "scheduled_training_trigger": mode,
        "provenance": {
            "selection": selection,
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        },
    }


def restore_launch_runtime(
    env, score_selection, exit_selection, landing_selection, accounting_selection
):
    """Apply artifact runtime selectors before evaluation resets/steps."""
    env.set_launch_score_form(score_selection["launch_score_form"])
    env.set_launch_exit_mode(exit_selection["launch_exit_mode"])
    env.set_landing_qualification(landing_selection["landing_qualification"])
    env.set_launch_reward_accounting(accounting_selection["launch_reward_accounting"])


def finite(value, label):
    if not torch.isfinite(value).all():
        raise RuntimeError(f"Nonfinite {label} in measured trajectory")


def velocity_sampling_masks(
    live,
    active,
    outcome,
    foot_normal,
    support_force,
    flight_confirmed,
    touchdown,
    forbidden,
    recovery_complete,
    launch_exit_mode="contact",
    launch_complete=None,
):
    """Pure control-snapshot masks; not a reconstruction of substep phases."""
    running = live & active & (outcome <= 1) & ~forbidden & ~recovery_complete
    if launch_exit_mode not in ("contact", "contact_and_velocity", "velocity"):
        raise ValueError(f"Invalid launch_exit_mode: {launch_exit_mode!r}")
    launch = (
        live
        & active
        & (outcome == 0)
        & (foot_normal > support_force).any(dim=1)
        & ~forbidden
    )
    if launch_exit_mode == "contact":
        launch &= ~recovery_complete & ~flight_confirmed & ~touchdown
    else:
        if launch_complete is None:
            raise ValueError("Velocity exit diagnostics require launch_complete")
        launch &= ~launch_complete
    return running, launch


class LaunchDiagnostics:
    """Accumulate snapshots and raw per-control-step integrals independently."""

    def __init__(self, template, launch_reward_accounting="integrated"):
        self.launch_reward_accounting = launch_reward_accounting
        self.max_active = torch.zeros_like(template)
        self.max_supported = torch.zeros_like(template)
        self.active_samples = torch.zeros_like(template, dtype=torch.long)
        self.supported_samples = torch.zeros_like(template, dtype=torch.long)
        self.velocity_integral = torch.zeros_like(template)
        self.linear_score_integral = torch.zeros_like(template)
        self.quadratic_score_integral = torch.zeros_like(template)
        self.concave_score_integral = torch.zeros_like(template)
        self.launch_duration = torch.zeros_like(template)

    def update(
        self,
        live,
        active,
        supported,
        world_vz,
        velocity_integral,
        delay_integral,
        linear_score_integral,
        quadratic_score_integral,
        concave_score_integral,
    ):
        finite(world_vz[live], "sampled world upward velocity")
        finite(velocity_integral[live], "raw launch velocity integral")
        finite(delay_integral[live], "raw launch delay integral")
        finite(linear_score_integral[live], "raw launch linear score integral")
        finite(quadratic_score_integral[live], "raw launch quadratic score integral")
        finite(concave_score_integral[live], "raw launch concave score integral")
        upward = world_vz.clamp(min=0.0)
        self.max_active[active] = torch.maximum(self.max_active[active], upward[active])
        self.max_supported[supported] = torch.maximum(
            self.max_supported[supported], upward[supported]
        )
        self.active_samples.add_(active)
        self.supported_samples.add_(supported)
        # These buffers reset each control step, but integrate every task substep.
        # Do not apply runner termination masks or divide out configured weights.
        self.velocity_integral[live] += velocity_integral[live]
        self.linear_score_integral[live] += linear_score_integral[live]
        self.quadratic_score_integral[live] += quadratic_score_integral[live]
        self.concave_score_integral[live] += concave_score_integral[live]
        self.launch_duration[live] -= delay_integral[live]

    def summary(self, index):
        duration = float(self.launch_duration[index])
        integral = float(self.velocity_integral[index])
        linear = float(self.linear_score_integral[index])
        quadratic = float(self.quadratic_score_integral[index])
        concave = float(self.concave_score_integral[index])
        return {
            "launch_reward_accounting": self.launch_reward_accounting,
            "selected_launch_credit": integral,
            "selected_credit_caveat": (
                "best_progress is discrete bounded credit, not an integrated score; "
                "its credit/duration is not a comparable launch score/rate. "
                "raw_launch_velocity_integral_s is a historical selected-credit "
                "alias; common linear/quadratic/concave integrals stay physical."
            ),
            "max_active_upward_world_base_velocity_control_sampled_m_s": (
                float(self.max_active[index]) if self.active_samples[index] else None
            ),
            "max_supported_preflight_upward_world_base_velocity_control_sampled_m_s": (
                float(self.max_supported[index])
                if self.supported_samples[index]
                else None
            ),
            "active_control_samples": int(self.active_samples[index]),
            "supported_preflight_control_samples": int(self.supported_samples[index]),
            "raw_launch_velocity_integral_s": integral,
            "supported_launch_duration_s": duration,
            "launch_duration_s": duration,
            "launch_normalized_score": integral / duration if duration > 0.0 else None,
            "raw_launch_linear_score_integral_s": linear,
            "raw_launch_quadratic_score_integral_s": quadratic,
            "raw_launch_concave_score_integral_s": concave,
            "launch_concave_normalized_score": (
                concave / duration if duration > 0.0 else None
            ),
            "launch_linear_normalized_score": linear / duration
            if duration > 0.0
            else None,
            "launch_quadratic_normalized_score": (
                quadratic / duration if duration > 0.0 else None
            ),
        }


def reward_families(reward_cfg):
    """Select configured families without silently dropping new or legacy terms."""
    families = dict(FAMILIES)
    launch_terms = {"jump_launch_velocity", "jump_launch_delay"}
    configured_launch = launch_terms.intersection(reward_cfg["weights"])
    if configured_launch and configured_launch != launch_terms:
        raise ValueError("Launch study requires both velocity and delay terms")
    if configured_launch:
        families["launch_velocity"] = ("jump_launch_velocity",)
        families["launch_delay"] = ("jump_launch_delay",)
    readiness_terms = {"jump_ready_progress", "jump_ready_completion"}
    configured_readiness = readiness_terms.intersection(reward_cfg["weights"])
    if configured_readiness and configured_readiness != readiness_terms:
        raise ValueError("Readiness study requires both progress and completion terms")
    if configured_readiness:
        families["ready_progress"] = ("jump_ready_progress",)
        families["ready_completion"] = ("jump_ready_completion",)
    if "jump_touchdown_stability" in reward_cfg["weights"]:
        families["touchdown_stability"] = ("jump_touchdown_stability",)
    expected = {term for terms in families.values() for term in terms}
    actual = set(reward_cfg["weights"]) | set(reward_cfg["termination_weight"])
    if actual != expected:
        raise ValueError(
            f"Study reward terms differ: expected {expected}, got {actual}"
        )
    return families


class TouchdownDiagnostics:
    """Read-only physics samples, truncated at each world's first control done.

    Support loss is a physical observation, NOT proof of commanded re-jumps.
    The full physical hold is independent of launch qualification/reward caps.
    """

    def __init__(self, template, dt):
        self.dt = dt
        self.live = torch.ones_like(template, dtype=torch.bool)
        self.hold = torch.zeros_like(template)
        self.max_hold = torch.zeros_like(template)
        self.best = torch.zeros_like(template)
        self.raw_credit = torch.zeros_like(template)
        self.loss_elapsed = torch.zeros_like(template)
        self.loss_counted = torch.zeros_like(template, dtype=torch.bool)
        self.loss_episodes = torch.zeros_like(template, dtype=torch.long)
        self.max_vz = torch.zeros_like(template)
        self.samples = torch.zeros_like(template, dtype=torch.long)

    def observe(self, env):
        live = self.live
        finite(env.root_states[live], "physics root state")
        normals = env.contact_forces[:, env.feet_indices, 2]
        finite(normals[live], "physics foot normal forces")
        finite(env._touchdown_stability_best[live], "touchdown stability best")
        finite(env._touchdown_stability_pulse[live], "touchdown stability credit")
        _, _, _, _, _, stable = env._jump_measurements()
        post = live & env.touchdown
        holding = post & stable
        self.hold[live] = torch.where(holding[live], self.hold[live] + self.dt, 0.0)
        self.max_hold[live] = torch.maximum(self.max_hold[live], self.hold[live])
        self.best[live] = torch.maximum(
            self.best[live], env._touchdown_stability_best[live]
        )
        # Pulse is cumulative within each control step; differences are captured
        # by the caller once per control step, never summed at physics frequency.
        loss = post & ~(normals > 5.0).any(dim=1)
        self.loss_elapsed[live] = torch.where(
            loss[live], self.loss_elapsed[live] + self.dt, 0.0
        )
        self.loss_counted[live & ~loss] = False
        new_loss = loss & ~self.loss_counted & (self.loss_elapsed >= 0.01 - 1e-6)
        self.loss_episodes.add_(new_loss)
        self.loss_counted |= new_loss
        self.max_vz[post] = torch.maximum(
            self.max_vz[post], env.root_states[post, 9].clamp(min=0.0)
        )
        self.samples.add_(post)

    def summary(self, index):
        return {
            "sampling_hz": 1.0 / self.dt,
            "touchdown_stability_best_fraction": float(self.best[index]),
            "max_stability_hold_s": float(self.best[index]) * 0.2,
            "raw_touchdown_stability_credit": float(self.raw_credit[index]),
            "max_physical_post_touchdown_stable_hold_s": float(self.max_hold[index]),
            "post_touchdown_support_loss_episodes": int(self.loss_episodes[index]),
            "support_loss_interpretation": (
                "No foot normal >5 N for >=10 ms, separated by recontact; "
                "NOT proof of commanded re-jumps"
            ),
            "max_post_touchdown_upward_world_velocity_m_s": (
                float(self.max_vz[index]) if self.samples[index] else None
            ),
            "post_touchdown_physics_samples": int(self.samples[index]),
        }


@torch.no_grad()
def evaluate_case(
    env, runner, height, seconds, *, physics_diagnostics=False, scheduled=False
):
    """Optional fresh-profile observer; no control, reward, or RNG mutations."""
    if not physics_diagnostics:
        return _evaluate_case(env, runner, height, seconds, scheduled=scheduled)
    if env.cfg.jump.controller_contract != "deploy_v1":
        raise ValueError("Physics diagnostics require the fresh deploy_v1 profile")
    diagnostics = TouchdownDiagnostics(
        env.peak_height, env.dt / env.cfg.control.decimation
    )
    original = env._update_jump_state
    had_override = "_update_jump_state" in vars(env)

    def observed_update():
        original()
        diagnostics.observe(env)

    # Install after reset/warm-up in _evaluate_case, not during reset itself.
    try:
        return _evaluate_case(
            env,
            runner,
            height,
            seconds,
            diagnostics,
            observed_update,
            scheduled=scheduled,
        )
    finally:
        if had_override:
            env._update_jump_state = original
        else:
            vars(env).pop("_update_jump_state", None)


def _evaluate_case(
    env,
    runner,
    height,
    seconds,
    diagnostics=None,
    observed_update=None,
    *,
    scheduled=False,
):
    # reset() takes one physics/control warm-up step. Arm manual mode before it
    # too, so a saved config cannot auto-trigger during that warm-up.
    env.set_interactive_mode(True)
    env.reset()
    env.set_interactive_mode(not scheduled)
    aligned = env.cfg.jump.controller_contract == "deploy_v1"
    if not aligned:
        env.goal_height.fill_(height)
    goals = None if scheduled else torch.full_like(env.goal_height, height)
    global_peak = env.root_states[:, 2].clone()
    count = env.num_envs
    finished = torch.zeros_like(env.ready)
    accepted = torch.zeros_like(env.ready)
    requested = torch.zeros_like(env.ready)
    ready_at_trigger = torch.zeros_like(env.ready)
    trigger_time = torch.full_like(env.peak_height, -1.0)
    trigger_xy = torch.zeros_like(env._trigger_xy)
    max_drift = torch.zeros_like(env.peak_height)
    landed = torch.zeros_like(env.ready)
    flight = torch.zeros_like(env.ready)
    apex = torch.zeros_like(env.ready)
    apex_height = torch.zeros_like(env.peak_height)
    touchdown = torch.zeros_like(env.ready)
    launch_diagnostics = LaunchDiagnostics(
        env.peak_height, env.launch_reward_accounting
    )
    reward_cfg = runner.critic_cfg["reward"]
    families = reward_families(reward_cfg)
    expected = {term for terms in families.values() for term in terms}
    totals = {name: torch.zeros_like(env.peak_height) for name in expected}
    records = [None] * count

    def snapshot(mask, elapsed, horizon=False):
        _, _, tilt, velocity, omega, stable = env._jump_measurements()
        for i in mask.nonzero().flatten().tolist():
            outcome = int(env.outcome[i])
            is_done = bool(env.to_be_reset[i])
            success = is_done and outcome == 1 and not bool(env.terminated[i])
            eligible = bool(accepted[i] & flight[i] & apex[i])
            peak = float(apex_height[i]) if eligible else None
            terms = {name: float(value[i]) for name, value in totals.items()}
            records[i] = {
                "replica": i,
                "accepted_trigger": bool(accepted[i]),
                "trigger_time_s": float(trigger_time[i]) if accepted[i] else None,
                "ready_at_trigger": bool(ready_at_trigger[i]) if requested[i] else None,
                "confirmed_flight": bool(flight[i]),
                "detected_apex": bool(apex[i]),
                "touchdown": bool(touchdown[i]),
                "launch_complete": bool(env.launch_complete[i]),
                "landing_latched": bool(landed[i]),
                "final_success_after_recovery": success,
                "mere_landing_without_final_success": bool(landed[i]) and not success,
                "physical_failure": outcome == 2,
                "not_ready_at_trigger_failure": outcome == 4,
                "deadline": outcome == 3,
                "readiness_failure": outcome == 4
                if scheduled
                else not aligned and not bool(accepted[i]),
                "trigger_failure": aligned and not bool(accepted[i]),
                "horizon_unfinished": horizon and not is_done,
                "outcome_code": outcome,
                "final_done": is_done,
                "terminated": bool(env.terminated[i]),
                "timed_out": bool(env.timed_out[i]),
                "observed_seconds": elapsed,
                "final_base_height_m": float(env.root_states[i, 2]),
                "final_tilt_deg": math.degrees(float(tilt[i])),
                "final_base_speed_m_s": float(velocity[i].norm()),
                "final_angular_speed_rad_s": float(omega[i].norm()),
                "final_foot_normal_forces_N": (
                    env.contact_forces[i, env.feet_indices, 2].tolist()
                ),
                "final_support_stable": bool(stable[i]),
                "final_settle_elapsed_s": float(env._settle_elapsed[i]),
                "readiness_best_fraction": float(env._ready_best[i]),
                "readiness_completed_once": bool(env._ready_completion_paid[i]),
                "final_phase_frequency_hz": float(env.phase_frequency[i, 0]),
                "time_since_trigger_s": float(env.time_since_trigger[i, 0]),
                "recovery_elapsed_s": float(env._recovery_elapsed[i]),
                "eligible_apex": eligible,
                "peak_height_m": peak,
                "global_peak_control_sampled_m": float(global_peak[i]),
                "latched_goal_m": float(env.goal_height[i, 0]) if accepted[i] else None,
                "peak_height_error_m": (
                    peak - float(env.goal_height[i, 0]) if eligible else None
                ),
                "max_horizontal_drift_m": (
                    float(max_drift[i]) if accepted[i] else None
                ),
                "reward_terms": terms,
                "reward_families": {
                    family: sum(terms[name] for name in names)
                    for family, names in families.items()
                },
                "total_reward": sum(terms.values()),
                "launch_diagnostics": launch_diagnostics.summary(i),
            }
            if diagnostics is not None:
                records[i]["touchdown_diagnostics"] = diagnostics.summary(i)
        finished.logical_or_(mask)

    finite(env.root_states, "reset root state")
    # A reset warm-up failure is a denominator member, not a discarded reset.
    snapshot(env.to_be_reset.clone(), 0.0)
    if aligned and not scheduled:
        env.rearm(~finished)
        env.set_pending_goal(~finished, goals)
    if diagnostics is not None:
        diagnostics.live.copy_(~finished)
        env._update_jump_state = observed_update
    steps = math.ceil(seconds / env.dt)
    for step in range(steps):
        if finished.all():
            break
        live = ~finished
        if not scheduled:
            if aligned:
                request = (
                    live
                    & ~requested
                    & (step * env.dt >= env.cfg.jump.auto_trigger_delay - 1e-6)
                )
                requested |= request
            else:
                request = live & ~accepted & env.ready
                requested |= request
            ready_at_trigger[request] = env.ready[request]
            newly_accepted = env.trigger(request, goals)
            accepted |= newly_accepted
            trigger_time[newly_accepted] = step * env.dt
            trigger_xy[newly_accepted] = env.root_states[newly_accepted, :2]
        was_active = env.active.clone() & live
        actions = runner.get_inference_actions()
        finite(actions[live], "policy actions")
        runner.set_actions(runner.actor_cfg["actions"], actions)
        if diagnostics is not None:
            diagnostics.live.copy_(live)
        env.step()
        global_peak[live] = torch.maximum(global_peak[live], env.root_states[live, 2])
        if scheduled:
            new = live & env._actor_triggered & ~accepted
            accepted |= new
            requested |= new | (live & (env.outcome == 4))
            ready_at_trigger[new] = True
            trigger_xy[new] = env._trigger_xy[new]
            trigger_time[new] = (step + 1) * env.dt
        if diagnostics is not None:
            finite(env._touchdown_stability_pulse[live], "touchdown stability credit")
            diagnostics.raw_credit[live] += env._touchdown_stability_pulse[live]
        # Never call runner.reset_envs(): reward readers and snapshots must see
        # the terminal transition, and completed replicas must not re-enter.
        finite(env.root_states[live], "root state")
        finite(env.peak_height[live], "peak height")
        active_sample, supported_sample = velocity_sampling_masks(
            live,
            env.active,
            env.outcome,
            env.contact_forces[:, env.feet_indices, 2],
            env.cfg.jump.support_force,
            env.flight_confirmed,
            env.touchdown,
            env._forbidden_step,
            env._recovery_complete,
            env.launch_exit_mode,
            env.launch_complete,
        )
        launch_diagnostics.update(
            live,
            active_sample,
            supported_sample,
            env.root_states[:, 9],
            env._integrals["launch_velocity"],
            env._integrals["launch_delay"],
            env._integrals["launch_linear_score"],
            env._integrals["launch_quadratic_score"],
            env._integrals["launch_concave_score"],
        )
        flight |= live & env.flight_confirmed
        first_apex = live & env.apex_recorded & ~apex
        # Preserve the height that actually earned the one-shot score, not a
        # potentially higher body oscillation later in the same flight.
        apex_height[first_apex] = env.peak_height[first_apex]
        apex |= live & env.apex_recorded
        touchdown |= live & env.touchdown
        landed |= live & ((env.outcome == 1) | (env._landing_pulse > 0))
        drift = (env.root_states[:, :2] - trigger_xy).norm(dim=1)
        measuring = was_active | (live & env.active)
        max_drift[measuring] = torch.maximum(max_drift[measuring], drift[measuring])
        # Exactly OnPolicyRunner.update_rewards_dict's integration and masks.
        ordinary = runner.get_rewards(
            reward_cfg["weights"], modifier=env.dt, mask=~env.terminated
        )
        terminal = runner.get_rewards(
            reward_cfg["termination_weight"], modifier=env.dt, mask=env.terminated
        )
        for name, value in (ordinary | terminal).items():
            finite(value[live], f"reward {name}")
            totals[name][live] += value[live]
        snapshot(live & env.to_be_reset, (step + 1) * env.dt)
    snapshot(~finished, steps * env.dt, horizon=True)
    flags = (
        "accepted_trigger",
        "confirmed_flight",
        "detected_apex",
        "touchdown",
        "launch_complete",
        "landing_latched",
        "final_success_after_recovery",
        "mere_landing_without_final_success",
        "physical_failure",
        "not_ready_at_trigger_failure",
        "deadline",
        "readiness_failure",
        "trigger_failure",
        "horizon_unfinished",
        "eligible_apex",
    )
    counts = {name: sum(row[name] for row in records) for name in flags}
    errors = [row["peak_height_error_m"] for row in records if row["eligible_apex"]]
    return {
        "goal_height_m": height,
        "trigger_protocol": {
            "selection": "scheduled_ready_or_terminate",
            "goal": "sampled by task on acceptance",
        }
        if scheduled
        else (
            {
                "controller_contract": "deploy_v1",
                "selection": "fixed_delay_once_independent_of_readiness",
                "delay_s": env.cfg.jump.auto_trigger_delay,
                "boundary": "first control decision at or after delay, post-warmup",
                "goal": "pending requested height; visible reset goal until accepted",
                "rearm": "once after warmup, nonfinished worlds only",
            }
            if aligned
            else {
                "controller_contract": "legacy_v1",
                "selection": "immediately_when_ready",
                "goal": "requested height visible from post-reset",
            }
        ),
        "denominator": count,
        "counts": counts,
        "readiness_failure_denominator": 0 if aligned and not scheduled else count,
        "rates_all_replicas": {
            name: None
            if aligned and not scheduled and name == "readiness_failure"
            else value / count
            for name, value in counts.items()
        },
        "eligible_apex_count": len(errors),
        "mean_absolute_peak_height_error_m": (
            sum(abs(error) for error in errors) / len(errors) if errors else None
        ),
        "reward_family_totals": {
            name: sum(row["reward_families"][name] for row in records)
            for name in families
        },
        "replicas": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load_run", required=True)
    parser.add_argument("--checkpoint", type=int, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument(
        "--task",
        choices=(
            "go2jump",
            "go2jump_sim_reference",
            "go2jump_reference_init",
            "go2jump_complete_reference",
            "go2jump_standing_reference",
        ),
        default="go2jump",
    )
    parser.add_argument("--protocol", choices=("manual", "scheduled"), default="manual")
    parser.add_argument("--original_cfg", action="store_true")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--replicas", "--num_envs", type=int, default=16)
    parser.add_argument("--heights", type=float, nargs="+", default=[0.45, 0.55, 0.65])
    parser.add_argument("--seconds", type=float, default=7.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--physics_diagnostics",
        action="store_true",
        help="Fresh touchdown-stability profile only: read-only physics diagnostics",
    )
    args = parser.parse_args()
    if args.replicas < 1 or args.seed < 0 or args.checkpoint < 0:
        parser.error(
            "positive replicas, nonnegative seed and explicit checkpoint required"
        )
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("use cpu or cuda[:index] for MuJoCo CPU or Warp")
    import gym.envs  # noqa: F401

    task_source = Path(inspect.getfile(task_registry.get_task_class(args.task)))
    task_source_hash = hashlib.sha256(task_source.read_bytes()).hexdigest()
    env_cfg, train_cfg = copy.deepcopy(
        task_registry.get_cfgs(
            args.task,
            original_cfg=args.original_cfg,
            experiment_name=args.task,
            load_run=args.load_run,
        )
    )
    low, high = env_cfg.jump.goal_height_range
    if not all(math.isfinite(h) and low <= h <= high for h in args.heights):
        parser.error(f"heights must be finite and in [{low}, {high}]")
    minimum = (
        env_cfg.jump.readiness_deadline
        + env_cfg.jump.event_deadline
        + env_cfg.jump.recovery_time
        + 0.5
    )
    if not math.isfinite(args.seconds) or args.seconds < max(7.0, minimum):
        parser.error(f"seconds must be finite and >= {max(7.0, minimum)}")
    path = Path(
        get_load_path(
            name=args.task,
            load_run=args.load_run,
            checkpoint=args.checkpoint,
        )
    ).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if (
        "_v36-" in path.parent.name
        and not (path.parent / "branch_metadata.json").is_file()
    ):
        parser.error("V36 launcher run requires branch_metadata.json")
    score_selection = select_launch_score_form(path.parent)
    exit_selection = select_launch_exit_mode(path.parent)
    landing_selection = select_landing_qualification(path.parent)
    accounting_selection = select_launch_reward_accounting(path.parent)
    training_trigger_selection = select_scheduled_training_trigger(path.parent)
    if args.physics_diagnostics:
        metadata_path = path.parent / "branch_metadata.json"
        if (
            not metadata_path.exists()
            or json.loads(metadata_path.read_text()).get("study_kind")
            not in (
                "fresh_touchdown_stability",
                "settling_all_reward_plateau",
                "scheduled_trigger_readiness_fresh",
                "scheduled_trigger_readiness_plateau",
            )
            or env_cfg.jump.controller_contract != "deploy_v1"
        ):
            parser.error("physics diagnostics require a settling study with deploy_v1")
    source_configs = {"env": class_to_dict(env_cfg), "runner": class_to_dict(train_cfg)}
    env_cfg.env.num_envs = args.replicas
    env_cfg.seed = args.seed
    env_cfg.push_robots.toggle = False
    apply_domain_randomization_override(env_cfg, "off")
    train_cfg.runner.device = args.device
    train_cfg.runner.resume = False
    train_cfg.logging.enable_local_saving = False
    train_cfg.log_dir = None
    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    set_seed(args.seed)
    env = task_registry.make_env(args.task, env_cfg, args.device, True, "mujoco")
    try:
        # Constructor has no active event; select before any evaluation reset.
        restore_launch_runtime(
            env,
            score_selection,
            exit_selection,
            landing_selection,
            accounting_selection,
        )
        env.set_scheduled_training_trigger(
            training_trigger_selection["scheduled_training_trigger"]
        )
        runner = task_registry.make_alg_runner(env, train_cfg)
        runner.load(path, load_optimizer=False)
        runner.switch_to_eval()
        cases = []
        if (
            args.protocol == "scheduled"
            and env.scheduled_training_trigger != "ready_or_terminate"
        ):
            parser.error("scheduled evaluation requires V36 readiness-gate metadata")
        for height in [None] if args.protocol == "scheduled" else args.heights:
            # Match initial phase/frequency draws across commanded heights.
            set_seed(args.seed)
            cases.append(
                evaluate_case(
                    env,
                    runner,
                    height,
                    args.seconds,
                    physics_diagnostics=args.physics_diagnostics,
                    scheduled=args.protocol == "scheduled",
                )
            )
        report = {
            "protocol": "go2jump-event-study-v1",
            "checkpoint": str(path),
            "checkpoint_sha256": digest,
            "launch_score_form": env.launch_score_form,
            "launch_score_form_selection": score_selection["provenance"],
            "launch_exit_mode": env.launch_exit_mode,
            "launch_exit_mode_selection": exit_selection["provenance"],
            "landing_qualification": env.landing_qualification,
            "landing_qualification_selection": landing_selection["provenance"],
            "launch_reward_accounting": env.launch_reward_accounting,
            "launch_reward_accounting_selection": accounting_selection["provenance"],
            "scheduled_training_trigger": env.scheduled_training_trigger,
            "scheduled_training_trigger_selection": training_trigger_selection[
                "provenance"
            ],
            "task_source_sha256": task_source_hash,
            "command": shlex.join([sys.executable, *sys.argv]),
            "revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "worktree": subprocess.check_output(
                ["git", "status", "--short"], text=True
            ),
            "arguments": vars(args) | {"output": str(args.output)},
            "config_source": "saved_original" if args.original_cfg else "current_task",
            "source_configs_before_overrides": source_configs,
            "env_config": class_to_dict(env_cfg),
            "runner_config": class_to_dict(train_cfg),
            "reward_config": runner.critic_cfg["reward"],
            # These constants live in Go2Jump's reward readers/integrator, not
            # its config. Record them explicitly for interpretation of totals.
            "reward_scales_from_task_implementation": {
                "apex_error_m": 0.1,
                "tilt_deg": 20.0,
                "drift_m": 0.2,
                "postmotion_linear_m_s": 0.5,
                "postmotion_angular_rad_s": 2.0,
                "torque": "per-joint actuated torque limits; mean squared",
                "action_change": "normalized policy-action units; mean squared",
                "safe_joint_range_fraction": 0.9,
                "unsafe": "violation / safe range; mean squared",
                "forbidden_contact_force_N": 5.0,
                "forbidden_terminal_cost": 5.0,
                "launch_height_guard_m": env.LAUNCH_HEIGHT_GUARD,
                "launch_gravity_m_s2": env.LAUNCH_GRAVITY,
            },
            "observation_action_scales": class_to_dict(env_cfg.scaling),
            "lifecycle": class_to_dict(env_cfg.jump),
            "device": str(env.device),
            "backend": type(env._backend).__name__,
            "seed": args.seed,
            "num_envs": env.num_envs,
            "dt_s": env.dt,
            "sim_dt_s": env_cfg.sim_dt,
            "control": class_to_dict(env_cfg.control),
            "rollout": class_to_dict(train_cfg.algorithm),
            "checkpoint_iteration": runner.it,
            "measurement_contract": {
                "nominal_domain_randomization": "off",
                "external_pushes": False,
                "policy": "deterministic clean observations; eval mode",
                "trigger": "see each case's explicit trigger_protocol",
                "physics_diagnostics": (
                    "post-original _update_jump_state; first-control-done truncated; "
                    "reset warmup excluded; physical hold has no qualification gate; "
                    "support loss is NOT proof of commanded re-jumps"
                    if args.physics_diagnostics
                    else "disabled"
                ),
                "reset_warmup": "one task reset step excluded from reward totals",
                "completion": "first final done, never merely latched landing",
                "launch_completion": (
                    "launch_complete is the task's per-world persistent exit latch, "
                    "recorded at the first final snapshot or horizon; independent "
                    "of confirmed flight, landing, and final success"
                ),
                "reward": (
                    "weighted; ordinary ~terminated, terminal terminated; readiness "
                    "and best-progress launch credit are discrete payments"
                ),
                "reward_window": (
                    "post-reset settling/wait through first final done or horizon"
                ),
                "readiness_reward": (
                    "best-hold progress and first completion are discrete payments; "
                    "pre-trigger only, bounded to 1 progress unit and 1 completion"
                ),
                "drift": (
                    "maximum XY norm from trigger, sampled at active control steps "
                    "including final"
                ),
                "velocity_maxima": {
                    "sampling": (
                        "post-step control boundaries only; reset warm-up excluded"
                    ),
                    "frequency_hz": 1.0 / env.dt,
                    "frame": "world base linear z velocity, clamped below at zero",
                    "active_mask": (
                        "not previously done & active & outcome<=1 & "
                        "~forbidden_step & ~recovery_complete"
                    ),
                    "supported_preflight_mask": (
                        "active_mask & outcome==0 & any foot normal>support_force "
                        "& ~flight_confirmed & ~touchdown"
                        if env.launch_exit_mode == "contact"
                        else "not previously done & active & outcome==0 & "
                        "any foot normal>support_force & ~launch_complete & "
                        "~forbidden_step; no flight/touchdown exclusion"
                    ),
                    "support_force_N": env.cfg.jump.support_force,
                    "limitation": (
                        f"{1.0 / env.dt:g} Hz control sampling, not physics-substep "
                        "maxima or true peaks; terminal active clearing and phase "
                        "latches can exclude "
                        "the final sample or launch intervals between boundaries"
                    ),
                    "missing_phase": "null maximum when no eligible control samples",
                },
                "launch_normalized_score": {
                    "formula": "sum(raw launch_velocity) / sum(-raw launch_delay)",
                    "frequency_hz": env.cfg.control.decimation / env.dt,
                    "integration": (
                        "200 Hz at nominal config; task physics-substep integrals "
                        "read once per control step through first done, including "
                        "terminal step; reset warm-up excluded"
                    ),
                    "interpretation": (
                        "duration-weighted selected launch score, not a "
                        "physical velocity peak; null when launch duration is zero"
                        if env.launch_reward_accounting == "integrated"
                        else "selected discrete best-progress credit / duration; "
                        "NOT a comparable integrated launch score/rate or physical "
                        "velocity peak; null when launch duration is zero"
                    ),
                    "duration": (
                        "launch_duration_s = sum(-raw launch_delay); "
                        "supported_launch_duration_s is a historical alias, not a "
                        "support-only measurement in velocity exit modes. New-mode "
                        "raw integrals include eligible unsupported samples; supported "
                        "maxima/counts remain support-specific control snapshots"
                    ),
                    "weights_and_masks": (
                        "unweighted raw integrals, independent of saved reward weights "
                        "(including legacy sets without launch terms); task launch "
                        "mask only, no runner termination mask"
                    ),
                },
                "common_launch_scores": {
                    "integrals": (
                        "raw_launch_linear_score_integral_s and "
                        "raw_launch_quadratic_score_integral_s and "
                        "raw_launch_concave_score_integral_s: physics-integrated "
                        "under identical task launch eligibility, regardless of "
                        "selection"
                    ),
                    "normalized_ratios": (
                        "launch_linear_normalized_score and "
                        "launch_quadratic_normalized_score and "
                        "launch_concave_normalized_score divide each common integral "
                        "by launch_duration_s; null for zero duration"
                    ),
                    "cross_shape_comparison": (
                        "Use COMMON quadratic score or physical metrics, not selected "
                        "launch_normalized_score or selected weighted rewards"
                    ),
                    "concave_formula": "2*x-x^2, x=clamp(vz/v_required, 0, 1)",
                    "cross_exit_comparison": (
                        "Exit modes change launch eligibility, so even common score "
                        "integrals/ratios do not share a fixed measurement window; "
                        "new modes include eligible unsupported substeps"
                    ),
                },
                "height_reference": (
                    "base origin above flat ground; only confirmed-flight "
                    "detected apex eligible"
                ),
                "replicas": (
                    "fresh episodes with matched task RNG seed across heights; "
                    "nominal replicas can be identical"
                ),
                "thresholds": "none; measurements are not learned-quality acceptance",
                "private_task_buffers": [
                    "_trigger_xy",
                    "_landing_pulse",
                    "_recovery_elapsed",
                    "_integrals.launch_velocity",
                    "_integrals.launch_delay",
                    "_integrals.launch_linear_score",
                    "_integrals.launch_quadratic_score",
                    "_integrals.launch_concave_score",
                    "_forbidden_step",
                    "_recovery_complete",
                ],
            },
            "cases": cases,
        }
        # Fail rather than publishing NaN/Infinity as a fictitious measurement.
        encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "cases": [
                        {
                            "height_m": c["goal_height_m"],
                            "denominator": c["denominator"],
                            "counts": c["counts"],
                        }
                        for c in cases
                    ],
                },
                allow_nan=False,
            )
        )
    finally:
        env._backend.close()


if __name__ == "__main__":
    main()
