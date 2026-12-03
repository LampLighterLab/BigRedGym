"""Bounded nominal simulation probe; no policy, training, or hardware operation.

Run from the product root, after core validation/authorization, using frozen uv.
CPU: --device cpu --output-root /tmp/opencode/<new-study-directory>
Warp: --device cuda:0 --output-root /tmp/opencode/<different-new-directory>
      --selection-json <CPU-directory>/selection.json

The two replicas use separate worlds but the SAME seed/pose (17), so they are
correlated nominal repeats, not independent reliability evidence. Raw actor
commands may exceed one: this is not bounded-actor capability evidence. Selection
is descriptive and never promotes a configuration or authorizes training.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np


REPO = Path(__file__).resolve().parents[4]
CONTROL_DT = 0.01
PHYSICS_DT = 0.005
PREPARATION = 0.5
EVENT_HORIZON = 3.0
TIMINGS = {
    "preparation_s": PREPARATION,
    "crouch_ramp_s": 0.40,
    "crouch_hold_s": 0.20,
    "extension_hold_s": 0.08,
    "return_s": 0.20,
    "event_horizon_s": EVENT_HORIZON,
    "sampling": "endpoint linear targets, sampled/held at 100 Hz",
    "extension_thigh_calf_rad": [0.50, -1.00],
}
PROFILES = [{"name": "standing", "depth": 0.75, "extension_s": 0.0}] + [
    {"name": f"d{depth:.2f}_e{duration:.2f}", "depth": depth, "extension_s": duration}
    for depth in (0.90, 1.05, 1.20)
    for duration in (0.08, 0.16)
]
RANK_RULE = (
    "descending mean maximum post-trigger root height over both nominal repeats; "
    "exclude standing; missing/nonfinite/untriggered repeat ranks below all "
    "complete pairs; ties use declared CPU grid order; failures remain included"
)


def safe_band(limits):
    limits = np.asarray(limits)
    if (
        limits.ndim != 2
        or limits.shape[1] != 2
        or not np.isfinite(limits).all()
        or not (limits[:, 1] > limits[:, 0]).all()
    ):
        raise ValueError("joint limits must be finite ordered [joint, 2]")
    center = limits.mean(axis=1)
    radius = 0.45 * (limits[:, 1] - limits[:, 0])
    return center - radius, center + radius


def validate_target(target, lower, upper):
    target = np.asarray(target)
    if (
        target.shape != np.shape(lower)
        or target.shape != np.shape(upper)
        or not np.isfinite(target).all()
        or not ((target >= lower) & (target <= upper)).all()
    ):
        raise ValueError("target outside finite 90% joint band; no clamping allowed")
    return target


def posture(names, depth):
    values = {"hip": 0.0, "thigh": depth, "calf": -2 * depth}
    expected = {
        f"{leg}_{joint}_joint": value
        for leg in ("FL", "FR", "RL", "RR")
        for joint, value in values.items()
    }
    if set(names) != set(expected) or len(names) != 12:
        raise ValueError("expected exactly the canonical Go2 actuated joints")
    return np.array([expected[name] for name in names])


def schedule(profile, t, names):
    if profile not in PROFILES or not math.isfinite(t) or t < 0:
        raise ValueError("invalid bounded profile or post-trigger time")
    nominal = posture(names, 0.75)
    if profile == PROFILES[0]:
        return nominal
    crouch = posture(names, profile["depth"])
    extended = posture(names, 0.50)
    duration = profile["extension_s"]
    # Endpoint sampling retains the historical convention, now at 100 Hz.
    for start, length, a, b in (
        (0.0, 0.40, nominal, crouch),
        (0.40, 0.20, crouch, crouch),
        (0.60, duration, crouch, extended),
        (0.60 + duration, 0.08, extended, extended),
        (0.68 + duration, 0.20, extended, nominal),
    ):
        if t < start + length - 1e-9:
            fraction = min(max((t - start + CONTROL_DT) / length, 0), 1)
            return a + fraction * (b - a)
    return nominal


def actor_command(absolute, nominal, scale):
    scale = np.asarray(scale)
    if (
        not np.isfinite(scale).all()
        or not (scale > 0).all()
        or not np.isfinite(absolute).all()
        or not np.isfinite(nominal).all()
    ):
        raise ValueError("nonfinite command or invalid action scale")
    return (absolute - nominal) / scale


def select_cpu(results):
    expected = {(p["name"], replica) for p in PROFILES for replica in (0, 1)}
    actual = [(r["profile"]["name"], r["replica"]) for r in results]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError(
            "selection requires all fourteen CPU trials, failures included"
        )
    ranked = []
    for order, profile in enumerate(PROFILES[1:]):
        pair = [r for r in results if r["profile"] == profile]
        heights = [r["max_height_m"] for r in pair]
        complete = all(h is not None and math.isfinite(h) for h in heights)
        score = float(np.mean(heights)) if complete else None
        ranked.append(
            {
                "profile": profile,
                "mean_max_height_m": score,
                "complete_pair": complete,
                "stops": [r["stop"] for r in pair],
                "grid_order": order,
            }
        )
    ranked.sort(
        key=lambda r: (
            not r["complete_pair"],
            -(r["mean_max_height_m"] or 0),
            r["grid_order"],
        )
    )
    return {
        "schema": 1,
        "source_device": "cpu",
        "rank_rule": RANK_RULE,
        "profiles": [r["profile"] for r in ranked[:2]],
        "ranking": ranked,
        "timings": TIMINGS,
        "seed": 17,
        "replicas": 2,
        "promotion": False,
    }


def frozen_profiles(selection):
    if (
        selection["schema"] != 1
        or selection["source_device"] != "cpu"
        or selection["rank_rule"] != RANK_RULE
        or selection["timings"] != TIMINGS
        or selection["seed"] != 17
        or selection["replicas"] != 2
        or selection["promotion"] is not False
    ):
        raise ValueError("incompatible frozen CPU selection")
    chosen = selection["profiles"]
    if (
        len(chosen) != 2
        or chosen[0] == chosen[1]
        or any(p not in PROFILES[1:] for p in chosen)
    ):
        raise ValueError("Warp requires exactly two distinct declared CPU profiles")
    return [PROFILES[0], *chosen]


def array(tensor):
    return tensor.detach().cpu().numpy().copy()


def save_json(path, data):
    def serialize(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(type(value).__name__)

    text = json.dumps(data, indent=2, default=serialize, allow_nan=False) + "\n"
    if len(text.encode()) > 100_000:
        raise ValueError(f"committable JSON exceeds 100 KB: {path}")
    path.write_text(text)


def observer_class(base):
    class ObservedJump(base):
        recording = False

        def _pre_compute_torques(self):
            super()._pre_compute_torques()
            if not self.recording:
                return
            indices = self.actuated_dof_indices
            default = self.default_dof_pos.index_select(1, indices)
            position = self.dof_pos.index_select(1, indices)
            velocity = self.dof_vel.index_select(1, indices)
            raw_pd = (
                self.p_gains * (default + self.dof_pos_target - position)
                + self.d_gains * (self.dof_vel_target - velocity)
                + self.tau_ff
            )
            self.observation = {
                "pre_root": array(self.root_states)[0],
                "pre_foot_normal_N": array(
                    self.contact_forces[:, self.feet_indices, 2]
                )[0],
                "joint_target": self.script_target.copy(),
                "actor_action": self.script_action.copy(),
                "raw_residual": array(self.raw_dof_pos_target)[0],
                "ema_residual": array(self.dof_pos_target)[0],
                "applied_target": array(default + self.dof_pos_target)[0],
                "pre_q": array(position)[0],
                "pre_dq": array(velocity)[0],
                "raw_pd_torque": array(raw_pd)[0],
                "live_before_control": self.live_before_control,
            }

        def _post_compute_torques(self):
            super()._post_compute_torques()
            if self.recording:
                self.observation["applied_torque"] = array(self.torques)[0]
                self.observation["clipped"] = (
                    np.abs(self.observation["raw_pd_torque"])
                    > array(self.actuated_torque_limits).reshape(-1) + 1e-5
                )

        def _post_physics_step(self):
            super()._post_physics_step()
            if not self.recording:
                return
            root = array(self.root_states)[0]
            row = self.observation
            row.update(
                {
                    "phase": array(self.phase)[0],
                    "root": root,
                    "tilt_rad": np.arccos(
                        np.clip(1 - 2 * (root[3:5] ** 2).sum(), -1, 1)
                    ),
                    "foot_normal_N": array(
                        self.contact_forces[:, self.feet_indices, 2]
                    )[0],
                    "nonfoot_norm_N": array(
                        self.contact_forces[:, self._nonfoot_indices].norm(dim=-1)
                    )[0],
                    "q": array(self.dof_pos)[0],
                    "dq": array(self.dof_vel)[0],
                }
            )
            for name in (
                "ready",
                "active",
                "outcome",
                "launch_complete",
                "flight_confirmed",
                "ascent_confirmed",
                "apex_recorded",
                "touchdown",
                "_recovery_complete",
                "time_since_trigger",
            ):
                row[name] = array(getattr(self, name))[0]
            self.rows.append(row)

    return ObservedJump


def advance(env, absolute, action, post_trigger, tick):
    """Native hook order, early stop at first physics done; no automatic reset.

    No event predicate is modified. On a partial control step we deliberately
    omit post-decimation bookkeeping rather than advance a dead world.
    """
    import torch

    env.script_target = absolute.copy()
    env.script_action = action.copy()
    env.live_before_control = not bool(env.to_be_reset.any())
    if not env.live_before_control:
        raise RuntimeError("attempt to advance a completed trial")
    actoraction = {
        "dof_pos_target": torch.as_tensor(
            action[None], dtype=env.dof_pos_target.dtype, device=env.device
        )
    }
    env.set_states(["dof_pos_target"], actoraction["dof_pos_target"])
    env._reset_buffers()
    env._pre_decimation_step()
    for substep in range(2):
        env._pre_compute_torques()
        env.torques = env._compute_torques()
        env._post_compute_torques()
        env._step_backend()
        env._post_physics_step()
        row = env.rows[-1]
        row["post_trigger"] = post_trigger
        row["time_s"] = (tick * 2 + substep + 1) * PHYSICS_DT
        row["finite"] = all(np.isfinite(value).all() for value in row.values())
        physical_done = bool(((env.outcome >= 2) | env._recovery_complete).any())
        row["first_done"] = physical_done
        if physical_done:
            env._check_terminations_and_timeouts()
        if not row["finite"] or physical_done:
            return "nonfinite_trace" if not row["finite"] else "first_done_physics"
    env._post_decimation_step()
    env._check_terminations_and_timeouts()
    if bool(env.to_be_reset.any()):
        env.rows[-1]["first_done"] = True
        return "first_done_control"
    return None


def summarize(rows, support_force, flight_confirmation):
    event = [r for r in rows if r["post_trigger"]]
    finite = all(r["finite"] for r in rows)
    result = {
        "finite_trace": finite,
        "max_height_m": None,
        "max_physical_vz_m_s": None,
        "first_detachment": None,
        "independent_real_flight": False,
    }
    if not finite or not event:
        return result
    z = np.array([r["root"][2] for r in event])
    vz = np.array([r["root"][9] for r in event])
    air = np.array([(r["foot_normal_N"] <= support_force).all() for r in event])
    result.update(
        {
            "max_height_m": float(z.max()),
            "reached_goal_height": bool(z.max() >= 0.55),
            "max_physical_vz_m_s": float(vz.max()),
            "max_abs_normalized_action": float(
                max(abs(r["actor_action"]).max() for r in event)
            ),
            "normalized_action_exceeds_one": any(
                (abs(r["actor_action"]) > 1).any() for r in event
            ),
            "clipped_joint_sample_fraction": float(
                np.mean([r["clipped"] for r in event])
            ),
            "nonfoot_contact": any((r["nonfoot_norm_N"] > 5).any() for r in event),
            "final_outcome": int(event[-1]["outcome"]),
            "task_qualifying_launch": bool(event[-1]["launch_complete"]),
            "task_apex": bool(event[-1]["apex_recorded"]),
            "task_touchdown": bool(event[-1]["touchdown"]),
            "task_recovery": bool(event[-1]["_recovery_complete"]),
        }
    )
    starts = np.flatnonzero(air & ~np.r_[False, air[:-1]])
    segments = []
    for start in starts:
        end = int(start)
        while end + 1 < len(air) and air[end + 1]:
            end += 1
        # Last supported sample is the pre-step state when detachment occurs on
        # the first post-trigger sample; never substitute first-air release data.
        release = event[start - 1]["root"] if start else event[0]["pre_root"]
        release_supported = start > 0 or bool(
            (event[0]["pre_foot_normal_N"] > support_force).any()
        )
        duration = (end - start + 1) * PHYSICS_DT
        upward = float(vz[start : end + 1].max()) > 0.1
        real_flight = duration >= flight_confirmation - 1e-6 and upward
        segments.append(
            {
                "start_s": float(event[start]["time_s"]),
                "duration_s": duration,
                "last_supported_observed": release_supported,
                "release_height_m": float(release[2]),
                "release_vz_m_s": float(release[9]),
                "vreq_m_s": math.sqrt(2 * 9.81 * max(0.55 - release[2], 0)),
                "ballistic_apex_m": float(
                    release[2] + max(release[9], 0) ** 2 / (2 * 9.81)
                ),
                "peak_height_m": float(z[start : end + 1].max()),
                "apex_observed": bool(
                    (vz[start : end + 1] > 0).any() and (vz[start : end + 1] <= 0).any()
                ),
                "returned_to_support": end + 1 < len(air),
                "real_flight": real_flight,
                "ballistic_goal_launch": bool(
                    real_flight
                    and release_supported
                    and release[9] >= math.sqrt(2 * 9.81 * max(0.55 - release[2], 0))
                ),
            }
        )
    result["first_detachment"] = segments[0] if segments else None
    result["flight_segments"] = segments
    result["independent_real_flight"] = any(s["real_flight"] for s in segments)
    result["independent_recovery_criteria"] = (
        "final continuous 0.5s with every foot normal > support threshold, "
        "tilt < 0.35rad, abs(vz) < 0.1m/s, no nonfoot norm >5N; "
        "requires earlier observed physical flight and resupport"
    )
    tail = event[-100:]
    result["independent_recovery"] = bool(
        any(s["real_flight"] and s["returned_to_support"] for s in segments)
        and len(tail) == 100
        and all(
            (r["foot_normal_N"] > support_force).all()
            and r["tilt_rad"] < 0.35
            and abs(r["root"][9]) < 0.1
            and not (r["nonfoot_norm_N"] > 5).any()
            for r in tail
        )
    )
    return result


def run_trial(profile, replica, device, output):
    import torch
    from gym.envs.base.domain_randomization import apply_domain_randomization_override
    from gym.envs.go2.go2jump import Go2Jump
    from gym.envs.go2.go2jump_config import Go2JumpAlignedCfg, Go2JumpAlignedRunnerCfg
    from gym.utils.helpers import class_to_dict, set_seed
    from gym.utils.task_registry import select_backend, task_registry

    cfg, runner = Go2JumpAlignedCfg(), Go2JumpAlignedRunnerCfg()
    cfg.env.num_envs = 1
    cfg.seed = runner.seed = 17
    cfg.push_robots.toggle = False
    apply_domain_randomization_override(cfg, "off")
    task_registry.convert_frequencies_to_params(cfg, runner)
    if (
        cfg.control.ctrl_dt != CONTROL_DT
        or cfg.sim_dt != PHYSICS_DT
        or cfg.control.decimation != 2
        or cfg.control.action_ema_tau != 0.095
        or cfg.jump.controller_contract != "deploy_v1"
    ):
        raise ValueError("core does not implement the approved aligned controller")
    set_seed(17)
    env = observer_class(Go2Jump)(
        cfg=cfg,
        device=device,
        headless=True,
        backend=select_backend(cfg, device, "mujoco"),
    )
    label = f"{profile['name']}-r{replica}"
    env.rows = []
    result = {
        "profile": profile,
        "replica": replica,
        "seed": 17,
        "triggered": False,
        "stop": "preparation",
        "preparation_s": 0.0,
    }
    try:
        env.set_interactive_mode(True)
        indices = array(env.actuated_dof_indices)
        names = env.actuated_dof_names
        nominal = array(env.default_dof_pos)[0, indices]
        scale = array(env.scales["dof_pos_target"])
        lower, upper = safe_band(array(env.dof_pos_limits)[indices])
        for depth in (0.50, 0.75, profile["depth"]):
            validate_target(posture(names, depth), lower, upper)
        if (
            not np.all(array(env.p_gains) == 80)
            or not np.all(array(env.d_gains) == 2)
            or np.any(array(env.raw_dof_pos_target) != 0)
            or np.any(array(env.dof_pos_target) != 0)
        ):
            raise ValueError(
                "nominal simulation 80/2 and zero raw/EMA actions required"
            )
        if not np.allclose(
            scale.reshape(-1), np.tile([0.2, 0.3, 0.3], 4)
        ) or not np.allclose(nominal, posture(names, 0.75)):
            raise ValueError("unexpected nominal pose or anisotropic action scaling")
        settings = {
            "cfg": class_to_dict(cfg),
            "runner": class_to_dict(runner),
            "actuated_names": names,
            "dof_names": env.dof_names,
            "body_names": env.robot_layout.body_names,
            "safe_lower": lower,
            "safe_upper": upper,
            "p_gains": array(env.p_gains),
            "d_gains": array(env.d_gains),
            "mass": array(env._backend.link_mass),
            "contact_friction": array(env._backend.contact_friction),
            "torque_limits": array(env.actuated_torque_limits),
            "scale": scale,
            "nominal": nominal,
            "ema_alpha": env.action_ema_alpha,
            "initial_raw": array(env.raw_dof_pos_target),
            "initial_ema": array(env.dof_pos_target),
            "initial_phase": array(env.phase),
            "initial_root": array(env.root_states),
            "initial_q": array(env.dof_pos),
            "initial_done": array(env.to_be_reset),
            "constructor_warmup": "native core reset, not bypassed",
        }
        save_json(output / f"{label}-settings.json", settings)
        env.recording = True
        stop = "initial_done" if bool(env.to_be_reset.any()) else None
        if not stop:
            for tick in range(50):
                stop = advance(env, nominal, np.zeros(12), False, tick)
                result["preparation_s"] = env.rows[-1]["time_s"]
                if stop:
                    break
        if not stop:
            mask = torch.ones(1, dtype=torch.bool, device=device)
            heights = torch.full((1, 1), 0.55, device=device)
            result["ready_before_trigger"] = bool(env.ready.item())
            env.rearm(mask)
            env.set_pending_goal(mask, heights)
            result["triggered"] = bool(env.trigger(mask, heights).all())
            if not result["triggered"]:
                stop = "trigger_rejected_no_fallback"
        if not stop:
            for tick in range(300):
                absolute = validate_target(
                    schedule(profile, tick * CONTROL_DT, names), lower, upper
                )
                action = actor_command(absolute, nominal, scale).reshape(-1)
                stop = advance(env, absolute, action, True, tick)
                if stop:
                    break
        result["stop"] = stop or "bounded_horizon"
        result.update(
            summarize(
                env.rows, cfg.jump.support_force, cfg.jump.flight_confirmation_time
            )
        )
        result["samples_200Hz"] = len(env.rows)
        save_json(output / f"{label}.json", result)
        return result
    finally:
        if env.rows:
            np.savez_compressed(
                output / f"{label}.npz",
                **{key: np.stack([r[key] for r in env.rows]) for key in env.rows[0]},
            )
        env._backend.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cpu", "cuda:0"))
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--selection-json", type=Path)
    args = parser.parse_args(argv)
    if (args.device == "cuda:0") != (args.selection_json is not None):
        parser.error(
            "only Warp requires --selection-json; CPU always runs the fixed grid"
        )
    output = args.output_root.resolve()
    if not output.is_relative_to(Path("/tmp/opencode").resolve()):
        parser.error("--output-root must be a new directory under /tmp/opencode")
    profiles = (
        PROFILES
        if args.device == "cpu"
        else frozen_profiles(json.loads(args.selection_json.read_text()))
    )
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(REPO))
    sources = [
        *sorted((REPO / "gym").rglob("*.py")),
        REPO / "uv.lock",
        REPO / "pyproject.toml",
        Path(__file__),
        REPO / "go2_deploy/custom_implementation/go2jump.py",
        REPO / "resources/robots/go2/urdf/go2.urdf",
    ]
    metadata = {
        "command": shlex.join(sys.argv),
        "cwd": str(Path.cwd()),
        "device": args.device,
        "profiles": profiles,
        "timings": TIMINGS,
        "planned_trials": 2 * len(profiles),
        "replicas": 2,
        "seed": 17,
        "replica_interpretation": (
            "separate worlds, same seed/pose; correlated nominal repeats"
        ),
        "control_path": (
            "actoraction[dof_pos_target] -> set_states -> core scale -> EMA -> PD"
        ),
        "stop": (
            "first physical done, single world, no further substeps/reset; "
            "partial control bookkeeping omitted"
        ),
        "observers": "original hooks called exactly once, copy-only, no RNG draws",
        "randomization": "all domain randomization off; pushes off; nominal pose/reset",
        "initial_ema": 0,
        "no_policy_training_hardware": True,
        "selection_source": str(args.selection_json),
        "selection_sha256": None
        if args.selection_json is None
        else hashlib.sha256(args.selection_json.read_bytes()).hexdigest(),
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip(),
        "git_status": subprocess.check_output(
            ["git", "status", "--short"], cwd=REPO, text=True
        ),
        "hashes": {
            str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources
        },
    }
    # Provenance may span >100 KB as gym grows: split hashes from concise settings.
    hashes = metadata.pop("hashes")
    save_json(output / "provenance.json", metadata)
    save_json(output / "source-hashes.json", hashes)
    import torch

    torch.set_num_threads(1)
    results = []
    for profile in profiles:
        for replica in (0, 1):
            results.append(run_trial(profile, replica, args.device, output))
            save_json(output / "summary.json", results)
    if args.device == "cpu":
        save_json(output / "selection.json", select_cpu(results))
    report = [
        "# Bounded nominal scripted capability",
        "",
        "No PPO, pretrained policy, hardware, or automatic promotion.",
        "Raw actions can exceed one; not bounded-actor proof.",
        "Same seed/pose repeats are correlated, not reliability trials.",
        "Independent flight measurements are distinct from task latches.",
        "All planned trials, including preparation/trigger failures, are denominators.",
        "",
        "| Profile | Repeat | Triggered | Stop | Max z (m) | Physical flight |",
        "|---|---:|---|---|---:|---|",
    ]
    for r in results:
        report.append(
            f"| {r['profile']['name']} | {r['replica']} | {r['triggered']} | "
            f"{r['stop']} | {r['max_height_m']} | {r['independent_real_flight']} |"
        )
    report += [
        "",
        "See summary.json, per-trial settings and 200 Hz NPZ traces.",
        "Selection ranks observed height with failures retained, not success.",
        "No good takeoff means best-observed schedules remain failed evidence.",
    ]
    (output / "REPORT.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
