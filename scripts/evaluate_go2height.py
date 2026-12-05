"""Fixed-schedule Go2Height base-height tracking evaluation.

Deterministic actor-mean actions on MuJoCo CPU and flat ground, without pushes
or domain randomization, with zero planar-velocity and yaw-rate commands. The
commanded base height follows SCHEDULE. Robots are never reset: a base contact,
the task's termination condition, is recorded as a failure and the simulation
continues. Writes a per-control-step CSV, a JSON report, and a PDF figure;
--check exits nonzero unless every replica meets the requirement thresholds.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from gym import GYM_ROOT_DIR
from gym.envs.base.domain_randomization import apply_domain_randomization_override
from gym.utils.helpers import class_to_dict, get_load_path, set_seed
from gym.utils.task_registry import task_registry

PROTOCOL = "go2height-steps-v1"
# (segment start [s], commanded base height [m]); the last segment ends at
# DURATION_S.
SCHEDULE = ((0.0, 0.38), (4.0, 0.15), (8.0, 0.38), (12.0, 0.15), (16.0, 0.38))
DURATION_S = 20.0
# Feet carrying more than this vertical load [N] count as in contact.
CONTACT_THRESHOLD_N = 5.0


def schedule_steps(dt):
    """Return the height command of every control step and segment boundaries."""
    boundaries = [round(start / dt) for start, _ in SCHEDULE]
    boundaries.append(round(DURATION_S / dt))
    commands = np.empty(boundaries[-1])
    for (_, height), start, end in zip(SCHEDULE, boundaries[:-1], boundaries[1:]):
        commands[start:end] = height
    return commands, boundaries


@torch.no_grad()
def run_schedule(env, runner, commands, gait_frequency, initial_phases):
    """Simulate the schedule and return [sample, replica] arrays.

    Sample i is the state after i control steps. Its command is the one the
    policy observed during step i; sample 0 repeats the first command.
    """
    env.phase_frequency[:] = gait_frequency
    env.phase[:, 0] = torch.as_tensor(initial_phases, device=env.device)
    env._update_phase_observation()
    env._update_gait_reference()
    start_xy = env.root_states[:, :2].clone()
    thighs = env.actuated_dof_indices[env._thigh_actuators]
    calves = env.actuated_dof_indices[env._calf_actuators]
    failed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    no_action = torch.full((env.num_envs,), float("nan"), device=env.device)
    records = []

    def record(command, max_abs_action):
        x, y, z, w = env.base_quat.unbind(dim=1)
        roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = torch.asin(torch.clamp(2 * (w * y - z * x), -1.0, 1.0))
        tilt = torch.acos(torch.clamp(-env.projected_gravity[:, 2], -1.0, 1.0))
        loads = env.contact_forces[:, env.feet_indices, 2]
        values = {
            # The exact scheduled value; the task's float32 copy differs by <1e-8.
            "command_m": torch.full(
                (env.num_envs,), float(command), dtype=torch.float64
            ),
            "base_height_m": env.base_height[:, 0],
            "roll_deg": torch.rad2deg(roll),
            "pitch_deg": torch.rad2deg(pitch),
            "tilt_deg": torch.rad2deg(tilt),
            "base_contact": env.terminated,
            "failed": failed,
            "base_dx_m": env.root_states[:, 0] - start_xy[:, 0],
            "base_dy_m": env.root_states[:, 1] - start_xy[:, 1],
            "lin_vel_x_m_s": env.base_lin_vel[:, 0],
            "lin_vel_y_m_s": env.base_lin_vel[:, 1],
            "yaw_rate_rad_s": env.base_ang_vel[:, 2],
            "feet_in_contact": (loads > CONTACT_THRESHOLD_N).sum(dim=1),
            "max_abs_action": max_abs_action,
            "mean_thigh_rad": env.dof_pos[:, thighs].mean(dim=1),
            "mean_calf_rad": env.dof_pos[:, calves].mean(dim=1),
        }
        records.append({k: v.detach().cpu().numpy().copy() for k, v in values.items()})

    env.commands[:] = 0.0
    env.base_height_command[:] = commands[0]
    record(commands[0], no_action)
    for command in commands:
        # Pin every command before each action, so the task's periodic sampler
        # can never change what the policy observes.
        env.commands[:] = 0.0
        env.base_height_command[:] = command
        actions = runner.get_inference_actions()
        runner.set_actions(runner.actor_cfg["actions"], actions)
        env.step()
        failed |= env.terminated
        record(command, actions.abs().amax(dim=1))
    return {key: np.stack([r[key] for r in records]) for key in records[0]}


def _rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def _first_time(mask, dt):
    """Time after the command change of the first True sample, else None."""
    hits = np.flatnonzero(mask)
    return float((hits[0] + 1) * dt) if len(hits) else None


def summarize(trace, boundaries, dt, criteria):
    """Tracking metrics for one replica's 1-D trace (see run_schedule)."""
    command = trace["command_m"]
    height = trace["base_height_m"]
    failed = trace["failed"].astype(bool)
    error = height - command
    settle_steps = round(criteria["settle_window_s"] / dt)
    segments = []
    windows = []
    for j, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        # Samples produced by this segment's control steps.
        idx = np.arange(start + 1, end + 1)
        window = idx[-settle_steps:]
        windows.append(window)
        segment = {
            "start_s": start * dt,
            "end_s": end * dt,
            "target_m": float(command[idx[0]]),
            "survived": not failed[end],
            "steady_state_rmse_m": _rms(error[window]),
            "steady_state_mean_error_m": float(error[window].mean()),
            "steady_state_max_abs_error_m": float(np.abs(error[window]).max()),
            "steady_state_mean_height_m": float(height[window].mean()),
            "steady_state_peak_to_peak_m": float(np.ptp(height[window])),
            "min_height_m": float(height[idx].min()),
            "max_height_m": float(height[idx].max()),
        }
        segment["reached_target"] = bool(
            segment["survived"]
            and segment["steady_state_rmse_m"] <= criteria["success_rmse_m"]
        )
        if j > 0:
            # Sample `start` was still produced under the previous command.
            previous = float(command[start])
            step = segment["target_m"] - previous
            direction = np.sign(step)
            progress = direction * (height[idx] - previous) / abs(step)
            overshoot = max(
                0.0, float(np.max(direction * (height[idx] - segment["target_m"])))
            )
            band = criteria["settle_fraction"] * abs(step)
            outside = np.flatnonzero(np.abs(error[idx]) > band)
            if len(outside) and outside[-1] == len(idx) - 1:
                settling = None
            else:
                settling = float((outside[-1] + 2) * dt) if len(outside) else dt
            t10 = _first_time(progress >= 0.1, dt)
            t90 = _first_time(progress >= 0.9, dt)
            segment |= {
                "step_m": step,
                "overshoot_m": overshoot,
                "overshoot_percent": 100.0 * overshoot / abs(step),
                "time_to_90_percent_s": t90,
                "rise_time_10_90_s": t90 - t10 if t90 is not None else None,
                "settling_band_m": band,
                "settling_time_s": settling,
            }
        segments.append(segment)

    steady = np.concatenate(windows)
    failures = np.flatnonzero(failed)
    transitions = segments[1:]
    low = min(s["target_m"] for s in segments)
    high = max(s["target_m"] for s in segments)
    survived = not failed[-1]
    max_tilt = float(trace["tilt_deg"][1:].max())
    return {
        "overall_rmse_m": _rms(error[1:]),
        "steady_state_rmse_m": _rms(error[steady]),
        "max_abs_error_m": float(np.abs(error[1:]).max()),
        "steady_state_max_abs_error_m": float(np.abs(error[steady]).max()),
        "survived": survived,
        "first_failure_s": float(failures[0] * dt) if len(failures) else None,
        "survival_fraction": float(1.0 - failed[1:].mean()),
        "max_tilt_deg": max_tilt,
        "max_abs_roll_deg": float(np.abs(trace["roll_deg"][1:]).max()),
        "max_abs_pitch_deg": float(np.abs(trace["pitch_deg"][1:]).max()),
        "successful_transitions": sum(s["reached_target"] for s in transitions),
        "transitions": len(transitions),
        "requirements": {
            "reaches_low_target": all(
                s["reached_target"] for s in segments if s["target_m"] == low
            ),
            "reaches_high_target": all(
                s["reached_target"] for s in segments if s["target_m"] == high
            ),
            "completes_two_cycles": survived
            and all(s["reached_target"] for s in transitions),
            "stable_throughout": survived and max_tilt <= criteria["max_tilt_deg"],
        },
        "segments": segments,
    }


def write_csv(path, trace, dt):
    import pandas as pd

    samples, replicas = trace["base_height_m"].shape
    time = np.arange(samples) * dt
    frames = []
    for replica in range(replicas):
        columns = {"time_s": time, "replica": replica}
        for key, value in trace.items():
            columns[key] = value[:, replica]
            if key == "base_height_m":
                columns["error_m"] = value[:, replica] - trace["command_m"][:, replica]
        frames.append(pd.DataFrame(columns))
    pd.concat(frames).to_csv(path, index=False)


def plot(path, trace, commands, boundaries, dt, metrics, title):
    """Raw recorded samples of one replica; no filtering or resampling."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    time = np.arange(len(trace["base_height_m"])) * dt
    # Commands change at step starts; draw them exactly at those instants.
    command_time = np.arange(len(commands) + 1) * dt
    command = np.append(commands, commands[-1])
    error_cm = 100 * (trace["base_height_m"] - trace["command_m"])
    settle = round(metrics["settle_window_s"] / dt)
    failure = metrics["first_failure_s"]
    high = max(segment["target_m"] for segment in metrics["segments"])

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})
    fig, axes = plt.subplots(
        3, 1, figsize=(9.5, 8.5), sharex=True, constrained_layout=True
    )
    for ax in axes[:2]:
        for k, end in enumerate(boundaries[1:]):
            ax.axvspan(
                (end - settle) * dt,
                end * dt,
                color="0.9",
                label="Steady-state window" if k == 0 else None,
            )
    axes[0].plot(
        command_time,
        command,
        drawstyle="steps-post",
        color="black",
        linestyle="--",
        linewidth=1.2,
        label="Target height",
    )
    axes[0].plot(
        time, trace["base_height_m"], color="C0", linewidth=1.2, label="Actual height"
    )
    for segment in metrics["segments"]:
        mean = segment["steady_state_mean_height_m"]
        above = segment["target_m"] < high
        axes[0].annotate(
            f"{mean:.3f} m",
            (segment["end_s"] - metrics["settle_window_s"] / 2, mean),
            xytext=(0, 9 if above else -9),
            textcoords="offset points",
            ha="center",
            va="bottom" if above else "top",
            fontsize=8,
        )
    axes[0].set_ylabel("Base height [m]")
    axes[0].set_title(
        "Target vs. actual base height (labels: mean actual height in each "
        "steady-state window)"
    )

    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].plot(
        time[1:], error_cm[1:], color="C3", linewidth=1.0, label="Actual − target"
    )
    axes[1].set_ylabel("Tracking error [cm]")
    axes[1].set_title("Height tracking error")

    axes[2].axhline(0.0, color="black", linewidth=0.8)
    axes[2].plot(time, trace["roll_deg"], color="C1", linewidth=1.0, label="Roll")
    axes[2].plot(time, trace["pitch_deg"], color="C2", linewidth=1.0, label="Pitch")
    axes[2].plot(
        time,
        trace["tilt_deg"],
        color="C4",
        linewidth=1.0,
        linestyle=":",
        label="Tilt from vertical",
    )
    axes[2].set_ylabel("Base orientation [deg]")
    axes[2].set_title("Base orientation stability")
    axes[2].set_xlabel("Time [s]")

    for ax in axes:
        for start in boundaries[1:-1]:
            ax.axvline(start * dt, color="0.6", linewidth=0.6, linestyle=":")
        if failure is not None:
            ax.axvline(
                failure, color="red", linewidth=1.2, label="Base contact (failure)"
            )
        ax.grid(True, linewidth=0.3, alpha=0.6)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    axes[2].set_xlim(0.0, len(commands) * dt)
    axes[2].set_xticks(np.arange(0.0, len(commands) * dt + 1e-9, 2.0))
    fig.suptitle(
        f"{title}\nRMSE {100 * metrics['overall_rmse_m']:.1f} cm · steady-state RMSE "
        f"{100 * metrics['steady_state_rmse_m']:.1f} cm · max |error| "
        f"{100 * metrics['max_abs_error_m']:.1f} cm · transitions reached "
        f"{metrics['successful_transitions']}/{metrics['transitions']} · "
        + ("survived" if metrics["survived"] else f"failed at {failure:.2f} s"),
        fontsize=10,
    )
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment_name", default="go2height")
    parser.add_argument("--load_run", required=True)
    parser.add_argument("--checkpoint", type=int, default=-1)
    parser.add_argument("--original_cfg", action="store_true")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--gait_frequency", type=float, default=2.0, help="[Hz]")
    parser.add_argument(
        "--replicas",
        type=int,
        default=1,
        help="robots with evenly spaced initial gait phases; the figure shows "
        "replica 0 (phase 0)",
    )
    parser.add_argument("--settle_window", type=float, default=2.0, help="[s]")
    parser.add_argument(
        "--settle_fraction",
        type=float,
        default=0.05,
        help="settling band as a fraction of the step size",
    )
    parser.add_argument("--success_rmse", type=float, default=0.02, help="[m]")
    parser.add_argument("--max_tilt", type=float, default=20.0, help="[deg]")
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.replicas < 1 or not 0 < args.settle_window < 4.0:
        parser.error("use at least one replica and a settle window inside (0, 4) s")
    import gym.envs  # noqa: F401

    env_cfg, train_cfg = copy.deepcopy(
        task_registry.get_cfgs(
            "go2height",
            original_cfg=args.original_cfg,
            experiment_name=args.experiment_name,
            load_run=args.load_run,
        )
    )
    env_cfg.env.num_envs = args.replicas
    env_cfg.env.episode_length_s = DURATION_S + 1
    env_cfg.commands.resampling_time = DURATION_S + 1
    env_cfg.push_robots.toggle = False
    env_cfg.init_state.reset_mode = "reset_to_basic"
    apply_domain_randomization_override(env_cfg, "off")
    env_cfg.seed = args.seed
    train_cfg.runner.device = "cpu"
    train_cfg.runner.resume = False
    train_cfg.logging.enable_local_saving = False
    train_cfg.log_dir = None
    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    set_seed(args.seed)
    path = Path(
        get_load_path(
            name=args.experiment_name,
            load_run=args.load_run,
            checkpoint=args.checkpoint,
        )
    )
    # Stay out of the run directory: checkpoint selection treats any entry
    # named like "model" as a checkpoint, and run selection uses its ctime.
    output_dir = args.output_dir or (
        Path(GYM_ROOT_DIR, "logs", f"{args.experiment_name}_eval")
        / path.parent.name
        / f"{PROTOCOL}_{path.stem.replace('model_', 'checkpoint_')}"
    )
    criteria = {
        "settle_window_s": args.settle_window,
        "settle_fraction": args.settle_fraction,
        "success_rmse_m": args.success_rmse,
        "max_tilt_deg": args.max_tilt,
    }

    env = task_registry.make_env("go2height", env_cfg, "cpu", True, "mujoco")
    try:
        low, high = env.command_ranges["base_height"]
        if not all(low <= height <= high for _, height in SCHEDULE):
            raise ValueError(f"schedule leaves the trained range {[low, high]}")
        runner = task_registry.make_alg_runner(env, train_cfg)
        runner.load(path, load_optimizer=False)
        runner.switch_to_eval()
        commands, boundaries = schedule_steps(env.dt)
        phases = 2 * np.pi * np.arange(args.replicas) / args.replicas
        trace = run_schedule(env, runner, commands, args.gait_frequency, phases)
        dt = env.dt
    finally:
        env._backend.close()

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "trajectory.csv", trace, dt)
    measured = ("base_height_m", "roll_deg", "pitch_deg", "tilt_deg")
    if not all(np.isfinite(trace[key]).all() for key in measured):
        raise RuntimeError(f"Nonfinite trajectory; raw samples in {output_dir}")
    replicas = [
        summarize({k: v[:, r] for k, v in trace.items()}, boundaries, dt, criteria)
        for r in range(args.replicas)
    ]
    passed = all(all(m["requirements"].values()) for m in replicas)
    plot(
        output_dir / "height_tracking.pdf",
        {k: v[:, 0] for k, v in trace.items()},
        commands,
        boundaries,
        dt,
        replicas[0] | criteria,
        f"Go2Height base-height tracking · {path.parent.name}/{path.name}\n"
        f"MuJoCo CPU, deterministic policy, zero velocity and yaw commands, "
        f"{args.gait_frequency:g} Hz gait, no pushes or domain randomization",
    )
    report = {
        "protocol": PROTOCOL,
        "schedule": [{"start_s": t, "target_m": h} for t, h in SCHEDULE],
        "duration_s": DURATION_S,
        "control_dt_s": dt,
        "velocity_command": [0.0, 0.0, 0.0],
        "gait_frequency_hz": args.gait_frequency,
        "initial_gait_phases_rad": phases.tolist(),
        "criteria": criteria,
        "checkpoint": str(path.resolve()),
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "worktree": subprocess.check_output(["git", "status", "--short"], text=True),
        "arguments": vars(args) | {"output_dir": str(output_dir)},
        "env_config": class_to_dict(env_cfg),
        "runner_config": class_to_dict(train_cfg),
        "replicas": replicas,
        "passed": passed,
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps({"passed": passed, "output_dir": str(output_dir)}))
    if args.check and not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
