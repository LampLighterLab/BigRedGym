"""Compare an unchanged Go2Osc checkpoint with and without a trot-rate wrapper.

Example:
  uv run --frozen scripts/compare_go2osc_gait.py --load_run Dec02_03-59-30_ \
      --checkpoint 500 --num_envs 16 --steps 800 --output_dir /tmp/gait_comparison
"""

import argparse
import json
import math
from pathlib import Path

import torch

from gym.envs.go2.gait_phase_controller import GAIT_OFFSETS
from play import get_play_args, setup


def run_case(args, gait):
    play_argv = [
        "--task", "go2osc", "--device", args.device, "--num_envs", str(args.num_envs),
        "--headless", "--seed", str(args.seed), "--load_run", args.load_run,
        "--checkpoint", str(args.checkpoint),
    ]
    if args.original_cfg:
        play_argv.append("--original_cfg")
    if args.experiment_name:
        play_argv += ["--experiment_name", args.experiment_name]
    if gait:
        play_argv += ["--gait", gait, "--gait_frequency", str(args.frequency)]
    env, runner = setup(get_play_args(play_argv))
    trace = {name: [] for name in ("target", "actual", "force_target", "force_actual")}
    force_sse = 0.0
    speed_abs = 0.0
    speed_sse = 0.0
    phase_abs = 0.0
    contact_correct = 0
    diagonal_count = 0
    terminations = 0
    samples = 0
    offsets = env.phase.new_tensor(GAIT_OFFSETS["trot"])

    try:
        env.commands[:] = 0.0
        env.commands[:, 0] = args.command_x
        with torch.inference_mode():
            for step in range(args.steps):
                target = env.target_grf
                actual = env.measured_grf
                desired_contact = target > 0.05
                actual_contact = actual > 0.05
                force_sse += float((actual - target).square().sum())
                speed_error = env.base_lin_vel[:, 0] - args.command_x
                speed_abs += float(speed_error.abs().sum())
                speed_sse += float(speed_error.square().sum())
                relative_error = env.phase[:, 1:] - env.phase[:, :1] - offsets[None, 1:]
                relative_error = torch.atan2(relative_error.sin(), relative_error.cos())
                phase_abs += float(relative_error.abs().sum())
                contact_correct += int((actual_contact == desired_contact).sum())
                fl, fr, rl, rr = actual_contact.unbind(dim=1)
                diagonal_count += int(((fl & rr & ~fr & ~rl) | (fr & rl & ~fl & ~rr)).sum())
                samples += args.num_envs

                if step < args.trace_steps:
                    trace["target"].append(desired_contact[0].cpu().tolist())
                    trace["actual"].append(actual_contact[0].cpu().tolist())
                    trace["force_target"].append(target[0].cpu().tolist())
                    trace["force_actual"].append(actual[0].cpu().tolist())

                runner.set_actions(runner.actor_cfg["actions"], runner.get_inference_actions())
                env.step()
                terminations += int(env.terminated.sum())
                runner.reset_envs()
                env.commands[:] = 0.0
                env.commands[:, 0] = args.command_x

        return {
            "case": gait or "no_wrapper",
            "samples": samples,
            "trot_relative_phase_mae_deg": round(phase_abs / (samples * 3) * 180 / math.pi, 3),
            "contact_matches_phase_target": round(contact_correct / (samples * 4), 4),
            "diagonal_two_foot_contact_fraction": round(diagonal_count / samples, 4),
            "foot_force_target_rmse_body_weights": round((force_sse / (samples * 4)) ** 0.5, 4),
            "forward_speed_mae_m_s": round(speed_abs / samples, 4),
            "forward_speed_rmse_m_s": round((speed_sse / samples) ** 0.5, 4),
            "terminations": terminations,
        }, trace
    finally:
        env._backend.close()


def save_plots(results, args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    path = Path(args.output_dir)
    path.mkdir(parents=True, exist_ok=True)
    dt = 0.02  # Go2Osc control interval.
    feet = ("FL", "FR", "RL", "RR")
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for axis, (summary, trace) in zip(axes, results):
        matrix = []
        for field in ("target", "actual"):
            matrix += [[int(row[leg]) for row in trace[field]] for leg in range(4)]
        axis.imshow(matrix, aspect="auto", interpolation="nearest", origin="upper",
                    extent=(0, len(trace["target"]) * dt, 7.5, -0.5),
                    cmap=ListedColormap(["#eeeeee", "#2767a8"]), vmin=0, vmax=1)
        axis.set_yticks(range(8), [f"target {foot}" for foot in feet] + [f"actual {foot}" for foot in feet])
        axis.axhline(3.5, color="black", linewidth=1)
        axis.set_title(summary["case"])
    axes[-1].set_xlabel("Time (s), environment 0; blue = contact")
    fig.tight_layout()
    fig.savefig(path / "contact_comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(4, 2, figsize=(13, 10), sharex=True)
    for column, (summary, trace) in enumerate(results):
        time = [index * dt for index in range(len(trace["force_target"]))]
        for leg in range(4):
            axis = axes[leg, column]
            axis.plot(time, [row[leg] for row in trace["force_target"]], label="target", linewidth=1.2)
            axis.plot(time, [row[leg] for row in trace["force_actual"]], label="actual", linewidth=1.0)
            axis.set_ylabel(f"{feet[leg]} (body weights)")
            axis.grid(alpha=0.25)
        axes[0, column].set_title(summary["case"])
    axes[0, 0].legend()
    for axis in axes[-1]:
        axis.set_xlabel("Time (s), environment 0")
    fig.tight_layout()
    fig.savefig(path / "force_comparison.png", dpi=160)
    plt.close(fig)
    (path / "metrics.json").write_text(json.dumps([summary for summary, _ in results], indent=2))
    print(f"Saved comparison to {path.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load_run", required=True)
    parser.add_argument("--checkpoint", type=int, default=-1)
    parser.add_argument("--experiment_name", default=None)
    parser.add_argument("--original_cfg", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--trace_steps", type=int, default=400)
    parser.add_argument("--gait", choices=tuple(GAIT_OFFSETS), default="trot")
    parser.add_argument("--frequency", type=float, default=2.0)
    parser.add_argument("--command_x", type=float, default=0.5)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    if args.num_envs < 1 or args.steps < 1 or args.trace_steps < 1:
        parser.error("num_envs, steps and trace_steps must be positive")
    results = [run_case(args, None), run_case(args, args.gait)]
    for summary, _ in results:
        print(json.dumps(summary, indent=2))
    save_plots(results, args)


if __name__ == "__main__":
    main()
