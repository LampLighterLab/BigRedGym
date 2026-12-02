"""Evaluate Go2Osc state estimates and oscillator feedback without training.

Example:
  uv run --frozen scripts/evaluate_go2osc_estimator.py \
      --load_run RUN_NAME --checkpoint 500 --num_envs 16 --steps 400
"""

import argparse
import copy
import json
from pathlib import Path

import torch

from gym.utils.helpers import set_seed
from gym.utils.task_registry import task_registry


CONDITIONS = ("nominal", "low_friction", "pushes", "high_noise", "randomized")
FEET = ("FL", "FR", "RL", "RR")


def configure_condition(cfg, condition):
    if condition == "randomized":
        return
    cfg.domain_randomization.startup.contact_friction_range = [0.8, 0.8]
    cfg.domain_randomization.startup.link_mass_scale_range = [1.0, 1.0]
    cfg.domain_randomization.episode.scale_ranges = {}
    cfg.push_robots.toggle = False
    if condition == "low_friction":
        cfg.domain_randomization.startup.contact_friction_range = [0.4, 0.4]
    elif condition == "pushes":
        cfg.push_robots.toggle = True
        cfg.push_robots.interval_s = 2.0
        cfg.push_robots.max_push_vel_xy = 0.15
    elif condition == "high_noise":
        sensors = cfg.estimator_sensors
        for key in (
            "gyro_noise_std", "gravity_noise_std", "joint_pos_noise_std",
            "joint_vel_noise_std", "stale_frame_probability",
        ):
            setattr(sensors, key, 2.0 * getattr(sensors, key))


def evaluate(args, feedback_source, condition="randomized", capture_trace=False):
    import gym.envs  # noqa: F401

    env_cfg, train_cfg = task_registry.get_cfgs(
        "go2osc",
        original_cfg=args.original_cfg,
        experiment_name=args.experiment_name,
        load_run=args.load_run,
    )
    env_cfg, train_cfg = copy.deepcopy(env_cfg), copy.deepcopy(train_cfg)
    env_cfg.env.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.estimator_sensors.force_feedback_source = feedback_source
    configure_condition(env_cfg, condition)
    train_cfg.seed = args.seed
    train_cfg.runner.device = args.device
    train_cfg.runner.resume = True
    train_cfg.runner.checkpoint = args.checkpoint
    if args.experiment_name is not None:
        train_cfg.runner.experiment_name = args.experiment_name
    if args.load_run is not None:
        train_cfg.runner.load_run = args.load_run
    train_cfg.logging.enable_local_saving = False
    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    task_registry.set_log_dir_name(train_cfg)
    set_seed(args.seed)
    env = task_registry.make_env("go2osc", env_cfg, device=args.device)
    try:
        runner = task_registry.make_alg_runner(env, train_cfg)
        runner.switch_to_eval()
        if not hasattr(runner.alg.actor, "estimate"):
            raise ValueError("Selected checkpoint has no velocity/GRF estimator")

        actor_noise = dict(runner.actor_cfg["noise"])
        if condition == "high_noise":
            for key in ("base_ang_vel", "projected_gravity", "dof_pos_obs", "dof_vel"):
                actor_noise[key] *= 2.0

        vel_sq = torch.zeros(2, device=args.device)
        force_sq = torch.zeros(4, device=args.device)
        tp = torch.zeros(4, device=args.device)
        fp = torch.zeros(4, device=args.device)
        fn = torch.zeros(4, device=args.device)
        terminations = 0
        timeouts = 0
        samples = 0
        threshold = args.contact_threshold
        trace = {key: [] for key in (
            "time_s", "velocity_true", "velocity_est", "force_true", "force_est",
        )} if capture_trace else None
        with torch.inference_mode():
            for step in range(args.steps):
                obs = runner.get_noisy_obs(runner.actor_cfg["obs"], actor_noise)
                velocity, force = runner.alg.actor.estimate(obs)
                actual_velocity = env.base_lin_vel[:, :2]
                actual_force = env.measured_grf
                vel_sq += (velocity - actual_velocity).square().sum(dim=0)
                force_sq += (force - actual_force).square().sum(dim=0)
                predicted_contact = force > threshold
                actual_contact = actual_force > threshold
                tp += (predicted_contact & actual_contact).sum(dim=0)
                fp += (predicted_contact & ~actual_contact).sum(dim=0)
                fn += (~predicted_contact & actual_contact).sum(dim=0)
                samples += args.num_envs
                if trace is not None:
                    trace["time_s"].append(step * env.dt)
                    trace["velocity_true"].append(actual_velocity[0].cpu().tolist())
                    trace["velocity_est"].append(velocity[0].cpu().tolist())
                    trace["force_true"].append(actual_force[0].cpu().tolist())
                    trace["force_est"].append(force[0].cpu().tolist())

                actions = runner.alg.actor.act_inference(obs)
                runner.set_actions(runner.actor_cfg["actions"], actions)
                env.step()
                terminations += int(env.terminated.sum())
                timeouts += int(env.timed_out.sum())
                runner.reset_envs()

        def values(tensor):
            return [round(float(value), 4) for value in tensor.cpu()]

        summary = {
            "condition": condition,
            "feedback": feedback_source,
            "samples": samples,
            "velocity_rmse_m_s_xy": values((vel_sq / samples).sqrt()),
            "foot_force_rmse_body_weights_fl_fr_rl_rr": values((force_sq / samples).sqrt()),
            "contact_threshold_body_weights": threshold,
            "contact_precision_fl_fr_rl_rr": values(tp / (tp + fp).clamp_min(1)),
            "contact_recall_fl_fr_rl_rr": values(tp / (tp + fn).clamp_min(1)),
            "terminations": terminations,
            "timeouts": timeouts,
        }
        return summary, trace
    finally:
        env._backend.close()


def save_plots(records, plot_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    for summary, trace in records:
        if trace is None:
            continue
        tag = f"{summary['condition']}_{summary['feedback']}"
        t = trace["time_s"]
        for quantity, names, unit, filename in (
            ("velocity", ("forward", "lateral"), "m/s", "velocity"),
            ("force", FEET, "body weights", "foot_force"),
        ):
            fig, axes = plt.subplots(len(names), 1, figsize=(11, 2.4 * len(names)), sharex=True)
            for index, (axis, name) in enumerate(zip(axes, names)):
                axis.plot(t, [row[index] for row in trace[f"{quantity}_true"]], label="simulator truth", linewidth=1.2)
                axis.plot(t, [row[index] for row in trace[f"{quantity}_est"]], label="estimate", linewidth=1.0, alpha=0.85)
                axis.set_ylabel(f"{name} ({unit})")
                axis.grid(alpha=0.25)
                if quantity == "force":
                    axis.axhline(summary["contact_threshold_body_weights"], color="gray", linestyle=":", linewidth=0.8)
                if summary["condition"] == "pushes":
                    for push_time in range(2, int(t[-1]) + 1, 2):
                        axis.axvline(push_time, color="orange", alpha=0.25)
            axes[0].legend(loc="upper right")
            axes[-1].set_xlabel("Time (s), environment 0")
            fig.suptitle(f"{quantity.title()} estimate: {tag}")
            fig.tight_layout()
            fig.savefig(plot_dir / f"{tag}_{filename}.png", dpi=160)
            plt.close(fig)

    estimated = [summary for summary, _ in records if summary["feedback"] == "estimated"]
    if len(estimated) > 1:
        labels = [row["condition"] for row in estimated]
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes[0, 0].bar(labels, [sum(x * x for x in row["velocity_rmse_m_s_xy"]) ** 0.5 for row in estimated])
        axes[0, 0].set_ylabel("Planar velocity RMSE (m/s)")
        axes[0, 1].bar(labels, [sum(x * x for x in row["foot_force_rmse_body_weights_fl_fr_rl_rr"]) ** 0.5 / 2 for row in estimated])
        axes[0, 1].set_ylabel("Force RMSE (body weights, across feet)")
        axes[1, 0].bar(labels, [sum(row["contact_recall_fl_fr_rl_rr"]) / 4 for row in estimated])
        axes[1, 0].set_ylabel("Mean contact recall")
        axes[1, 0].set_ylim(0, 1)
        axes[1, 1].bar(labels, [row["terminations"] for row in estimated])
        axes[1, 1].set_ylabel("Terminations")
        for axis in axes.flat:
            axis.tick_params(axis="x", labelrotation=25)
            axis.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(plot_dir / "condition_summary.png", dpi=160)
        plt.close(fig)
    (plot_dir / "summary.json").write_text(json.dumps([row for row, _ in records], indent=2))
    print(f"Saved plots and summary to {plot_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment_name", default=None)
    parser.add_argument("--load_run", required=True)
    parser.add_argument("--checkpoint", type=int, default=-1)
    parser.add_argument("--original_cfg", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--contact_threshold", type=float, default=0.05)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=["randomized"])
    parser.add_argument("--feedback", choices=("estimated", "measured", "both"), default="both")
    parser.add_argument("--plot_dir", default=None, help="Save comparison and time-series PNGs here")
    args = parser.parse_args()
    if args.num_envs < 1 or args.steps < 1 or args.contact_threshold < 0:
        parser.error("num_envs and steps must be positive; threshold must be nonnegative")
    records = []
    feedback_modes = ("estimated", "measured") if args.feedback == "both" else (args.feedback,)
    for condition in args.conditions:
        for feedback in feedback_modes:
            result = evaluate(args, feedback, condition, capture_trace=args.plot_dir is not None)
            records.append(result)
            print(json.dumps(result[0], indent=2))
    if args.plot_dir is not None:
        save_plots(records, args.plot_dir)
    if "measured" in feedback_modes:
        print("Measured feedback is a simulator-only diagnostic, not a deployable input.")


if __name__ == "__main__":
    main()
