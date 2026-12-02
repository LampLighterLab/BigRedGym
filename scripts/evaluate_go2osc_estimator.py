"""Evaluate Go2Osc state estimates and oscillator feedback without training.

Example:
  uv run --frozen scripts/evaluate_go2osc_estimator.py \
      --load_run RUN_NAME --checkpoint 500 --num_envs 16 --steps 400
"""

import argparse
import json

import torch

from gym.utils.helpers import set_seed
from gym.utils.task_registry import task_registry


def evaluate(args, feedback_source):
    import gym.envs  # noqa: F401

    env_cfg, train_cfg = task_registry.get_cfgs(
        "go2osc",
        original_cfg=args.original_cfg,
        experiment_name=args.experiment_name,
        load_run=args.load_run,
    )
    env_cfg.env.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.estimator_sensors.force_feedback_source = feedback_source
    # Keep the training sensor noise, pushes, command changes and DR enabled.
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

        vel_sq = torch.zeros(2, device=args.device)
        force_sq = torch.zeros(4, device=args.device)
        tp = torch.zeros(4, device=args.device)
        fp = torch.zeros(4, device=args.device)
        fn = torch.zeros(4, device=args.device)
        terminations = 0
        timeouts = 0
        samples = 0
        threshold = args.contact_threshold
        with torch.inference_mode():
            for _ in range(args.steps):
                obs = runner.get_obs(runner.actor_cfg["obs"])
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

                actions = runner.alg.actor.act_inference(obs)
                runner.set_actions(runner.actor_cfg["actions"], actions)
                env.step()
                terminations += int(env.terminated.sum())
                timeouts += int(env.timed_out.sum())
                runner.reset_envs()

        def values(tensor):
            return [round(float(value), 4) for value in tensor.cpu()]

        return {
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
    finally:
        env._backend.close()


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
    args = parser.parse_args()
    if args.num_envs < 1 or args.steps < 1 or args.contact_threshold < 0:
        parser.error("num_envs and steps must be positive; threshold must be nonnegative")
    for feedback in ("estimated", "measured"):
        print(json.dumps(evaluate(args, feedback), indent=2))
    print("Measured feedback is a simulator-only diagnostic, not a deployable input.")


if __name__ == "__main__":
    main()
