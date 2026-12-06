"""Evaluate one PPO checkpoint from standing starts without replay or promotion."""

import argparse
import csv
from pathlib import Path

import torch

from scripts.train import get_train_args, setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--level", type=int, choices=range(6), default=0)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pitch-feedback", action="store_true")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")
    train_args = get_train_args(
        [
            "--task",
            "go2handstand",
            "--handstand-reset-curriculum",
            "--handstand-one-shot",
            "--headless",
            "--disable_wandb",
            "--device",
            args.device,
            "--num_envs",
            str(args.num_envs),
            "--seed",
            str(args.seed),
            "--run_name",
            "standing_evaluation",
        ]
    )
    train_args.handstand_pitch_feedback = args.pitch_feedback
    _, runner = setup(train_args)
    runner.load(str(args.checkpoint), load_optimizer=False)
    runner.switch_to_eval()
    env = runner.env

    with torch.inference_mode():
        env.curriculum_level = args.level
        active = torch.ones(args.num_envs, device=env.device, dtype=torch.bool)
        env._reset_idx(active)
        best_hold = torch.zeros_like(env._best_hold)
        initial_friction = env._backend.contact_friction.cpu().tolist()
        end_time = torch.zeros_like(best_hold)
        for _ in range(int(env.max_episode_length)):
            runner.set_actions(
                runner.actor_cfg["actions"],
                runner.get_inference_actions(),
                runner.actor_cfg["disable_actions"],
            )
            env.step()
            best_hold = torch.where(active, env._best_hold, best_hold)
            end_time += active * env.dt
            active &= ~(env.terminated | env.timed_out)
            if not active.any():
                break

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "iteration",
                "level",
                "seed",
                "env_id",
                "friction",
                "best_hold_s",
                "duration_s",
                "passed_0_5_s",
                "passed_5_s",
            ]
        )
        for idx, (hold, friction, duration) in enumerate(
            zip(best_hold.tolist(), initial_friction, end_time.tolist())
        ):
            writer.writerow(
                [
                    runner.it,
                    args.level,
                    args.seed,
                    idx,
                    friction,
                    hold,
                    duration,
                    hold >= 0.5 - 1e-5,
                    hold >= 5 - 1e-5,
                ]
            )
    for threshold in (0.5, 5.0):
        passes = int((best_hold >= threshold - 1e-5).sum())
        print(f"{threshold:g} s hold: {passes}/{args.num_envs}")
    print(f"Mean best hold: {best_hold.mean().item():.3f} s")
    print(f"Evaluation CSV: {args.output}")


if __name__ == "__main__":
    main()
