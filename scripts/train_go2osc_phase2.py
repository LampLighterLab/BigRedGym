"""Train straight-line Phase 2 from the selected Phase 1 checkpoint."""

import argparse
from pathlib import Path

import torch

from scripts.train import get_train_args, setup, train


def initialize_actor(runner, checkpoint):
    state = checkpoint["actor_state_dict"]
    weights = state["NN.0.weight"]
    actor = runner.alg.actor
    if weights.shape[1] != 65 or actor.num_obs != 61:
        raise ValueError("Expected 65-input Phase 1 and 61-input Phase 2 actors")
    if runner.actor_cfg["obs"][-3:] != ["phase_obs", "phase_frequency", "target_grf"]:
        raise ValueError("Unexpected Phase 2 oscillator observation order")

    # Fold the measured-force columns into the target-force columns so
    # the initial policy agrees with Phase 1 when measured equals target.
    state = dict(state)
    state["NN.0.weight"] = torch.cat(
        (weights[:, :57], weights[:, 57:61] + weights[:, 61:65]), dim=1
    )
    actor.load_state_dict(state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-checkpoint", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", default=256, type=int)
    parser.add_argument("--iterations", default=100, type=int)
    parser.add_argument("--seed", default=123, type=int)
    options = parser.parse_args()
    if not options.phase1_checkpoint.is_file():
        parser.error(f"Checkpoint not found: {options.phase1_checkpoint}")

    args = get_train_args(
        [
            "--task",
            "go2osc_phase2",
            "--backend",
            "mujoco",
            "--device",
            options.device,
            "--num_envs",
            str(options.num_envs),
            "--max_iterations",
            str(options.iterations),
            "--seed",
            str(options.seed),
            "--save_interval",
            "20",
            "--headless",
            "--disable_wandb",
        ]
    )
    checkpoint = torch.load(
        options.phase1_checkpoint, map_location="cpu", weights_only=True
    )
    cfg, runner = setup(args)
    initialize_actor(runner, checkpoint)
    print(f"Initialized Phase 2 actor from {options.phase1_checkpoint}", flush=True)
    train(cfg, runner)


if __name__ == "__main__":
    main()
