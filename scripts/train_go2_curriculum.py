"""Run a fresh Go2 PPO curriculum and enable catch assistance at a fixed update."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shlex
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--switch-iteration", type=int, default=3100)
    parser.add_argument("--iterations", type=int, default=6000)
    args = parser.parse_args()
    switch = args.switch_iteration
    final = args.iterations
    if not 0 < switch < final or args.num_envs < 1:
        parser.error(
            "Require 0 < switch iteration < final iteration and positive num-envs."
        )

    repo = Path(__file__).resolve().parents[1]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    kick_name = f"scheduled_{stamp}_kick"
    capture_name = f"scheduled_{stamp}_capture"
    log_root = repo / "logs" / "go2handstand"
    base = [
        sys.executable,
        "-u",
        str(repo / "scripts" / "train.py"),
        "--task",
        "go2handstand",
        "--handstand-reset-curriculum",
        "--handstand-one-shot",
        "--backend",
        "mujoco",
        "--device",
        args.device,
        "--num_envs",
        str(args.num_envs),
        "--seed",
        str(args.seed),
        "--headless",
        "--save_interval",
        "100",
        "--disable_wandb",
    ]

    print(f"[schedule] Phase 1: fresh PPO, iterations 1–{switch}", flush=True)
    subprocess.run(
        base + ["--run_name", kick_name, "--max_iterations", str(switch)],
        cwd=repo,
        check=True,
    )
    checkpoints = list(log_root.glob(f"*_{kick_name}/model_{switch}.pt"))
    if len(checkpoints) != 1:
        raise RuntimeError(
            f"Expected one final phase 1 checkpoint, found {checkpoints}"
        )
    checkpoint = checkpoints[0]
    print(f"[schedule] Switch checkpoint: {checkpoint}", flush=True)
    print(
        f"[schedule] Phase 2: catch replay and pitch feedback, "
        f"iterations {switch + 1}–{final}",
        flush=True,
    )
    subprocess.run(
        base
        + [
            "--run_name",
            capture_name,
            "--max_iterations",
            str(final - switch),
            "--continue-from",
            str(checkpoint),
            "--handstand-catch-replay",
            "--handstand-pitch-feedback",
        ],
        cwd=repo,
        check=True,
    )
    checkpoints = list(log_root.glob(f"*_{capture_name}/model_{final}.pt"))
    if len(checkpoints) != 1:
        raise RuntimeError(
            f"Expected one final phase 2 checkpoint, found {checkpoints}"
        )
    final_checkpoint = checkpoints[0]
    print(f"[schedule] Finished: {final_checkpoint}", flush=True)
    video = final_checkpoint.with_suffix(".gif")
    render = [
        sys.executable,
        "-u",
        str(repo / "scripts" / "render_go2_handstand.py"),
        str(final_checkpoint),
        "--output",
        str(video),
        "--seed",
        str(args.seed),
    ]
    result = subprocess.run(render, cwd=repo, check=False)
    if result.returncode:
        print(
            "[schedule] MuJoCo render failed. Checkpoints are saved. "
            "Retry the render command on a MuJoCo-capable desktop:",
            flush=True,
        )
        print(shlex.join(render), flush=True)


if __name__ == "__main__":
    main()
