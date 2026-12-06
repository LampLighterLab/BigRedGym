"""Launch Go2 PPO from a checkout, or as the entry point of the MoLab zipapp."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp
from zipfile import ZipFile, is_zipfile


def trainer_source(workspace):
    """Use the checkout or unpack the source bundled with this launcher."""
    entrypoint = Path(sys.argv[0]).resolve()
    if is_zipfile(entrypoint):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        checkout = workspace / f"go2-ta-{stamp}"
        checkout.mkdir(parents=True)
        with ZipFile(entrypoint) as archive:
            for name in archive.namelist():
                if name.startswith("BigRedGym/"):
                    archive.extract(name, checkout)
        return checkout / "BigRedGym"
    return Path(__file__).resolve().parents[1]


def checkpoint_from_zip(result_zip, repo):
    """Extract only the intended checkpoint, regardless of its ZIP directory."""
    with ZipFile(result_zip) as archive:
        members = [
            entry
            for entry in archive.infolist()
            if not entry.is_dir() and Path(entry.filename).name == "model_3100.pt"
        ]
        if len(members) != 1:
            raise ValueError(f"Expected one model_3100.pt in {result_zip}")
        target = Path(mkdtemp(prefix="checkpoint-", dir=repo)) / "model_3100.pt"
        with archive.open(members[0]) as source, target.open("xb") as output:
            shutil.copyfileobj(source, output)
    print(f"Loaded input archive: {result_zip}", flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument(
        "--iterations", type=int, help="Total for --schedule, additional otherwise."
    )
    parser.add_argument(
        "--schedule", action="store_true", help="Train both phases from scratch"
    )
    parser.add_argument("--switch-iteration", type=int, default=3100)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="A PPO checkpoint or a results ZIP containing model_3100.pt.",
    )
    parser.add_argument(
        "--mode",
        choices=("baseline", "catch-replay", "pitch-feedback"),
        default="pitch-feedback",
    )
    parser.add_argument(
        "--evaluate", action="store_true", help="Evaluate instead of training"
    )
    parser.add_argument("--eval-level", type=int, choices=range(6), default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--background", action="store_true", help="Return after launch")
    args = parser.parse_args()
    iterations = args.iterations
    if iterations is None:
        iterations = 6000 if args.schedule else 1000
    checkpoint = None
    if args.schedule:
        if args.checkpoint is not None or args.evaluate:
            parser.error(
                "--schedule cannot be combined with a checkpoint or evaluation"
            )
        if not 0 < args.switch_iteration < iterations:
            parser.error("Require 0 < switch iteration < final iteration")
    else:
        checkpoint = (args.checkpoint or Path("model_3100.pt")).expanduser().resolve()
        if not checkpoint.is_file():
            parser.error(f"Upload the starting checkpoint first: {checkpoint}")
    gpu = args.device.startswith("cuda:")
    num_envs = args.num_envs if args.num_envs is not None else (512 if gpu else 8)
    if args.evaluate and args.num_envs is None:
        num_envs = 32
    if num_envs < 1 or iterations < 1:
        parser.error("--num-envs and --iterations must be positive")
    if gpu:
        subprocess.run(["nvidia-smi", "-L"], check=True)

    repo = trainer_source(args.workspace.resolve())
    if checkpoint is not None and checkpoint.suffix.lower() == ".zip":
        checkpoint = checkpoint_from_zip(checkpoint, repo)
    train_script = repo / "scripts" / "train.py"
    if not train_script.is_file():
        raise FileNotFoundError(f"Missing training entry point {train_script}")
    uv = shutil.which("uv")
    if uv is None:
        uv_dir = repo / ".uv-tools"
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--target", str(uv_dir), "uv"],
            check=True,
        )
        uv = str(uv_dir / "bin" / "uv")

    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"VIRTUAL_ENV", "PYTHONHOME", "PYTHONEXECUTABLE"}
        and (not key.startswith("UV_") or key == "UV_CACHE_DIR")
    }
    env["PYTHONPATH"] = str(repo)
    subprocess.run([uv, "python", "install", "3.11"], cwd=repo, env=env, check=True)
    sync = [uv, "sync", "--python", "3.11", "--frozen", "--no-dev"]
    if gpu:
        sync += ["--extra", "gpu"]
    subprocess.run(sync, cwd=repo, env=env, check=True)

    name = "ta_continue_" + args.mode.replace("-", "_")
    command = [
        str(repo / ".venv" / "bin" / "python"),
        "-u",
        str(train_script),
        "--task",
        "go2handstand",
        "--handstand-reset-curriculum",
        "--handstand-one-shot",
        "--backend",
        "mujoco",
        "--device",
        args.device,
        "--headless",
        "--disable_wandb",
        "--num_envs",
        str(num_envs),
        "--max_iterations",
        str(iterations),
        "--save_interval",
        "100",
        "--seed",
        str(args.seed),
        "--run_name",
        name,
    ]

    if checkpoint is not None:
        command += ["--continue-from", str(checkpoint)]
    if args.mode in {"catch-replay", "pitch-feedback"}:
        command.append("--handstand-catch-replay")
    if args.mode == "pitch-feedback":
        command.append("--handstand-pitch-feedback")
    if args.evaluate:
        result = repo.parent / "standing_evaluation.csv"
        evaluator = repo / "scripts" / "evaluate_go2_continuation.py"
        command = [
            command[0],
            "-u",
            str(evaluator),
            str(checkpoint),
            "--output",
            str(result),
            "--level",
            str(args.eval_level),
            "--num-envs",
            str(num_envs),
            "--seed",
            str(args.seed),
            "--device",
            args.device,
        ]
        if args.mode == "pitch-feedback":
            command.append("--pitch-feedback")
        print(f"Evaluation CSV: {result}", flush=True)

    if args.schedule:
        command = [
            command[0],
            "-u",
            str(repo / "scripts" / "train_go2_curriculum.py"),
            "--device",
            args.device,
            "--num-envs",
            str(num_envs),
            "--seed",
            str(args.seed),
            "--switch-iteration",
            str(args.switch_iteration),
            "--iterations",
            str(iterations),
        ]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    log = repo / f"training-{stamp}.log"
    print(f"Checkpoint root: {repo / 'logs' / 'go2handstand'}", flush=True)
    with log.open("wb") as output:
        trainer = subprocess.Popen(
            command,
            cwd=repo,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=args.background,
        )
    print(f"Training PID: {trainer.pid}", flush=True)
    print(f"Training log: {log}", flush=True)
    if not args.background:
        result = trainer.wait()
        if result:
            print(log.read_text(errors="replace")[-8000:], file=sys.stderr)
        raise SystemExit(result)


if __name__ == "__main__":
    main()
