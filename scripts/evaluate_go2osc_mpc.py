"""Compare phase-rate MPC against fixed-rate playback using paired seeds.

Example:
    uv run --frozen scripts/evaluate_go2osc_mpc.py \
        --load_run RUN_NAME --checkpoint 2000 --seeds 1 2 3
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


CASES = {
    "forward": (0.7, 0.0, 0.0),
    "lateral": (0.3, 0.2, 0.0),
    "yaw": (0.3, 0.0, 0.4),
    "combined": (0.6, -0.15, -0.3),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load_run", required=True)
    parser.add_argument("--checkpoint", type=int, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--gait", choices=("free", "trot", "walk", "pace", "bound"), default="free")
    parser.add_argument("--output-dir", type=Path, default=Path("logs/go2osc/mpc_comparison"))
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    playback = Path(__file__).with_name("play_go2osc_mpc.py")
    rows = []
    for case, (forward, lateral, yaw) in CASES.items():
        for seed in args.seeds:
            for enabled in (False, True):
                mode = "mpc" if enabled else "fixed"
                result_path = output / f"{case}_seed{seed}_{mode}.json"
                command = [
                    sys.executable, str(playback),
                    "--load_run", args.load_run,
                    "--checkpoint", str(args.checkpoint),
                    "--seed", str(seed),
                    "--headless", "--no-plots",
                    "--seconds", str(args.seconds),
                    "--gait", args.gait,
                    "--target-speed", str(forward),
                    "--target-lateral", str(lateral),
                    "--target-yaw", str(yaw),
                    "--summary-json", str(result_path),
                ]
                if not enabled:
                    command.append("--no-mpc")
                print(f"{case}, seed {seed}, {mode}", flush=True)
                subprocess.run(command, check=True)
                rows.append({"case": case, **json.loads(result_path.read_text())})
    (output / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    x = np.arange(len(CASES))
    for i, label in enumerate(("Forward RMSE (m/s)", "Lateral RMSE (m/s)", "Yaw RMSE (rad/s)")):
        for enabled, shift, color in ((False, -0.18, "#9aa3ad"), (True, 0.18, "#e89435")):
            means = [
                np.mean([r["velocity_rmse"][i] for r in rows if r["case"] == case and r["mpc"] == enabled])
                for case in CASES
            ]
            axes[i].bar(x + shift, means, 0.34, color=color, label="MPC" if enabled else "Fixed")
        axes[i].set_xticks(x, CASES.keys(), rotation=25)
        axes[i].set_ylabel(label)
        axes[i].legend()
    image = output / "comparison.png"
    fig.savefig(image, dpi=160)
    plt.close(fig)
    print(f"Saved paired results: {output / 'summary.json'}")
    print(f"Saved comparison plot: {image}")


if __name__ == "__main__":
    main()
