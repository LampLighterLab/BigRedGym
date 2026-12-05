"""Run resumable, matched batches for proposal v13 with local checkpoints."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts.go2rhythm.calibrate_advance import PROPOSAL_TRAINING_TEMPOS as TRAIN

INTERPOLATION = (0.625, 0.875, 1.25, 1.75)
EXTRAPOLATION = (0.4, 2.25, 2.5)
CORE = tuple(sorted(TRAIN + INTERPOLATION + EXTRAPOLATION))
FINE = tuple(f / 100 for f in range(205, 326, 5) if f / 100 not in CORE)
HARDWARE = (0.75, 1.0, 1.25)
DEFAULT_DIR = Path("logs/go2rhythm_eval/proposal_v13")
V6_REPORT_NAMES = {
    "A": "IKPD",
    "Bprime": "Bprime",
    "Bprime_adv": "Bprime_adv13ms",
    "C": "C",
}
DEFAULT_ARMS = {
    "A": {
        "controller": "ik-pd",
        "task": "go2rhythm",
        "load_run": "Nov23_15-32-46_stance_v6",
    },
    "B0": {
        "task": "go2height",
        "load_run": "Oct16_18-01-11_height_v1",
        "checkpoint": 500,
    },
    "B0_adv": {
        "task": "go2height",
        "load_run": "Oct16_18-01-11_height_v1",
        "checkpoint": 500,
        "advance_s": 0.131,
    },
    "Bprime": {
        "task": "go2rhythm_reactive",
        "load_run": "Nov23_15-52-59_stance_v6",
        "checkpoint": 1000,
    },
    "Bprime_adv": {
        "task": "go2rhythm_reactive",
        "load_run": "Nov23_15-52-59_stance_v6",
        "checkpoint": 1000,
        "advance_s": 0.013,
    },
    "C": {
        "task": "go2rhythm",
        "load_run": "Nov23_15-32-46_stance_v6",
        "checkpoint": 1000,
    },
}


def comma(values):
    return ",".join(map(str, values))


def plans(args, arms, reused_arms, reuse_calibration):
    """Yield (arm, panel, frequencies, amplitude, DR, seed, replicas)."""
    profile = args.profile
    if profile == "nominal":
        for arm in arms:
            n = 2 if arms[arm]["task"] == "go2height" else 1
            if arm not in reused_arms:
                core4 = (
                    tuple(f for f in CORE if f not in TRAIN)
                    if reuse_calibration and arm in {"B0", "B0_adv"}
                    else CORE
                )
                for amp, grid in ((0.02, CORE), (0.04, core4), (0.06, CORE)):
                    yield arm, "core", grid, amp, False, 123, n
                if arm == "B0_adv" and reuse_calibration:
                    yield arm, "calibration_pair", TRAIN, 0.04, False, 123, n
            yield arm, "fine", FINE, 0.02, False, 123, n
            yield arm, "gate", HARDWARE, 0.03, False, 123, n
            yield (
                arm,
                "wide",
                (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0),
                0.07,
                False,
                123,
                n,
            )
    elif profile == "video":
        for arm in arms:
            yield arm, "video", (0.875,), 0.04, False, 123, 1
            yield arm, "video", (2.25,), 0.04, False, 123, 1
    else:
        if profile == "dr-core":
            panels = (("core", CORE, amp) for amp in (0.04, 0.02, 0.06))
        elif profile == "dr-fine":
            panels = (("fine", args.freqs or FINE, 0.02),)
        else:
            # The 2 cm readiness frequencies are already in the core sweep.
            panels = (("gate", HARDWARE, 0.03),)
        for tag, grid, amp in panels:
            # Interleave all arms at each shard, keeping every pair's RNG inputs equal.
            for shard, arm in itertools.product(range(args.rounds), arms):
                for offset in range(0, len(grid), 6):
                    freqs = grid[offset : offset + 6]
                    yield (
                        arm,
                        tag,
                        freqs,
                        amp,
                        True,
                        args.seed_start + shard,
                        args.replicas,
                    )


def run(job, arms, folder, redo):
    arm, tag, freqs, amp, dr, seed, replicas = job
    regime = "dr" if dr else "nominal"
    stem = f"{arm}_{regime}_{tag}_a{amp:.02f}_f{freqs[0]:g}_s{seed}_n{replicas}"
    parent = folder / regime / arm
    parent.mkdir(parents=True, exist_ok=True)
    output = parent / f"{stem}.json"
    trace = parent / f"{stem}.npz"
    completed = [parent / f"{stem}.{v}.json" for v in ("v1", "v2")]
    args = [
        sys.executable,
        "-m",
        "scripts.evaluate_go2rhythm",
        "--protocol",
        "both",
        "--output",
        str(output),
    ]
    if not redo and trace.exists():
        if all(path.exists() for path in completed):
            report = json.loads(completed[-1].read_text(encoding="utf-8"))
            expected = arms[arm] | {"freqs": comma(freqs), "dr": dr}
            if any(report["arguments"].get(k) != v for k, v in expected.items()):
                raise ValueError(
                    f"Different inputs in {completed[-1]}. Use a new output folder."
                )
            return
        args += ["--rescore", str(trace)]
    else:
        for flag, value in arms[arm].items():
            args += [f"--{flag}", str(value)]
        args += [
            "--freqs",
            comma(freqs),
            "--amps",
            str(amp),
            "--seed",
            str(seed),
            "--replicas",
            str(replicas),
            "--trace",
            str(trace),
        ]
        if dr:
            args += ["--dr"]
        if tag == "video":
            args += ["--record-pose"]
    env = dict(
        os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    log = parent / f"{stem}.log"
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(args, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{stem} failed. See {log}")
    print(stem, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "profile", choices=("nominal", "dr-core", "dr-fine", "dr-gate", "video")
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_DIR)
    parser.add_argument(
        "--arms", type=Path, help="JSON mapping labels to evaluator arguments"
    )
    parser.add_argument(
        "--only", nargs="+", help="controller labels in execution order"
    )
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument(
        "--replicas", type=int, default=10, help="DR replicas per shard"
    )
    parser.add_argument(
        "--seed-start", type=int, default=5100, help="first DR batch seed"
    )
    parser.add_argument(
        "--freqs",
        nargs="+",
        type=float,
        help="subset of the extra 2 cm frequencies for dr-fine",
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--redo", action="store_true")
    args = parser.parse_args()
    if args.freqs:
        if args.profile != "dr-fine" or set(args.freqs) - set(FINE):
            parser.error(
                "--freqs selects extra 2 cm frequencies in the dr-fine profile"
            )
        args.freqs = tuple(sorted(set(args.freqs)))
    arms = (
        json.loads(args.arms.read_text(encoding="utf-8")) if args.arms else DEFAULT_ARMS
    )
    if args.only:
        arms = {arm: arms[arm] for arm in args.only}
    reuse_calibration = False
    reused_arms = set()
    if args.arms is None:
        versions = ("v1", "v2")
        reuse_calibration = all(
            (args.out / f"calibration_B0.{v}.json").exists() for v in versions
        )
        prior = args.out.parent / "stance_v6_matched"
        reused_arms = {
            arm
            for arm, stem in V6_REPORT_NAMES.items()
            if all((prior / f"{stem}_nominal.{v}.json").exists() for v in versions)
        }
    jobs = list(plans(args, arms, reused_arms, reuse_calibration))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run, job, arms, args.out, args.redo) for job in jobs]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
