"""Constant time advance for the reactive policy B' from its un-advanced report.

Averages the squat-bottom asynchrony over the training tempos at one amplitude
(default 4 cm), so held-out tempos stay unseen by the calibration. Feed the
result to evaluate_go2rhythm.py --advance_s.

Usage, from the repository root:
  uv run --frozen scripts/go2rhythm/calibrate_advance.py \
      logs/go2rhythm_reactive_eval/<run>/go2rhythm-fixed-tempo-v1_model_1000.json \
      [AMP_M]
"""

import argparse
import json
from pathlib import Path


PROPOSAL_TRAINING_TEMPOS = (0.5, 0.75, 1.0, 1.5, 2.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("report", type=Path)
    parser.add_argument("amplitude_m", type=float, nargs="?", default=0.04)
    parser.add_argument(
        "--proposal-tempos",
        action="store_true",
        help="use v13 training tempos for controllers such as frozen B0",
    )
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    rows = [
        r
        for r in report["results"]
        if abs(r["amp_m"] - args.amplitude_m) < 1e-6
        and (
            r["freq_hz"] in PROPOSAL_TRAINING_TEMPOS
            if args.proposal_tempos
            else r["trained_freq"]
        )
    ]
    if not rows or any(r["mean_async_ms"] is None for r in rows):
        parser.error("calibration requires valid timing in the selected cells")
    if args.proposal_tempos and {r["freq_hz"] for r in rows} != set(
        PROPOSAL_TRAINING_TEMPOS
    ):
        parser.error("proposal calibration requires all five training tempos")
    for r in rows:
        print(
            f"f={r['freq_hz']:.3f} Hz  async {r['mean_async_ms']:+.1f} ms  "
            f"fit lag {r['lag_ms']:+.1f} ms"
        )
    advance = sum(r["mean_async_ms"] for r in rows) / len(rows)
    print(f"advance = {advance:.1f} ms -> --advance_s {round(advance) / 1000:.3f}")


if __name__ == "__main__":
    main()
