"""Compare reports from one Go2Rhythm fixed-tempo protocol side by side.

Prints one row per (amplitude, frequency, replica) with each report's amplitude
gain, mean ± SD squat-bottom asynchrony, and pass flags (S = sync pass,
F = safety pass, x = safety fail). Then it prints the number of trials passing
both gates in each cell. The formal f* needs a separate success-rate analysis.

Usage, from the repository root:
  uv run --frozen scripts/go2rhythm/compare_evals.py \
      C=logs/go2rhythm_eval/<run>/go2rhythm-fixed-tempo-v1_model_1000.json \
      Bp_adv=logs/go2rhythm_reactive_eval/<run>/..._adv13ms.json  [NAME=report ...]
"""

import json
import sys
from collections import Counter


def load(arg):
    name, path = arg.split("=", 1)
    with open(path) as f:
        report = json.load(f)
    cells = {}
    replicas = Counter()
    for row in report["results"]:
        cell = (row["amp_m"], row["freq_hz"])
        replica = row.get("replica", replicas[cell])
        key = (*cell, replica)
        if key in cells:
            raise SystemExit(f"duplicate trial {key} in {path}")
        cells[key] = row
        replicas[cell] += 1
    return name, report["protocol"], cells


def cell_text(r):
    if r is None:
        return ""
    flags = ("S" if r["sync_pass"] else "-") + ("F" if r["safety_pass"] else "x")
    gain = f"{r['gain']:4.2f}" if r["gain"] is not None else "   —"
    if r["mean_async_ms"] is None:
        return f"{gain}          —  {flags}"
    return f"{gain} {r['mean_async_ms']:+5.0f}±{r['async_sd_ms']:3.0f}ms {flags}"


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    loaded = [load(arg) for arg in sys.argv[1:]]
    protocols = {protocol for _, protocol, _ in loaded}
    if len(protocols) != 1:
        raise SystemExit("compare reports from one protocol per invocation")
    print(protocols.pop())
    reports = [(name, cells) for name, _, cells in loaded]
    keys = sorted(set().union(*[set(cells) for _, cells in reports]))
    width = 22
    print("A[cm] f[Hz]  rep " + " | ".join(f"{n:^{width}}" for n, _ in reports))
    print(
        "                 "
        + " | ".join(f"{'gain async±sd  S/F':^{width}}" for _ in reports)
    )
    for key in keys:
        amp, freq, replica = key
        trained = any(c.get(key, {}).get("trained_freq") for _, c in reports)
        row = " | ".join(
            f"{cell_text(cells.get(key)):<{width}}" for _, cells in reports
        )
        print(
            f"{100 * amp:4.0f}  {freq:5.3f}{'*' if trained else ' '} {replica:3d} {row}"
        )
    print("\n* = training tempo. Trials passing sync and safety:")
    for name, cells in reports:
        total, passed = Counter(), Counter()
        for (amp, freq, _), row in cells.items():
            total[amp, freq] += 1
            passed[amp, freq] += row["sync_pass"] and row["safety_pass"]
        for amp, freq in sorted(total):
            count = f"{passed[amp, freq]}/{total[amp, freq]}"
            print(f"  {name} {100 * amp:.0f} cm {freq:.3f} Hz  {count}")


if __name__ == "__main__":
    main()
