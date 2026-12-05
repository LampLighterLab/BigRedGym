"""Plot each telemetry stream from a Go2 deployment log ZIP."""

import argparse
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd


STREAMS = ("lowstate.csv", "sportmodestate.csv", "control.csv", "events.csv")
CHANNELS_PER_PAGE = 12
MATLAB_BLUE = "#0072BD"


def plot_message(pdf, title, message):
    figure = plt.figure(figsize=(11, 8.5))
    figure.suptitle(title)
    figure.text(0.5, 0.5, message, ha="center")
    pdf.savefig(figure)
    plt.close(figure)


def plot_channels(pdf, title, data, origin):
    numeric = data.select_dtypes(include="number").drop(columns="t")
    # These are transport metadata. Plot their useful elapsed differences.
    if {"stamp_sec", "stamp_nanosec"}.issubset(numeric):
        seconds = numeric.pop("stamp_sec")
        nanos = numeric.pop("stamp_nanosec")
        numeric["message_elapsed_s"] = (
            seconds - seconds.iloc[0] + (nanos - nanos.iloc[0]) * 1e-9
        )
    if "crc" in numeric:
        numeric = numeric.drop(columns="crc")
    time = data.t - origin
    states = data.state.astype("category")
    state_changes = states.ne(states.shift())
    states_seen = states[state_changes]
    figure, axis = plt.subplots(figsize=(11, 3))
    axis.step(
        time[state_changes], states_seen.cat.codes, where="post", color=MATLAB_BLUE
    )
    axis.set_yticks(range(len(states.cat.categories)), states.cat.categories)
    axis.set(xlabel="Time from first packet (s)", title=f"{title} | State")
    figure.tight_layout()
    pdf.savefig(figure)
    plt.close(figure)

    for start in range(0, len(numeric.columns), CHANNELS_PER_PAGE):
        columns = numeric.columns[start : start + CHANNELS_PER_PAGE]
        figure, axes = plt.subplots(4, 3, figsize=(13, 9), sharex=True)
        figure.suptitle(title)
        for axis, name in zip(axes.flat, columns):
            # Keep every sample while limiting PDF size for full-rate telemetry.
            axis.plot(time, numeric[name], color=MATLAB_BLUE, lw=0.7, rasterized=True)
            axis.set_title(name, fontsize=9)
            axis.grid(alpha=0.2)
            axis.set_xlabel("Time (s)")
            axis.label_outer()
        for axis in axes.flat[len(columns) :]:
            axis.axis("off")
        figure.tight_layout()
        pdf.savefig(figure, dpi=130)
        plt.close(figure)


def plot_events(pdf, title, events, origin):
    figure, axis = plt.subplots(figsize=(12, 5))
    labels = list(dict.fromkeys(events.event))
    y = events.event.map(dict(zip(labels, range(len(labels)))))
    axis.scatter(events.t - origin, y, color=MATLAB_BLUE)
    axis.set_yticks(np.arange(len(labels)), labels)
    axis.set(title=title, xlabel="Time from first packet (s)")
    axis.grid(axis="x", alpha=0.2)
    figure.tight_layout()
    pdf.savefig(figure)
    plt.close(figure)


def plot_archive(path, output):
    with ZipFile(path) as archive:
        members = {PurePosixPath(name).name: name for name in archive.namelist()}
        streams = {}
        for name in STREAMS:
            if name in members:
                with archive.open(members[name]) as handle:
                    streams[name] = pd.read_csv(handle)
        origin = min(
            (data.t.min() for data in streams.values() if not data.empty), default=0
        )
        with PdfPages(output) as pdf:
            for name in STREAMS:
                title = f"{path.stem} | {name}"
                if name not in streams:
                    plot_message(pdf, title, "Log stream missing from archive.")
                elif streams[name].empty:
                    plot_message(pdf, title, "No rows recorded.")
                elif name == "events.csv":
                    plot_events(pdf, title, streams[name], origin)
                else:
                    plot_channels(pdf, title, streams[name], origin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for archive in args.archives:
        output = args.output_dir / f"{archive.stem}-telemetry.pdf"
        plot_archive(archive, output)
        print(output)


if __name__ == "__main__":
    main()
