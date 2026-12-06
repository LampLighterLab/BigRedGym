"""Make a vertically stacked comparison from synchronized clips or rollout poses."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from scripts.go2rhythm import media_common as mc

import numpy as np
from PIL import Image, ImageDraw

from scripts.evaluate_go2rhythm import CENTER, CONTACT_N, STAND_S, schedule
from scripts.go2rhythm.evaluate_events import Scenario
from scripts.go2rhythm.render_metronome_demo import click_track
from scripts.go2rhythm.run_proposal import DEFAULT_ARMS

ARM_LABELS = dict(
    zip(
        DEFAULT_ARMS,
        (
            "A · IK/PD",
            "B0 · Go2Height",
            "B0 + advance",
            "B′ · reactive PPO",
            "B′ + advance",
            "C · phase PPO",
        ),
    )
)
W, TOP, ROW = 900, 62, 170
CAMERA = (286, 158)
PLOT_START, PLOT_END = 300, 645
INK, TARGET, TRACE = "#eff4fa", "#eaa864", "#71d9e3"
FONT = mc.font(15)
SMALL = mc.font(13)
BOLD = mc.font(19, True)
TITLE = mc.font(23, True)


def load(path, replica, show_grf=False):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        arrays = {k: data[k] for k in ("h", "feet", "tilt", "fz", "qpos")}
        if show_grf:
            if "foot_grf_world_n" not in data:
                raise ValueError(f"{path} has no per-foot GRF")
            arrays["foot_fz"] = data["foot_grf_world_n"][:, :, :, 2]
    if "scenario" in meta:
        i = replica
        row = meta["results"][i]
        args = meta["arguments"]
        amp = meta["amp_m"]
        hz = 1.0
        dt = meta["dt"]
        event, kind = row["event_s"], meta["scenario"]
        ref = Scenario(
            kind, amp, len(meta["results"]), args["seed"], dt, meta["announced"]
        )
        commands = [ref.reference(t) for t in dt * (np.arange(len(arrays["h"])) + 1)]
        phase, _, rx_amp = np.asarray(commands).T
        beats = meta["beats_s"]
    else:
        i = replica
        if len({tuple(cell) for cell in meta["cells"]}) != 1:
            raise ValueError(
                "each fixed-tempo clip needs a single frequency/amplitude cell"
            )
        hz, amp = meta["cells"][i]
        dt, args = meta["dt"], meta["arguments"]
        path_v2 = path.with_suffix(".v2.json")
        row = json.loads(path_v2.read_text(encoding="utf-8"))["results"][i]
        event = None
        kind = "fixed"
        phase, rx_amp = schedule(
            dt * (np.arange(len(arrays["h"])) + 1), hz, amp, STAND_S
        )
        beats = np.arange(STAND_S, len(phase) * dt + 1e-8, 1 / hz).tolist()
    condition = meta.get("trial_conditions", meta.get("conditions"))
    conditions = condition["batch"]
    selected = {
        name: values[i] if values and len(values) > 1 else values
        for name, values in conditions.items()
    }
    if "b0_gait" in condition:
        selected["gait_phase_rad"] = condition["b0_gait"]["phase_rad"][i]
    elif "b0_gait_phase_rad" in condition:
        selected["gait_phase_rad"] = condition["b0_gait_phase_rad"][i]
    return {
        "file": str(path),
        "row": row,
        "args": args,
        "dt": dt,
        "event": event,
        "push": row.get("push_delta_xy_m_s"),
        "kind": kind,
        "hz": hz,
        "amp": amp,
        "beats": beats,
        "conditions": selected,
        "foot_names": condition.get("foot_names"),
        "ref": CENTER - rx_amp * np.cos(phase),
        **{k: v[:, i] for k, v in arrays.items()},
    }


def verify(rows):
    first = rows[0]
    draw_groups = {}
    for row in rows:
        for key in ("dt", "event", "push", "kind", "hz", "amp", "beats"):
            if row[key] != first[key]:
                raise ValueError(f"comparison condition {key} differs: {row['file']}")
        for key in ("seed", "dr"):
            if row["args"][key] != first["args"][key]:
                raise ValueError(f"comparison setting {key} differs: {row['file']}")
        if len(row["h"]) != len(first["h"]):
            raise ValueError("comparison traces have different lengths")
        group = "legacy" if row["args"]["task"] == "go2height" else "stance"
        if group in draw_groups and row["conditions"] != draw_groups[group]:
            raise ValueError(f"physics or reset draws differ: {row['file']}")
        draw_groups[group] = row["conditions"]


def draw_trace(draw, row, j, t, y0):
    dt = row["dt"]
    start, end = t - 2.0, t + 1.0
    lo = max(0, round(start / dt) - 1)
    hi = min(len(row["h"]), round(end / dt))
    plot_y0, plot_y1 = y0 + 44, y0 + 147
    low, high = CENTER - 0.09, CENTER + 0.09

    def x(seconds):
        return PLOT_START + (PLOT_END - PLOT_START) * (seconds - start) / (end - start)

    for beat in row["beats"]:
        if start <= beat <= end:
            draw.line((x(beat), plot_y0, x(beat), plot_y1), fill="#43536a")
    for key, color in (("ref", TARGET), ("h", TRACE)):
        count = hi if key == "ref" else j + 1
        coords = []
        for k in range(lo, count):
            value = np.clip(row[key][k], low, high)
            y = plot_y1 - (plot_y1 - plot_y0) * (value - low) / (high - low)
            coords.append((x((k + 1) * dt), y))
        if len(coords) > 1:
            draw.line(coords, fill=color, width=2)
    draw.line((x(t), plot_y0, x(t), plot_y1), fill=INK)
    draw.line((PLOT_START, plot_y1, PLOT_END, plot_y1), fill="#43536a")
    draw.text((PLOT_START, plot_y1 + 3), "Base height", fill=TRACE, font=SMALL)
    draw.text((PLOT_START + 100, plot_y1 + 3), "Target", fill=TARGET, font=SMALL)
    draw.text((PLOT_START + 166, plot_y1 + 3), "Beat grid", fill="#a8b9ca", font=SMALL)


def draw_metrics(draw, row, j, y0):
    m = row["row"]
    metric = {"fixed": "sync_pass", "stop": "settled_within_2cm"}.get(
        row["kind"], "relock_within_two"
    )
    status = m["safety_pass"] and m[metric]
    color = "#a6e2a5" if status else "#ffad9d"
    safety = "Safe" if m["safety_pass"] else "Safety fail"
    if row["kind"] == "fixed":
        timing = m["mean_async_ms"]
        timing = (
            f"{timing:+.0f} ± {m['async_sd_ms']:.0f} ms"
            if timing is not None
            else "Timing N/A"
        )
        lines = [
            f"Gain {m['gain']:.2f}   ·   {timing}",
            f"{'Sync' if m['sync_pass'] else 'Sync fail'}   ·   {safety}",
        ]
    elif row["kind"] == "stop":
        error = 100 * m["final_second_peak_height_error_m"]
        lines = [f"Final height error {error:.1f} cm", safety]
    else:
        cycles = m["relock_cycles"]
        lines = [
            f"Re-lock {cycles:.2f} cycles"
            if cycles is not None
            else "Re-lock unavailable",
            safety,
        ]
    lines += [
        f"Tilt {row['tilt'][j]:.1f}°   ·   {row['feet'][j]} feet loaded",
        f"Load {row['fz'][j]:.2f}×  ·  min {m['min_foot_force_over_weight']:.2f}× BW",
    ]
    for k, line in enumerate(lines):
        draw.text(
            (658, y0 + 47 + 24 * k), line, font=FONT, fill=color if k == 1 else INK
        )


def draw_foot_loads(draw, row, j, y0, scale):
    for k, name in enumerate(("FL_foot", "FR_foot", "RL_foot", "RR_foot")):
        value = float(row["foot_fz"][j, row["foot_names"].index(name)])
        y = y0 + 50 + k * 24
        highlight = name == "RL_foot"
        color = TARGET if highlight else TRACE
        draw.text((659, y - 7), name[:2], fill=color, font=BOLD if highlight else FONT)
        draw.rectangle((692, y, 804, y + 7), fill="#43536a")
        width = round(112 * max(0, value) / scale)
        if width:
            draw.rectangle((692, y, 692 + width, y + 7), fill=color)
        draw.text(
            (814, y - 7),
            f"{max(0, value):5.1f} N",
            fill=color if value > CONTACT_N or highlight else "#a8b9ca",
            font=SMALL,
        )


def render(arms, rows, out, ffmpeg, show_grf=False):
    verify(rows)
    first = rows[0]
    fps = 25
    count = round(len(first["h"]) * first["dt"] * fps)
    event_name = {
        "up": "1.0 → 1.2 Hz",
        "down": "1.0 → 0.8 Hz",
        "push": "1 Hz · horizontal push",
        "stop": "1 Hz · 2 s ramp to stand",
    }
    kind = first["kind"]
    mode = "Dynamics randomized" if first["args"]["dr"] else "Nominal dynamics"
    title = f"{first['hz']:g} Hz" if kind == "fixed" else event_name[kind]
    header = f"{title}   ·   {100 * first['amp']:g} cm   ·   {mode}"
    scale = max(float(row["foot_fz"].max()) for row in rows) if show_grf else 1.0
    if show_grf:
        scale = max(25.0, 25 * np.ceil(scale / 25))
    height = TOP + len(rows) * ROW
    env, _, _ = mc.build_env(
        DEFAULT_ARMS["A"]["load_run"], "go2rhythm", 20, 123, controller="ik-pd"
    )
    try:
        view = mc.OffscreenView(env._backend._mjm, *CAMERA)
        try:

            def frame(k):
                t = k / fps
                j = int(np.clip(round(t / first["dt"]) - 1, 0, len(first["h"]) - 1))
                image = Image.new("RGB", (W, height), "#111a27")
                draw = ImageDraw.Draw(image)
                draw.text((14, 8), header, font=TITLE, fill=INK)
                draw.text(
                    (14, 36),
                    (
                        "Vertical ground reaction force per foot  ·  RL is left hind"
                        if show_grf
                        else "Shared reference and metronome  ·  "
                        "B0 retains its gait clock"
                    ),
                    font=FONT,
                    fill="#a8b9ca",
                )
                flash = any(0 <= t - b < 0.09 for b in first["beats"])
                draw.ellipse((773, 18, 788, 33), fill=TARGET if flash else "#43536a")
                draw.text((800, 15), f"{t:05.2f} s", font=BOLD, fill=INK)
                if first["event"] is not None:
                    draw.text(
                        (653, 36),
                        f"Event {first['event']:.2f} s",
                        font=SMALL,
                        fill=TARGET if t >= first["event"] else INK,
                    )
                for num, (arm, row) in enumerate(zip(arms, rows)):
                    y = TOP + num * ROW
                    draw.rectangle((5, y, W - 6, y + ROW - 4), fill="#1b283a")
                    rgb = view(row["qpos"][j])
                    image.paste(Image.fromarray(rgb), (9, y + 4))
                    lead = 1000 * row["args"]["advance_s"]
                    suffix = f"  ·  {lead:g} ms" if lead else ""
                    draw.text(
                        (302, y + 12),
                        ARM_LABELS.get(arm, arm) + suffix,
                        font=BOLD,
                        fill=INK,
                    )
                    draw_trace(draw, row, j, t, y)
                    if show_grf:
                        draw_foot_loads(draw, row, j, y, scale)
                    else:
                        draw_metrics(draw, row, j, y)
                return np.asarray(image)

            with tempfile.TemporaryDirectory() as tmp:
                audio = Path(tmp) / "beats.wav"
                click_track(audio, count / fps, beats=first["beats"], accents=(0,))
                mc.encode(
                    (frame(k) for k in range(count)),
                    (W, height),
                    fps,
                    audio,
                    out,
                    ffmpeg,
                )
        finally:
            view.renderer.close()
    finally:
        env._backend.close()


def stack_clips(clips, out, ffmpeg):
    filters = [
        f"[{i}:v]fps=50,scale=704:-2,setsar=1,setpts=PTS-STARTPTS[v{i}]"
        for i in range(len(clips))
    ]
    filters.append(
        "".join(f"[v{i}]" for i in range(len(clips)))
        + f"vstack=inputs={len(clips)}:shortest=1[v]"
    )
    cmd = [ffmpeg, "-y", "-loglevel", "error"]
    for clip in clips:
        cmd.extend(("-i", str(clip)))
    cmd += [
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[v]",
        "-map",
        "0:a:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        "-shortest",
        str(out),
    ]
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ffmpeg")
    parser.add_argument("--replica", type=int, default=0)
    parser.add_argument(
        "--show-grf", action="store_true", help="show named foot forces"
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--traces", nargs="+", metavar="ARM=PATH")
    inputs.add_argument(
        "--clips",
        nargs="+",
        type=Path,
        metavar="PATH",
        help="already synchronized metronome clips with embedded overlays",
    )
    args = parser.parse_args()
    if args.show_grf and args.clips:
        parser.error("--show-grf requires rollout traces")
    ffmpeg = mc.find_ffmpeg(args.ffmpeg)
    if not ffmpeg:
        parser.error("ffmpeg is required")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.clips:
        if len(args.clips) < 2:
            parser.error("provide at least two synchronized clips")
        stack_clips(args.clips, args.out, ffmpeg)
        sources = [str(c) for c in args.clips]
    else:
        items = [item.split("=", 1) for item in args.traces]
        render(
            [arm for arm, _ in items],
            [load(Path(path), args.replica, args.show_grf) for _, path in items],
            args.out,
            ffmpeg,
            args.show_grf,
        )
        sources = [path for _, path in items]
    manifest = {"sources": sources, "replica": args.replica}
    if args.show_grf:
        manifest["show_grf"] = True
    args.out.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
