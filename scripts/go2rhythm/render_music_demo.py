"""Render a Go2Rhythm policy squatting to music (Unitree Go2, MuJoCo).

Reads a beat map from beat_map.py (offline beat tracking of an audio file)
and drives the policy's beat phase from it through beat_schedule.py, the same
schedule a deployed policy would follow from the song clock. Squats fall on
every k-th beat, where k is the smallest of 1, 2, 4 that keeps the squat rate
at or below --max_squat_hz. With k > 1 they fall on the beats that carry the
drums. The robot stands for --lead_in seconds before the music, then its
amplitude ramps up over two squats.

With --causal the phase instead comes from a phase-locked loop that only sees
beats already reported (each one --latency_ms late), emulating a live tracker.

Several --beats with --switch_at make a playlist: the songs follow one another
at the given times (seconds after the music starts), with a phase-continuous
handover at each switch (beat_schedule.SongSequence) and a short audio
crossfade.

With --stream the command takes the hardware path: a conductor evaluates the
schedule at 50 Hz, each datagram crosses a simulated network (delay, jitter,
loss, an optional dropout), and the robot-side PhaseReceiver from
go2_deploy/utility/phase_stream.py turns the datagrams into the policy inputs,
with its amplitude cap, slew limit and timeout.

Pass 1 simulates and measures each steady squat. It records the bottom time
(minimum of the zero-phase low-passed base height, refined below the 20 ms
step by a parabola fit) relative to its beat, plus per-cycle gain and lag.
Pass 2 renders the recorded states offscreen and muxes the audio clip.
Simulation only, nominal dynamics (no randomization, no pushes).

Usage, from the repository root:
  uv run --frozen scripts/go2rhythm/render_music_demo.py --beats SONG_beats.json \
      --load_run <run> [--task go2rhythm_reactive --advance_s 0.013] \
      [--truth TRUTH.json] [--causal --latency_ms 100] [--metrics_only] [--out OUT.mp4]
Needs ffmpeg on PATH (or --ffmpeg). Outputs default to logs/go2rhythm_media/.
A track label with CJK characters needs a CJK font: one is searched for in the
usual system locations, or pass --label_font FONT.ttc.
"""

import argparse
import json
import math
import subprocess
import tempfile
import wave
from pathlib import Path

import media_common as mc  # first: picks the OpenGL backend
import numpy as np
import torch
from beat_schedule import BeatSchedule, CausalBeatSchedule, SongSequence
from go2_deploy.utility.phase_stream import PhaseReceiver
from PIL import Image, ImageDraw, ImageFont

CENTER = 0.27
SEED = 123
AUDIO_RATE = 48000
AUDIO_FADE_S = 0.6  # fade a clip cut from the middle of a song in and out
W, H_TITLE, H_RENDER, H_PLOT, H_FOOT = 960, 44, 540, 170, 50
F_TITLE, F_LABEL, F_SMALL = mc.font(18, True), mc.font(16, True), mc.font(13)
CJK_FONTS = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/mnt/c/Windows/Fonts/msyhbd.ttc",
    "/mnt/c/Windows/Fonts/msyh.ttc",
)


def track_font(label, explicit=None):
    """Title-bar font for the track label: DejaVu has no CJK glyphs."""
    if explicit:
        return ImageFont.truetype(str(explicit), 18)
    if all(ord(c) < 0x2E80 for c in label):
        return F_TITLE
    for path in CJK_FONTS:
        if Path(path).exists():
            return ImageFont.truetype(path, 18)
    print("warning: no CJK font found for the track label; pass --label_font")
    return F_TITLE


class StreamedCommand:
    """The hardware command path in simulation: conductor, network, receiver.

    The conductor evaluates the schedule at its send times. Each datagram
    reaches the robot's PhaseReceiver after a random delay unless it is lost,
    and the receiver output drives the policy, as on the robot.
    """

    def __init__(
        self, sched, receiver, *, rate=50.0, latency_ms=1.0, jitter_ms=0.3,
        loss=0.0, dropout=None, seed=0,
    ):  # fmt: skip
        self.sched, self.rx, self.period = sched, receiver, 1.0 / rate
        self.latency, self.jitter = latency_ms / 1000.0, jitter_ms / 1000.0
        self.loss, self.dropout = loss, dropout
        self.rng = np.random.default_rng(seed)
        self.pending = []  # (arrival time, message)
        self.next_send, self.seq, self.sent, self.lost = 0.0, 0, 0, 0

    def __call__(self, t):
        while self.next_send <= t + 1e-9:
            t_send = self.next_send
            self.next_send += self.period
            self.seq += 1
            self.sent += 1
            in_dropout = self.dropout and self.dropout[0] <= t_send < self.dropout[1]
            if in_dropout or self.rng.random() < self.loss:
                self.lost += 1
                continue
            phase, freq, amp = self.sched.at(t_send)
            delay = max(0.0, self.latency + self.jitter * self.rng.standard_normal())
            msg = {"seq": self.seq, "phase": phase, "freq": freq, "amp": amp}
            self.pending.append((t_send + delay, msg | {"center": 0.0}))
        self.pending.sort(key=lambda item: item[0])
        while self.pending and self.pending[0][0] <= t:
            arrival, msg = self.pending.pop(0)
            self.rx.receive(msg, arrival)
        phase, freq, amp, _ = self.rx.update(t)
        return phase, freq, amp


@torch.no_grad()
def simulate(env, runner, command, seconds):
    """Roll out the policy; command(t) gives (phase, freq, amp) at time t."""
    dt = env.dt
    data = env._backend._datas[0]
    rec = {"qpos": [data.qpos.copy()], "h": [float(env.base_height[0, 0])]}
    rec.update(feet=[4], tilt=[0.0], term=[False], amp_cmd=[0.0])
    for k in range(round(seconds / dt)):
        phase, freq, amp = command(k * dt)
        rec["amp_cmd"].append(amp)
        env.commands[:] = 0.0
        env.squat_phase[:] = phase % (2 * math.pi)
        env.squat_freq[:] = freq
        env.squat_amp[:] = amp
        env.squat_center[:] = CENTER
        env._update_rhythm_reference()
        runner.set_actions(runner.actor_cfg["actions"], runner.get_inference_actions())
        env.step()
        loads = env.contact_forces[0, env.feet_indices, 2]
        g = env.projected_gravity[0]
        rec["qpos"].append(data.qpos.copy())
        rec["h"].append(float(env.base_height[0, 0]))
        rec["feet"].append(int((loads > 5.0).sum()))
        rec["tilt"].append(float(torch.rad2deg(torch.acos(torch.clamp(-g[2], -1, 1)))))
        rec["term"].append(bool(env.terminated[0]))
    return {k: np.array(v) for k, v in rec.items()}, dt


def lowpass(y, dt, cutoff):
    spec = np.fft.rfft(y - y.mean())
    spec[np.fft.rfftfreq(len(y), dt) > cutoff] = 0.0
    return np.fft.irfft(spec, n=len(y)) + y.mean()


def analyse(rec, dt, sched, truth=None):
    t = np.arange(len(rec["h"])) * dt
    s = sched.squats
    smooth = lowpass(rec["h"], dt, 1.5 * sched.max_squat_hz)
    rows = []
    steady = sched.steady()
    for j in steady:
        period = s[j + 1] - s[j] if j + 1 < len(s) else s[j] - s[j - 1]
        lo, hi = s[j] - 0.5 * (s[j] - s[j - 1]), s[j] + 0.5 * period
        sel = (t >= lo) & (t <= hi)
        bottom = mc.refined_min_time(t[sel], smooth[sel])
        phase = np.array([sched.at(tt)[0] for tt in t[sel]])
        x = np.column_stack([np.ones(sel.sum()), np.cos(phase), np.sin(phase)])
        (_, a, b), *_ = np.linalg.lstsq(x, rec["h"][sel], rcond=None)
        amp = sched.at(s[j])[2]
        rows.append(
            {
                "beat_s": float(s[j]),
                "squat_hz": 1.0 / period,
                "bottom_minus_beat_ms": 1000 * (bottom - s[j]),
                "gain": math.hypot(a, b) / amp if amp > 0 else float("nan"),
                "fit_lag_ms": 1000 * math.atan2(-b, -a) * period / (2 * math.pi),
            }
        )
    if not rows:
        raise SystemExit("no steady squats to measure: use a longer clip")
    asyn = np.array([r["bottom_minus_beat_ms"] for r in rows])
    gains = np.array([r["gain"] for r in rows])
    freqs = np.array([r["squat_hz"] for r in rows])
    r_lock = abs(np.mean(np.exp(1j * 2 * np.pi * asyn / 1000 * freqs)))
    after = t >= sched.ramp[0]
    out = {
        "bpm_median": round(sched.bpm, 1),
        "squat_every_k_beats": sched.k,
        "squat_parity": sched.parity,
        "n_squats_steady": len(rows),
        "squat_hz_range": [round(float(freqs.min()), 3), round(float(freqs.max()), 3)],
        "bottom_minus_beat_ms_mean": round(float(asyn.mean()), 1),
        "bottom_minus_beat_ms_sd": round(float(asyn.std()), 1),
        "phase_lock_R": round(float(r_lock), 3),
        "gain_mean": round(float(gains.mean()), 3),
        "gain_min": round(float(gains.min()), 3),
        "fit_lag_ms_mean": round(float(np.mean([r["fit_lag_ms"] for r in rows])), 1),
        "survived": bool(not rec["term"].any()),
        "max_tilt_deg": round(float(rec["tilt"][after].max()), 1),
        "frac_steps_all_feet_loaded": round(float((rec["feet"][after] == 4).mean()), 3),
        "per_squat": [{k: round(v, 3) for k, v in r.items()} for r in rows],
    }
    if hasattr(sched, "owner"):  # a playlist: one summary per song
        groups = {}
        for j, r in zip(steady, rows):
            groups.setdefault(sched.owner(j), []).append(r)
        out["per_segment"] = []
        for i, group in sorted(groups.items()):
            seg = sched.segments[i]
            a = np.array([r["bottom_minus_beat_ms"] for r in group])
            out["per_segment"].append(
                {
                    "label": seg["label"],
                    "start_s": round(seg["t_start"], 3),
                    "bpm": round(seg["schedule"].bpm, 1),
                    "squat_every_k_beats": seg["schedule"].k,
                    "handover_s": round(seg["t_transition"], 3),
                    "n_squats_steady": len(group),
                    "bottom_minus_beat_ms_mean": round(float(a.mean()), 1),
                    "bottom_minus_beat_ms_sd": round(float(a.std()), 1),
                    "gain_mean": round(float(np.mean([r["gain"] for r in group])), 3),
                }
            )
    if truth is not None:
        tb = np.asarray(truth)
        bottoms = np.array(
            [r["beat_s"] + r["bottom_minus_beat_ms"] / 1000 for r in rows]
        )
        err = bottoms - tb[np.abs(tb[None, :] - bottoms[:, None]).argmin(axis=1)]
        out["bottom_minus_true_beat_ms_mean"] = round(1000 * float(err.mean()), 1)
        out["bottom_minus_true_beat_ms_sd"] = round(1000 * float(err.std()), 1)
        sq = np.array([r["beat_s"] for r in rows])
        sq_err = sq - tb[np.abs(tb[None, :] - sq[:, None]).argmin(axis=1)]
        out["squat_beat_minus_true_beat_ms_mean"] = round(
            1000 * float(sq_err.mean()), 1
        )
    return out


def compose(view, j, t, rec, metrics, dt, sched, labels, loud):
    label, track_label, note, f_track = labels
    height = H_TITLE + H_RENDER + H_PLOT + H_FOOT
    img = Image.new("RGB", (W, height), (24, 24, 28))
    draw = ImageDraw.Draw(img, "RGBA")
    draw.text((12, 12), "Go2 squats to music · simulation", font=F_TITLE, fill="white")
    k = sched.k_at(t) if hasattr(sched, "k_at") else sched.k
    if hasattr(sched, "label_at"):
        track_label = sched.label_at(t)
    every = {1: "every beat", 2: "every 2nd beat", 4: "every 4th beat"}[k]
    right = f"{track_label} · ~{sched.local_bpm(t):.0f} BPM · squat {every}"
    draw.text(
        (W - draw.textlength(right, font=f_track) - 12, 22),
        right,
        font=f_track,
        fill=(255, 200, 80),
        anchor="lm",
    )
    img.paste(Image.fromarray(view), (0, H_TITLE))
    draw.rectangle((0, H_TITLE, W, H_TITLE + 30), fill=(0, 0, 0, 150))
    draw.text((10, H_TITLE + 6), label, font=F_LABEL, fill=(44, 160, 44))
    # Squat-beat lamp (large, orange) and every-beat lamp (small, white).
    past_sq, past_b = sched.squats[sched.squats <= t], sched.beats[sched.beats <= t]
    since_sq = t - past_sq.max() if len(past_sq) else 9.0
    since_b = t - past_b.max() if len(past_b) else 9.0
    cx, cy = W - 34, H_TITLE + 62
    lit = 0 <= since_sq < 0.12 and sched.at(t)[2] > 0
    draw.ellipse(
        (cx - 16, cy - 16, cx + 16, cy + 16),
        fill=(255, 170, 40) if lit else (60, 60, 60),
        outline="white",
        width=2,
    )
    bx = cx - 40
    draw.ellipse(
        (bx - 7, cy - 7, bx + 7, cy + 7),
        fill=(235, 235, 235) if 0 <= since_b < 0.1 else (60, 60, 60),
        outline="white",
        width=1,
    )
    draw.text((cx - 72, cy + 20), "beat · squat", font=F_SMALL, fill="white")
    feet = int(rec["feet"][j])
    draw.text(
        (12, H_TITLE + 40),
        f"feet loaded: {feet}/4",
        font=F_LABEL,
        fill=(255, 255, 255) if feet == 4 else (255, 120, 120),
    )
    if t >= sched.ramp[1]:
        m = metrics
        msg = (
            f"measured over {m['n_squats_steady']} squats: bottom "
            f"{m['bottom_minus_beat_ms_mean']:+.0f} ms vs beat "
            f"(SD {m['bottom_minus_beat_ms_sd']:.0f} ms) · amplitude gain "
            f"{m['gain_mean']:.2f}"
        )
        draw.rectangle(
            (0, H_TITLE + H_RENDER - 30, W, H_TITLE + H_RENDER), fill=(0, 0, 0, 150)
        )
        draw.text((10, H_TITLE + H_RENDER - 24), msg, font=F_SMALL, fill="white")
    plot_strip(draw, H_TITLE + H_RENDER, j, t, rec, dt, sched, loud)
    foot_y = height - H_FOOT
    grey = (190, 190, 190)
    draw.text(
        (12, foot_y + 7),
        "Simulation only (MuJoCo, nominal dynamics) · prototype policy; control "
        "settings not yet matched to deployment",
        font=F_SMALL,
        fill=grey,
    )
    draw.text((12, foot_y + 27), note, font=F_SMALL, fill=grey)
    return np.asarray(img)


def plot_strip(draw, y0, j, t, rec, dt, sched, loud):
    x_a, x_b, y_a, y_b = 52, W - 12, y0 + 10, y0 + H_PLOT - 24
    draw.rectangle((0, y0, W, y0 + H_PLOT), fill=(250, 250, 250))
    t_lo, t_hi = t - 3.5, t + 0.5
    h_lo, h_hi = CENTER - 0.075, CENTER + 0.075

    def px(tt, hh):
        hh = min(max(hh, h_lo), h_hi)
        return (
            x_a + (tt - t_lo) / (t_hi - t_lo) * (x_b - x_a),
            y_b - (hh - h_lo) / (h_hi - h_lo) * (y_b - y_a),
        )

    if loud is not None:  # loudness envelope as pale bars along the bottom
        lt, lv = loud
        sel = (lt >= t_lo) & (lt <= t_hi)
        for tt, v in zip(lt[sel], lv[sel]):
            x = px(tt, h_lo)[0]
            draw.line([(x, y_b), (x, y_b - 34 * v)], fill=(170, 200, 235), width=3)
    for b in sched.beats[(sched.beats >= t_lo) & (sched.beats <= t_hi)]:
        draw.line([px(b, h_lo), px(b, h_hi)], fill=(200, 200, 200), width=1)
    for b in sched.squats[(sched.squats >= t_lo) & (sched.squats <= t_hi)]:
        draw.line([px(b, h_lo), px(b, h_hi)], fill=(255, 170, 40), width=2)
    pts = [px(tt, sched.target(tt)) for tt in np.linspace(t_lo, t_hi, 320)]
    for k in range(0, len(pts) - 1, 2):
        draw.line([pts[k], pts[k + 1]], fill=(90, 90, 90), width=2)
    k0 = max(0, int(math.floor(t_lo / dt)))
    hist = [px(kk * dt, rec["h"][kk]) for kk in range(k0, j + 1)]
    if len(hist) > 1:
        draw.line(hist, fill=(44, 160, 44), width=3)
    draw.line([px(t, h_lo), px(t, h_hi)], fill=(0, 0, 0), width=1)
    for hh in (CENTER - 0.05, CENTER, CENTER + 0.05):
        draw.text(
            (6, px(t_lo, hh)[1] - 7), f"{hh:.2f}", font=F_SMALL, fill=(80, 80, 80)
        )
    draw.text(
        (x_a, y_b + 5),
        "base height [m] · dashed: target · solid: robot · orange: squat beats · "
        "grey: beats · blue: loudness",
        font=F_SMALL,
        fill=(80, 80, 80),
    )


def audio_track(path, ffmpeg, maps, starts, crossfade_s=0.3):
    """WAV of the clips, each starting at its time in starts (silence before).

    The first clip fades in and the last fades out. At a switch the outgoing
    clip fades out over crossfade_s while the next one starts at full volume.
    """
    end = starts[-1] + maps[-1]["clip_duration_s"]
    mix = np.zeros((int(round(end * AUDIO_RATE)) + AUDIO_RATE, 2))
    for i, (beat_map, t0) in enumerate(zip(maps, starts)):
        last = i + 1 == len(maps)
        stop = t0 + beat_map["clip_duration_s"] if last else starts[i + 1] + crossfade_s
        duration = min(beat_map["clip_duration_s"], stop - t0)
        raw = subprocess.run(
            [ffmpeg, "-v", "error", "-ss", str(beat_map.get("clip_start_s", 0.0)),
             "-t", str(duration), "-i", str(beat_map["audio"]), "-ac", "2",
             "-ar", str(AUDIO_RATE), "-f", "s16le", "-"],
            check=True,
            capture_output=True,
        ).stdout  # fmt: skip
        pcm = np.frombuffer(raw, dtype="<i2").reshape(-1, 2).astype(np.float64)
        n_in = int((AUDIO_FADE_S if i == 0 else 0.02) * AUDIO_RATE)
        n_out = int((AUDIO_FADE_S if last else crossfade_s) * AUDIO_RATE)
        n_in, n_out = min(n_in, len(pcm) // 2), min(n_out, len(pcm) // 2)
        if n_in:
            pcm[:n_in] *= np.linspace(0.0, 1.0, n_in)[:, None]
        if n_out:
            pcm[-n_out:] *= np.linspace(1.0, 0.0, n_out)[:, None]
        a = int(round(t0 * AUDIO_RATE))
        mix[a : a + len(pcm)] += pcm
    pcm = np.clip(mix, -32768, 32767).round().astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(AUDIO_RATE)
        wav.writeframes(pcm.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--beats",
        type=Path,
        action="append",
        required=True,
        help="beat_map.py output; repeat for a playlist (with --switch_at)",
    )
    parser.add_argument("--load_run", required=True)
    parser.add_argument("--task", default="go2rhythm")
    parser.add_argument("--advance_s", type=float, default=0.0)
    parser.add_argument("--amp", type=float, default=0.04, help="squat amplitude [m]")
    parser.add_argument("--max_squat_hz", type=float, default=1.6)
    parser.add_argument("--every", default="auto", help="auto, 1, 2 or 4 beats")
    parser.add_argument("--parity", default="auto")
    parser.add_argument("--lead_in", type=float, default=2.0)
    parser.add_argument(
        "--track_label", action="append", default=None, help="one per --beats"
    )
    parser.add_argument(
        "--switch_at",
        type=float,
        nargs="+",
        default=None,
        help="playlist: switch songs this many seconds after the music starts",
    )
    parser.add_argument(
        "--label_font", type=Path, default=None, help="font for the track label"
    )
    parser.add_argument(
        "--label",
        default="Policy C: observes beat phase, tempo and amplitude (PPO, "
        "four-foot stance)",
    )
    parser.add_argument("--truth", type=Path, default=None)
    parser.add_argument(
        "--causal",
        action="store_true",
        help="phase from a PLL that only sees beats already reported",
    )
    parser.add_argument(
        "--latency_ms",
        type=float,
        default=50.0,
        help="--causal: beat report latency (known, compensated)",
    )
    parser.add_argument("--pll_alpha", type=float, default=0.5)
    parser.add_argument("--pll_gamma", type=float, default=0.5)
    parser.add_argument(
        "--stream",
        action="store_true",
        help="hardware path: conductor -> simulated network -> PhaseReceiver",
    )
    parser.add_argument("--net_latency_ms", type=float, default=1.0)
    parser.add_argument("--net_jitter_ms", type=float, default=0.3)
    parser.add_argument("--net_loss", type=float, default=0.0, help="datagram loss")
    parser.add_argument(
        "--net_dropout",
        type=float,
        nargs=2,
        default=None,
        metavar=("START_S", "END_S"),
        help="lose every datagram sent in this window (schedule clock)",
    )
    parser.add_argument("--net_seed", type=int, default=0)
    parser.add_argument(
        "--stream_amp_max", type=float, default=0.03, help="receiver amplitude cap"
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--ffmpeg", default=None)
    parser.add_argument("--preview", type=Path, default=None)
    parser.add_argument(
        "--metrics_only",
        action="store_true",
        help="simulate and write only the metrics JSON",
    )
    args = parser.parse_args()
    stems = [path.stem.removesuffix("_beats") for path in args.beats]
    stem = stems[0] if len(stems) == 1 else f"{stems[0]}_playlist{len(stems)}"
    out = args.out or mc.MEDIA_DIR / f"{args.task}_{args.load_run}_{stem}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)

    maps = [json.loads(path.read_text()) for path in args.beats]
    track_labels = list(args.track_label or [])
    track_labels += stems[len(track_labels) :] if len(maps) > 1 else ["test track"]
    track_labels = track_labels[: len(maps)]
    playlist = len(maps) > 1
    starts = [args.lead_in]
    if playlist:
        if args.causal or args.truth:
            raise SystemExit("--causal and --truth take a single --beats")
        if not args.switch_at or len(args.switch_at) != len(maps) - 1:
            raise SystemExit("--switch_at needs one time per switch")
        starts += [args.lead_in + t for t in args.switch_at]
        for i in range(1, len(starts)):
            if (
                not starts[i - 1]
                < starts[i]
                < starts[i - 1] + maps[i - 1]["clip_duration_s"]
            ):
                raise SystemExit(f"switch {i} must fall inside the previous clip")
    beat_map = maps[0]
    seconds = starts[-1] + maps[-1]["clip_duration_s"]
    truth = None
    if args.truth:
        start = beat_map.get("clip_start_s", 0.0)
        truth = [
            b - start + args.lead_in
            for b in json.loads(args.truth.read_text())["beats_s"]
            if b >= start
        ]
    loud = None
    if all("loudness" in m for m in maps):
        lt, lv = [], []
        for i, (m, t0) in enumerate(zip(maps, starts)):
            t = np.asarray(m["loudness"]["t_s"]) + t0
            keep = t < (starts[i + 1] if i + 1 < len(starts) else np.inf)
            v = np.asarray(m["loudness"]["rms"])
            lt.append(t[keep])
            lv.append(v[keep] / max(1e-9, float(np.percentile(v, 98))))
        loud = (np.concatenate(lt), np.clip(np.concatenate(lv), 0.0, 1.0))
    env, runner, ckpt = mc.build_env(args.load_run, args.task, seconds, SEED)
    try:
        try:
            if args.causal:
                sched = CausalBeatSchedule(
                    beat_map, args.amp, args.lead_in, args.max_squat_hz, args.every,
                    args.parity, seconds - 0.5, env.dt, args.latency_ms / 1000.0,
                    args.pll_alpha, args.pll_gamma,
                )  # fmt: skip
            elif playlist:
                sched = SongSequence()
                for m, t0, label in zip(maps, starts, track_labels):
                    song = BeatSchedule(
                        m, args.amp, 0.0, args.max_squat_hz, args.every, args.parity,
                        end_s=m["clip_duration_s"], center=CENTER,
                    )  # fmt: skip
                    sched.append(song, t0, label)
            else:
                sched = BeatSchedule(
                    beat_map, args.amp, args.lead_in, args.max_squat_hz, args.every,
                    args.parity, end_s=seconds - 0.5, center=CENTER,
                )  # fmt: skip
        except ValueError as error:
            raise SystemExit(str(error)) from None
        streamed = None
        if args.stream:
            receiver = PhaseReceiver(port=None, amp_max=args.stream_amp_max)
            streamed = StreamedCommand(
                sched, receiver, latency_ms=args.net_latency_ms,
                jitter_ms=args.net_jitter_ms, loss=args.net_loss,
                dropout=args.net_dropout, seed=args.net_seed,
            )  # fmt: skip

            def command(t):
                # The robot applies B′'s advance to the received phase.
                phase, freq, amp = streamed(t)
                return phase + 2 * math.pi * freq * args.advance_s, freq, amp

        else:

            def command(t):
                # A reactive policy can be fed the target advance_s early;
                # metrics stay relative to the un-advanced beats.
                return sched.at(t + args.advance_s)

        rec, dt = simulate(env, runner, command, seconds)
        metrics = analyse(rec, dt, sched, truth)
        if streamed is not None:
            metrics["stream"] = {
                "datagrams_sent": streamed.sent,
                "datagrams_lost": streamed.lost,
                "late_or_duplicate": streamed.rx.rejected,
                "max_commanded_amp_m": round(float(rec["amp_cmd"].max()), 4),
            }
            if args.net_dropout:
                t = np.arange(len(rec["h"])) * dt
                lo, hi = args.net_dropout
                win = (t >= lo) & (t <= hi + 2.0)
                metrics["stream"]["min_commanded_amp_in_dropout_m"] = round(
                    float(rec["amp_cmd"][win].min()), 4
                )
        metrics["provenance"] = mc.provenance(ckpt) | {
            "beat_maps": [str(path.resolve()) for path in args.beats],
            "audio": [m.get("audio") for m in maps],
            "audio_sha256": [m.get("audio_sha256") for m in maps],
            "beat_method": [m.get("method") for m in maps],
            "switch_at_s": args.switch_at,
            "settings": {
                "task": args.task,
                "advance_s": args.advance_s,
                "center_m": CENTER,
                "amp_m": args.amp,
                "max_squat_hz": args.max_squat_hz,
                "lead_in_s": args.lead_in,
                "phase_source": (
                    "causal PLL"
                    if args.causal
                    else "offline beats" + (" via phase stream" if args.stream else "")
                ),
                "stream_network": {
                    "latency_ms": args.net_latency_ms,
                    "jitter_ms": args.net_jitter_ms,
                    "loss": args.net_loss,
                    "dropout_s": args.net_dropout,
                    "seed": args.net_seed,
                    "receiver_amp_max_m": args.stream_amp_max,
                }
                if args.stream
                else None,
                "latency_ms": args.latency_ms if args.causal else None,
                "pll_alpha": args.pll_alpha if args.causal else None,
                "pll_gamma": args.pll_gamma if args.causal else None,
                "control_dt_s": dt,
                "seed": SEED,
            },
        }
        skip = ("per_squat", "provenance")
        print(json.dumps({k: v for k, v in metrics.items() if k not in skip}, indent=1))
        metrics_path = out.with_name(out.stem + "_metrics.json")
        if args.metrics_only:
            metrics_path.write_text(json.dumps(metrics, indent=1) + "\n")
            print(f"wrote {metrics_path}")
            return
        if args.causal:
            note = (
                f"Live-tracker emulation: each beat reported {args.latency_ms:.0f} ms "
                "late, phase from a PLL (no look-ahead) · numbers measured in this run"
            )
        elif args.stream:
            note = (
                "Hardware command path: conductor -> simulated network "
                f"({args.net_latency_ms:.0f} ms, {100 * args.net_loss:.0f} % loss) "
                "-> robot PhaseReceiver · numbers measured in this run"
            )
        elif "grid" in beat_map.get("method", {}).get("tracker", ""):
            note = (
                "Beats: constant-tempo grid fitted offline to the audio file · squat "
                "bottom on the beat · numbers measured in this run"
            )
        else:
            note = (
                "Beats from offline analysis of the audio file (librosa) · squat "
                "bottom on the beat · numbers measured in this run"
            )
        if playlist:
            note += " · songs switch with a phase-continuous handover"
        font = track_font("".join(track_labels), args.label_font)
        labels = (args.label, track_labels[0], note, font)
        view = mc.OffscreenView(env._backend._mjm, W, H_RENDER)

        def frame(j):
            return compose(
                view(rec["qpos"][j]), j, j * dt, rec, metrics, dt, sched, labels, loud
            )

        frames = len(rec["h"])
        if args.preview:
            args.preview.mkdir(parents=True, exist_ok=True)
            first = float(sched.squats[sched.steady()[0]])
            for tt in (1.0, first, first + 0.5 / sched.at(first)[1]):
                j = min(frames - 1, round(tt / dt))
                Image.fromarray(frame(j)).save(args.preview / f"frame_{tt:05.2f}s.png")
            return
        ffmpeg = mc.find_ffmpeg(args.ffmpeg)
        if not ffmpeg:
            raise SystemExit("ffmpeg not found: install it or pass --ffmpeg")
        fps = round(1.0 / dt)
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "audio.wav"
            audio_track(wav, ffmpeg, maps, starts)
            size = (W, H_TITLE + H_RENDER + H_PLOT + H_FOOT)
            mc.encode((frame(j) for j in range(frames)), size, fps, wav, out, ffmpeg)
        metrics_path.write_text(json.dumps(metrics, indent=1) + "\n")
        print(f"wrote {out} and {metrics_path}")
    finally:
        env._backend.close()


if __name__ == "__main__":
    main()
