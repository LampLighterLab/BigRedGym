"""Render a Go2Rhythm controller squatting to a metronome (Unitree Go2, MuJoCo).

Drives the beat phase from a fixed schedule, as deployment would: 2 s
standing, then 60 BPM (9 beats, 2 s amplitude ramp), then 90 BPM (12 beats),
one squat per beat with the bottom on the beat. Pass 1 simulates and measures;
pass 2 renders the recorded states offscreen, draws overlays, and muxes a
click track. Simulation only, nominal dynamics (no randomization, no pushes).

Usage, from the repository root:
  uv run --frozen scripts/go2rhythm/render_metronome_demo.py --load_run <run> \
      [--task go2rhythm_reactive --advance_s 0.013] [--out OUT.mp4] [--preview DIR]
  uv run --frozen scripts/go2rhythm/render_metronome_demo.py --controller ik-pd \
      [--load_run <run>]
Needs ffmpeg on PATH (or --ffmpeg). Outputs default to logs/go2rhythm_media/.
"""

import argparse
import json
import math
import tempfile
import wave
from pathlib import Path

if __package__:
    from scripts.go2rhythm import media_common as mc
else:
    import media_common as mc
import numpy as np
import torch
from PIL import Image, ImageDraw

from scripts.evaluate_go2rhythm import StandingIkPd

CENTER, AMP = 0.27, 0.05
STAND_S, RAMP_S, TAIL_S = 2.0, 2.0, 0.5
SEGMENTS = ((60, 9), (90, 12))  # (BPM, beats), one squat per beat
SKIP_BEATS = 2
SEED = 123
W, H_TITLE, H_RENDER, H_PLOT, H_FOOT = 960, 44, 540, 170, 50
F_TITLE, F_LABEL, F_SMALL = mc.font(18, True), mc.font(16, True), mc.font(13)


def beat_times():
    times, t = [STAND_S], STAND_S
    for bpm, beats in SEGMENTS:
        for _ in range(beats):
            t += 60.0 / bpm
            times.append(t)
    return np.array(times)


BEATS = beat_times()


def phase_amp_freq(t):
    """Beat phase [rad], ramped amplitude [m], and squat frequency [Hz] at t."""
    if t <= BEATS[0]:
        return 0.0, 0.0, SEGMENTS[0][0] / 60.0
    n = min(np.searchsorted(BEATS, t, side="right") - 1, len(BEATS) - 2)
    period = BEATS[n + 1] - BEATS[n]
    phase = 2 * math.pi * (n + (t - BEATS[n]) / period)
    return phase, AMP * min(1.0, (t - BEATS[0]) / RAMP_S), 1.0 / period


def target(t):
    phase, amp, _ = phase_amp_freq(t)
    return CENTER - amp * math.cos(phase)


def bpm_at(t):
    edge = BEATS[0]
    for bpm, beats in SEGMENTS:
        edge += beats * 60.0 / bpm
        if t < edge:
            return bpm
    return SEGMENTS[-1][0]


@torch.no_grad()
def simulate(env, runner, advance_s=0.0):
    dt = env.dt
    steps = round((BEATS[-1] + TAIL_S) / dt)
    data = env._backend._datas[0]
    ik_pd = StandingIkPd(env) if runner is None else None
    rec = {"qpos": [data.qpos.copy()], "h": [float(env.base_height[0, 0])]}
    rec.update(feet=[4], tilt=[0.0], term=[False])
    for k in range(steps):
        # A reactive policy can be fed the target advance_s early; metrics and
        # the plot stay relative to the un-advanced beat target.
        phase, amp, freq = phase_amp_freq(k * dt + advance_s)
        env.commands[:] = 0.0
        env.squat_phase[:] = phase % (2 * math.pi)
        env.squat_freq[:] = freq
        env.squat_amp[:] = amp
        env.squat_center[:] = CENTER
        env._update_rhythm_reference()
        if ik_pd is not None:
            ik_pd.set_targets()
        else:
            runner.set_actions(
                runner.actor_cfg["actions"], runner.get_inference_actions()
            )
        env.step()
        loads = env.contact_forces[0, env.feet_indices, 2]
        g = env.projected_gravity[0]
        rec["qpos"].append(data.qpos.copy())
        rec["h"].append(float(env.base_height[0, 0]))
        rec["feet"].append(int((loads > 5.0).sum()))
        rec["tilt"].append(float(torch.rad2deg(torch.acos(torch.clamp(-g[2], -1, 1)))))
        rec["term"].append(bool(env.terminated[0]))
    return {k: np.array(v) for k, v in rec.items()}, dt


def analyse(rec, dt):
    t = np.arange(len(rec["h"])) * dt
    out = {"segments": []}
    first = 0
    for bpm, beats in SEGMENTS:
        f = bpm / 60.0
        idx = list(range(first + SKIP_BEATS + (1 if first == 0 else 0), first + beats))
        steady = BEATS[idx]
        win = (t >= steady[0] - 0.5 / f) & (t <= steady[-1] + 0.5 / f)
        tw, hw = t[win], rec["h"][win]
        spec = np.fft.rfft(hw - hw.mean())
        band = np.fft.rfftfreq(len(hw), dt)
        spec[(band < 0.5 * f) | (band > 1.25 * f)] = 0.0
        smooth = np.fft.irfft(spec, n=len(hw))
        asyn = []
        for b in steady:
            sel = (tw >= b - 0.5 / f) & (tw <= b + 0.5 / f)
            asyn.append(mc.refined_min_time(tw[sel], smooth[sel]) - b)
        w = 2 * math.pi * f
        x = np.column_stack(
            [
                np.ones_like(tw),
                np.cos(w * (tw - steady[0])),
                np.sin(w * (tw - steady[0])),
            ]
        )
        (c, a, bb), *_ = np.linalg.lstsq(x, hw, rcond=None)
        out["segments"].append(
            {
                "bpm": bpm,
                "squat_hz": f,
                "steady_beats": [float(b) for b in steady],
                "gain": round(math.hypot(a, bb) / AMP, 3),
                "mean_offset_cm": round(100 * (c - CENTER), 1),
                "fit_lag_ms": round(1000 * math.atan2(-bb, -a) / w, 1),
                "bottom_minus_beat_ms_mean": round(1000 * float(np.mean(asyn)), 1),
                "bottom_minus_beat_ms_sd": round(1000 * float(np.std(asyn)), 1),
                "n_beats": len(asyn),
            }
        )
        first += beats
    after = t >= BEATS[0]
    out["survived"] = bool(not rec["term"].any())
    out["max_tilt_deg"] = round(float(rec["tilt"][after].max()), 1)
    out["frac_steps_all_feet_loaded"] = round(
        float((rec["feet"][after] == 4).mean()), 3
    )
    return out


def segment_at(metrics, t):
    for seg in metrics["segments"]:
        half = 0.5 / seg["squat_hz"]
        if seg["steady_beats"][0] - half <= t <= seg["steady_beats"][-1] + half:
            return seg
    return None


def compose(view, j, t, rec, metrics, dt, label):
    height = H_TITLE + H_RENDER + H_PLOT + H_FOOT
    img = Image.new("RGB", (W, height), (24, 24, 28))
    draw = ImageDraw.Draw(img, "RGBA")
    draw.text((12, 12), "Go2 stance squat · simulation", font=F_TITLE, fill="white")
    bpm_text = f"metronome {bpm_at(t)} BPM · 1 squat per beat"
    draw.text(
        (W - draw.textlength(bpm_text, font=F_TITLE) - 12, 12),
        bpm_text,
        font=F_TITLE,
        fill=(255, 200, 80),
    )
    img.paste(Image.fromarray(view), (0, H_TITLE))
    draw.rectangle((0, H_TITLE, W, H_TITLE + 30), fill=(0, 0, 0, 150))
    draw.text((10, H_TITLE + 6), label, font=F_LABEL, fill=(44, 160, 44))
    if t >= BEATS[0]:
        since = t - BEATS[np.searchsorted(BEATS, t, side="right") - 1]
    else:
        since = 9.0
    cx, cy = W - 34, H_TITLE + 62
    lit = 0 <= since < 0.12
    draw.ellipse(
        (cx - 16, cy - 16, cx + 16, cy + 16),
        fill=(255, 170, 40) if lit else (60, 60, 60),
        outline="white",
        width=2,
    )
    draw.text((cx - 58, cy + 20), "beat", font=F_SMALL, fill="white")
    feet = int(rec["feet"][j])
    draw.text(
        (12, H_TITLE + 40),
        f"feet loaded: {feet}/4",
        font=F_LABEL,
        fill=(255, 255, 255) if feet == 4 else (255, 120, 120),
    )
    seg = segment_at(metrics, t)
    if seg is not None:
        msg = (
            f"measured: squat bottom {seg['bottom_minus_beat_ms_mean']:+.0f} ms after "
            f"beat (SD {seg['bottom_minus_beat_ms_sd']:.0f} ms) · amplitude gain "
            f"{seg['gain']:.2f} · mean height {seg['mean_offset_cm']:+.1f} cm vs target"
        )
        draw.rectangle(
            (0, H_TITLE + H_RENDER - 30, W, H_TITLE + H_RENDER), fill=(0, 0, 0, 150)
        )
        draw.text((10, H_TITLE + H_RENDER - 24), msg, font=F_SMALL, fill="white")
    plot_strip(draw, H_TITLE + H_RENDER, j, t, rec, dt)
    foot_y = height - H_FOOT
    grey = (190, 190, 190)
    draw.text(
        (12, foot_y + 7),
        "Simulation only (MuJoCo, nominal dynamics) · prototype controller; control "
        "settings not yet matched to deployment",
        font=F_SMALL,
        fill=grey,
    )
    draw.text(
        (12, foot_y + 27),
        f"Target ±{100 * AMP:.0f} cm about {CENTER:.2f} m, bottom on each beat · "
        "phase from a fixed beat schedule · numbers measured in this run",
        font=F_SMALL,
        fill=grey,
    )
    return np.asarray(img)


def plot_strip(draw, y0, j, t, rec, dt):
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

    for b in BEATS[(BEATS >= t_lo) & (BEATS <= t_hi)]:
        draw.line([px(b, h_lo), px(b, h_hi)], fill=(255, 170, 40), width=2)
    pts = [px(tt, target(tt)) for tt in np.linspace(t_lo, t_hi, 320)]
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
        "base height [m] · dashed: target · solid: robot · orange: beats · last 3.5 s",
        font=F_SMALL,
        fill=(80, 80, 80),
    )


def click_track(
    path, duration, rate=48000, *, beats=BEATS, accents=(0, SEGMENTS[0][1])
):
    n = int(round(duration * rate))
    audio = np.zeros(n)
    k = np.arange(int(0.04 * rate))
    for idx, b in enumerate(beats):
        start = int(round(b * rate))
        if start >= n:
            break
        freq = 1500.0 if idx in accents else 1000.0
        burst = 0.6 * np.sin(2 * np.pi * freq * k / rate) * np.exp(-k / (0.008 * rate))
        end = min(n, start + len(burst))
        audio[start:end] += burst[: end - start]
    stereo = np.repeat((np.clip(audio, -1, 1) * 32767).astype("<i2"), 2)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(stereo.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--controller", choices=("ppo", "ik-pd"), default="ppo")
    parser.add_argument(
        "--load_run", help="required for PPO; optional saved config for IK/PD"
    )
    parser.add_argument("--task", default="go2rhythm")
    parser.add_argument("--advance_s", type=float, default=0.0)
    parser.add_argument("--label", default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--ffmpeg", default=None)
    parser.add_argument("--preview", type=Path, default=None)
    args = parser.parse_args()
    if args.controller == "ppo" and args.load_run is None:
        parser.error("--load_run is required for PPO")
    stem = f"{args.task}_{args.load_run or 'current'}"
    if args.controller == "ik-pd":
        stem += "_ik-pd"
    out = args.out or mc.MEDIA_DIR / f"{stem}_metronome.mp4"
    default_labels = {
        "ik-pd": "IK/PD baseline · four-foot stance",
        "go2rhythm": "Policy C · beat phase, tempo and amplitude (PPO)",
        "go2rhythm_reactive": "Policy B′ · height target (PPO)",
    }
    label_key = args.controller if args.controller == "ik-pd" else args.task
    label = args.label or default_labels.get(label_key, args.task)
    out.parent.mkdir(parents=True, exist_ok=True)

    seconds = BEATS[-1] + TAIL_S
    env, runner, ckpt = mc.build_env(
        args.load_run, args.task, seconds, SEED, controller=args.controller
    )
    try:
        rec, dt = simulate(env, runner, args.advance_s)
        metrics = analyse(rec, dt)
        metrics["provenance"] = mc.provenance(ckpt) | {
            "settings": {
                "task": args.task,
                "controller": args.controller,
                "load_run": args.load_run,
                "advance_s": args.advance_s,
                "center_m": CENTER,
                "amp_m": AMP,
                "segments": SEGMENTS,
                "control_dt_s": dt,
                "seed": SEED,
            }
        }
        view = mc.OffscreenView(env._backend._mjm, W, H_RENDER)

        def frame(j):
            return compose(view(rec["qpos"][j]), j, j * dt, rec, metrics, dt, label)

        frames = len(rec["h"])
        if args.preview:
            args.preview.mkdir(parents=True, exist_ok=True)
            for tt in (1.0, 7.0, 7.5, 15.0, 15.33):
                j = min(frames - 1, round(tt / dt))
                Image.fromarray(frame(j)).save(args.preview / f"frame_{tt:05.2f}s.png")
            print(json.dumps(metrics, indent=1))
            return
        ffmpeg = mc.find_ffmpeg(args.ffmpeg)
        if not ffmpeg:
            raise SystemExit("ffmpeg not found: install it or pass --ffmpeg")
        fps = round(1.0 / dt)
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "clicks.wav"
            click_track(wav, frames / fps)
            size = (W, H_TITLE + H_RENDER + H_PLOT + H_FOOT)
            mc.encode((frame(j) for j in range(frames)), size, fps, wav, out, ffmpeg)
        metrics_path = out.with_name(out.stem + "_metrics.json")
        metrics_path.write_text(json.dumps(metrics, indent=1) + "\n")
        print(f"wrote {out} and {metrics_path}")
    finally:
        env._backend.close()


if __name__ == "__main__":
    main()
