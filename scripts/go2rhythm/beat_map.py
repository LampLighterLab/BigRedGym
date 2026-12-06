"""Offline beat tracking: audio file -> beat map JSON for the Go2 squat demo.

Decodes any audio ffmpeg can read (mp3, wav, m4a, ...) to mono 22.05 kHz and
computes an onset-strength envelope. Beats then come from one of two trackers:

- grid: a constant-tempo beat grid. Studio recordings are usually sequenced at
  one fixed tempo, so the grid's period and offset are fitted to the whole
  clip (a comb on the onset envelope). The beats are evenly spaced, free of
  frame jitter, and keep one phase through passages without drums.
- dp: librosa's dynamic-programming tracker (Ellis 2007), which follows tempo
  changes. --tempo global gives it one tempo, --tempo local a tempo curve.

--tempo auto (default) fits the grid and keeps it if the tempo is constant:
in at least 85 % of 16-beat windows the locally best comb offset must lie
within 30 ms of the grid. Otherwise it falls back to dp with one global tempo.

Per beat it also stores the full-band and the low-frequency (kick-range) onset
strength, which pick the strong beats when the robot squats on every second
beat, and it stores a loudness envelope. With --truth (a JSON with "beats_s")
it scores the tracker: F-measure at +-70 ms and the offset of matched beats.

This is offline analysis of a known file: every beat is found before playback.
A live microphone needs a causal tracker (not implemented here).

Usage, from the repository root (librosa runs in a throwaway uv environment,
not in BigRedGym's venv; ffmpeg must be on PATH or given with --ffmpeg):
  uv run --no-project --python 3.11 --with librosa \
      python scripts/go2rhythm/beat_map.py SONG.mp3 --out SONG_beats.json \
      [--start S --duration S] [--truth TRUTH.json] [--tempo grid|global|local]
"""

import argparse
import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path

import librosa
import numpy as np

SR, HOP = 22050, 256
FPS = SR / HOP
TOLERANCE_S = 0.07  # standard beat-tracking F-measure window
# librosa's onset envelope (n_fft 2048, hop 256, centered frames) peaks after a
# percussive attack, so beats are shifted back. Measured on the synthetic test
# track (WAV and MP3 agree): dp beats sit on frame maxima, +25.6 ms (SD 3.5);
# grid beats sit on the interpolated comb maximum, +20.8 ms (SD 0.3-1.3).
ANALYSIS_LATENCY_S = {"dp": 0.0256, "grid": 0.0208}
# Constant-tempo test for --tempo auto.
WINDOW_BEATS, MAX_DEV_S, MIN_CONSISTENT = 16, 0.030, 0.85


def decode(path, ffmpeg, start=0.0, duration=None):
    cmd = [ffmpeg, "-v", "error", "-ss", str(start)]
    if duration:
        cmd += ["-t", str(duration)]
    cmd += ["-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype="<f4").astype(np.float64)


def track_dp(onset, tempo_mode, start_bpm):
    """Beat times [s] from librosa's dynamic-programming tracker, and its tempo."""
    kwargs = {"aggregate": None, "ac_size": 4.0} if tempo_mode == "local" else {}
    bpm = librosa.feature.tempo(
        onset_envelope=onset, sr=SR, hop_length=HOP, start_bpm=start_bpm, **kwargs
    )
    _, beats = librosa.beat.beat_track(
        onset_envelope=onset, sr=SR, hop_length=HOP, bpm=bpm, units="time", trim=True
    )
    return beats, float(np.median(bpm))


def comb(env, period, offsets, t_lo, t_hi):
    """Mean envelope on the period comb through each offset, within [t_lo, t_hi)."""
    offsets = np.atleast_1d(offsets)
    count = int((t_hi - t_lo) / period)
    first = offsets + np.ceil((t_lo - offsets) / period) * period
    times = first[:, None] + np.arange(count)[None, :] * period
    return np.interp(times * FPS, np.arange(len(env)), env).mean(axis=1)


def best_offset(env, period, t_lo, t_hi, step=0.002):
    """Comb offset in [0, period) with the largest mean envelope, and that mean."""
    coarse = np.arange(0.0, period, step)
    k = int(np.argmax(comb(env, period, coarse, t_lo, t_hi)))
    fine = coarse[k] + np.arange(-step, step, step / 8)
    scores = comb(env, period, fine, t_lo, t_hi)
    k = int(np.argmax(scores))
    return float(fine[k] % period), float(scores[k])


def fit_grid(onset, dp_beats):
    """Constant-tempo grid on the onset envelope: period, offset, diagnostics.

    The period starts from the dp tracker's inlier inter-beat intervals and is
    refined by maximizing the comb score, first over +-0.4 ms, then +-12 us.
    """
    env = onset / onset.mean()
    t_end = len(env) / FPS
    ibi = np.diff(dp_beats)
    inlier = ibi[np.abs(ibi - np.median(ibi)) < 0.1 * np.median(ibi)]
    period = float(inlier.mean())
    for span, step, off_step in ((4e-4, 1e-5, 0.004), (1.2e-5, 1e-6, 0.002)):
        cands = np.arange(period - span, period + span + step / 2, step)
        offsets = [np.arange(0.0, c, off_step) for c in cands]
        scores = [comb(env, c, o, 0.0, t_end).max() for c, o in zip(cands, offsets)]
        period = float(cands[int(np.argmax(scores))])
    offset, score = best_offset(env, period, 0.0, t_end)
    off_beat = float(comb(env, period, offset + period / 2, 0.0, t_end)[0])
    # Constant tempo: every window's own best offset stays on the global grid.
    devs = []
    span = WINDOW_BEATS * period
    for t_lo in np.arange(0.0, t_end - span, span / 2):
        local, _ = best_offset(env, period, t_lo, t_lo + span)
        devs.append((local - offset + period / 2) % period - period / 2)
    devs = np.array(devs)
    near = np.abs((dp_beats - offset + period / 2) % period - period / 2) < 0.04
    info = {
        "period_s": round(period, 6),
        "offset_s": round(offset, 4),
        "comb_score_on_beat": round(score, 2),
        "comb_score_off_beat": round(off_beat, 2),
        "window_dev_ms_abs_max": round(1000 * float(np.abs(devs).max()), 1)
        if len(devs)
        else None,
        "windows_within_30ms": round(float((np.abs(devs) <= MAX_DEV_S).mean()), 3)
        if len(devs)
        else None,
        "dp_beats_within_40ms": round(float(near.mean()), 3),
    }
    if len(devs) >= 2:
        constant = info["windows_within_30ms"] >= MIN_CONSISTENT
    else:  # clip too short for windows: rely on agreement with the dp beats
        constant = info["dp_beats_within_40ms"] >= 0.9
    info["constant_tempo"] = bool(constant)
    beats = np.arange(offset, t_end, period)
    return beats, info


def trim(beats, strength):
    """Drop leading and trailing beats with weak onsets (as librosa's trim does)."""
    smooth = np.convolve(strength, np.hanning(5), "same")
    keep = np.flatnonzero(smooth > 0.5 * math.sqrt(float(np.mean(smooth**2))))
    return beats[keep[0] : keep[-1] + 1] if len(keep) else beats


def score(beats, truth):
    truth = np.asarray(truth)
    used, offsets = set(), []
    for b in beats:
        k = int(np.argmin(np.abs(truth - b)))
        if abs(truth[k] - b) <= TOLERANCE_S and k not in used:
            used.add(k)
            offsets.append(b - truth[k])
    hits = len(offsets)
    precision = hits / max(1, len(beats))
    recall = hits / max(1, len(truth))
    f = 2 * precision * recall / max(1e-9, precision + recall)
    return {
        "f_measure": round(f, 3),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "matched": hits,
        "n_true": len(truth),
        "n_detected": len(beats),
        "offset_ms_mean": round(1000 * float(np.mean(offsets)), 1) if offsets else None,
        "offset_ms_sd": round(1000 * float(np.std(offsets)), 1) if offsets else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("audio", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    parser.add_argument("--start", type=float, default=0.0, help="clip start [s]")
    parser.add_argument("--duration", type=float, default=None, help="clip length [s]")
    parser.add_argument(
        "--tempo", choices=("auto", "grid", "global", "local"), default="auto"
    )
    parser.add_argument("--start_bpm", type=float, default=120.0)
    parser.add_argument("--truth", type=Path, default=None)
    parser.add_argument(
        "--latency_ms",
        type=float,
        default=None,
        help="analysis latency to subtract (default: 25.6 for dp, 20.8 for grid)",
    )
    args = parser.parse_args()
    if not args.ffmpeg:
        raise SystemExit("ffmpeg not found; pass --ffmpeg")

    y = decode(args.audio, args.ffmpeg, args.start, args.duration)
    onset = librosa.onset.onset_strength(
        y=y, sr=SR, hop_length=HOP, aggregate=np.median
    )
    # Kick-range onsets: on most pop/rock/dance tracks beats 1 and 3 carry the kick.
    low = librosa.onset.onset_strength(
        y=y, sr=SR, hop_length=HOP, fmax=160.0, n_mels=24, aggregate=np.median
    )

    def peaks(env, times):  # largest value within +-2 frames (+-23 ms) of each beat
        frames = np.clip(np.round(times * FPS).astype(int), 0, len(env) - 1)
        return np.array([env[max(0, f - 2) : f + 3].max() for f in frames])

    dp_mode = "local" if args.tempo == "local" else "global"
    beats, bpm = track_dp(onset, dp_mode, args.start_bpm)
    tracker, grid = f"dp ({dp_mode} tempo)", None
    if args.tempo in ("auto", "grid") and len(beats) >= 8:
        grid_beats, grid = fit_grid(onset, beats)
        if args.tempo == "grid" or grid["constant_tempo"]:
            beats = trim(grid_beats, peaks(onset, grid_beats))
            bpm, tracker = 60.0 / grid["period_s"], "constant-tempo grid"
    strength, low_strength = peaks(onset, beats), peaks(low, beats)
    latency_ms = args.latency_ms
    if latency_ms is None:
        latency_ms = 1000 * ANALYSIS_LATENCY_S["grid" if "grid" in tracker else "dp"]
    beats = beats - latency_ms / 1000.0

    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0]
    rms_t = librosa.times_like(rms, sr=SR, hop_length=HOP)
    step = max(1, int(round(0.05 * FPS)))  # loudness every ~50 ms
    beat_map = {
        "audio": str(args.audio.resolve()),
        "audio_sha256": hashlib.sha256(args.audio.read_bytes()).hexdigest(),
        "clip_start_s": args.start,
        "clip_duration_s": round(len(y) / SR, 4),
        "method": {
            "library": f"librosa {librosa.__version__}",
            "tracker": tracker,
            "tempo": args.tempo,
            "start_bpm": args.start_bpm,
            "sr": SR,
            "hop": HOP,
            "offline": True,
            "latency_compensation_ms": latency_ms,
        },
        "tempo_bpm": round(float(bpm), 3),
        "beats_s": [round(float(b), 4) for b in beats],
        "beat_onset_strength": [round(float(v), 4) for v in strength],
        "beat_low_strength": [round(float(v), 4) for v in low_strength],
        "loudness": {
            "t_s": [round(float(t), 3) for t in rms_t[::step]],
            "rms": [round(float(v), 5) for v in rms[::step]],
        },
    }
    if grid:
        beat_map["grid_fit"] = grid
    ibi = np.diff(beats)
    if len(ibi):
        beat_map["ibi_s_median"] = round(float(np.median(ibi)), 4)
        beat_map["ibi_s_min_max"] = [
            round(float(ibi.min()), 4),
            round(float(ibi.max()), 4),
        ]
    if args.truth:
        truth = json.loads(args.truth.read_text())["beats_s"]
        end = args.start + len(y) / SR
        truth = [b - args.start for b in truth if args.start <= b <= end]
        beat_map["vs_truth"] = score(beats, truth)
    args.out.write_text(json.dumps(beat_map, indent=1) + "\n")
    summary = {"tracker": tracker, "tempo_bpm": beat_map["tempo_bpm"]}
    summary["n_beats"] = len(beats)
    for key in ("grid_fit", "vs_truth"):
        if key in beat_map:
            summary[key] = beat_map[key]
    print(json.dumps(summary))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
