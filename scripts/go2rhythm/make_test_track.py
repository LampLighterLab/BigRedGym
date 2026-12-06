"""Synthesize a drum-and-bass test track with known beat times (numpy only).

The track is ground truth for the music pipeline. It has 1 s of silence, then
100 BPM for 16 beats, then a sudden switch to 124 BPM for 24 beats, in 4/4.
Kick on beats 1 and 3 (plus a syncopated kick on the "and" of 3 in odd bars),
snare on 2 and 4, closed hi-hats on eighths, and a bass and chord pad that
follow Am-F-C-G. Writes WAV and MP3 (via ffmpeg) and a JSON file with the
true beat and downbeat times.

Usage, from the repository root (numpy only; MP3 needs ffmpeg on PATH or --ffmpeg):
  uv run --frozen scripts/go2rhythm/make_test_track.py \
      --out logs/go2rhythm_media/test_track
"""

import argparse
import json
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

RATE = 44100
LEAD_S = 1.0
SECTIONS = ((100, 16), (124, 24))  # (BPM, beats)
CHORDS = (  # Am, F, C, G (root Hz, chord tones as ratios)
    (110.00, (1.0, 1.1892, 1.4983)),
    (87.31, (1.0, 1.2599, 1.4983)),
    (130.81, (1.0, 1.2599, 1.4983)),
    (98.00, (1.0, 1.2599, 1.4983)),
)


def kick(n):
    t = np.arange(n) / RATE
    freq = 50 + 90 * np.exp(-t / 0.03)
    return np.sin(2 * np.pi * np.cumsum(freq) / RATE) * np.exp(-t / 0.18)


def snare(n, rng):
    t = np.arange(n) / RATE
    noise = rng.standard_normal(n)
    noise = noise - np.convolve(noise, np.ones(8) / 8, mode="same")  # crude high-pass
    body = 0.5 * np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.05)
    return (0.7 * noise * np.exp(-t / 0.09) + body) * 0.8


def hat(n, rng):
    t = np.arange(n) / RATE
    noise = rng.standard_normal(n)
    noise = noise - np.convolve(noise, np.ones(3) / 3, mode="same")
    return 0.25 * noise * np.exp(-t / 0.02)


def tone(freq, n, decay):
    t = np.arange(n) / RATE
    wave_ = np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(4 * np.pi * freq * t)
    return wave_ * np.exp(-t / decay) * np.minimum(1.0, t / 0.005)


def add(track, start_s, clip):
    i = int(round(start_s * RATE))
    j = min(len(track), i + len(clip))
    if i < len(track):
        track[i:j] += clip[: j - i]


def synthesize(seed=0):
    rng = np.random.default_rng(seed)
    beats, t = [], LEAD_S
    for bpm, count in SECTIONS:
        for _ in range(count):
            beats.append((t, 60.0 / bpm))
            t += 60.0 / bpm
    total = t + 1.0
    track = np.zeros(int(total * RATE))
    for idx, (bt, period) in enumerate(beats):
        pos, bar = idx % 4, idx // 4
        root, ratios = CHORDS[bar % 4]
        if pos in (0, 2):
            add(track, bt, 0.9 * kick(int(0.4 * RATE)))
            add(track, bt, 0.35 * tone(root / 2, int(period * RATE), 0.35))
        if pos == 2 and bar % 2 == 1:
            add(track, bt + period / 2, 0.6 * kick(int(0.3 * RATE)))
        if pos in (1, 3):
            add(track, bt, snare(int(0.3 * RATE), rng))
        for half in (0.0, 0.5):
            add(track, bt + half * period, hat(int(0.08 * RATE), rng))
        if pos == 0:
            n = int(4 * period * RATE)
            pad = sum(tone(2 * root * r, n, 1.5) for r in ratios)
            add(track, bt, 0.05 * pad)
    track /= np.abs(track).max() / 0.9
    truth = {
        "description": "synthetic drum-and-bass test track",
        "sections": [{"bpm": b, "beats": c} for b, c in SECTIONS],
        "beats_s": [round(b, 6) for b, _ in beats],
        "downbeats_s": [round(b, 6) for i, (b, _) in enumerate(beats) if i % 4 == 0],
        "duration_s": round(total, 6),
        "seed": seed,
    }
    return track, truth


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    track, truth = synthesize()
    wav_path = args.out / "test_track_100to124bpm.wav"
    with wave.open(str(wav_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes((track * 32767).astype("<i2").tobytes())
    (args.out / "test_track_100to124bpm_truth.json").write_text(
        json.dumps(truth, indent=1) + "\n"
    )
    if args.ffmpeg:
        mp3 = wav_path.with_suffix(".mp3")
        subprocess.run(
            [
                args.ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(wav_path),
                "-codec:a",
                "libmp3lame",
                "-b:a",
                "192k",
                str(mp3),
            ],
            check=True,
        )
        print(f"wrote {mp3}")
    print(
        f"wrote {wav_path} ({truth['duration_s']:.1f} s, {len(truth['beats_s'])} beats)"
    )


if __name__ == "__main__":
    main()
