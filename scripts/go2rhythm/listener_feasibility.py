"""Can a microphone listener follow the beat? Offline feasibility study.

The hardware demo with precomputed beats keeps the robot in time with the
laptop's playback clock; the robot does not hear the music. This study asks
whether a listener could instead follow the beat from a microphone, with no
prior knowledge of the song.

It simulates the microphone signal: the clip plus a speaker-to-mic delay,
reverberation and noise (pink-ish noise and a 120 Hz hum) at a given SNR. A
causal tracker only uses audio up to 50 ms before "now". Every 0.25 s it
re-estimates the tempo from the last 6 s of onset envelope (librosa's
tempogram with a prior around 110 BPM), folds half- and double-tempo
estimates back toward the current tempo, and refines the period and phase
with a comb fit that weights recent beats more. A phase-locked loop turns
these estimates into a continuous beat clock. For every true beat (as it
arrives at the mic) the study compares the clock's prediction made 0.2-0.4 s
earlier, which is when the robot would have to be told.

Reported per condition:
- lock time: the first beat after which >= 90 % of the remaining beats, and
  the next four, are within +-35 ms;
- error after lock: mean and SD over the beats from 2 s after lock;
- with --switch_audio: re-lock time after the switch to a second clip.

Simulation of the microphone only: no real microphone, speaker, room or robot
motor noise is involved.

Usage, from the repository root (librosa runs in a throwaway uv environment):
  uv run --no-project --python 3.11 --with librosa python \
      scripts/go2rhythm/listener_feasibility.py --audio SONG.mp3 \
      --truth SONG_beats.json --start 58 --duration 46 \
      [--switch_audio OTHER.wav --switch_truth OTHER_truth.json \
       --switch_start 10.5 --switch_duration 11.8] [--ffmpeg PATH]
--truth and --switch_truth take a beat map from beat_map.py (beats relative to
its clip_start_s) or a truth file from make_test_track.py (absolute beats_s).
"""

import argparse
import json
import math
import shutil
import subprocess

import librosa
import numpy as np
import scipy.signal

SR, HOP = 22050, 256
FPS = SR / HOP
ANALYSIS_DELAY_S = 0.05  # the tracker sees audio up to 50 ms before now
ONSET_LAG_S = 0.0256  # librosa onset envelope lag behind a drum attack (measured)
CONDITIONS = (  # label, speaker-to-mic delay [s], SNR [dB] (None: no noise), RT60 [s]
    ("clean, no delay", 0.0, None, 0.0),
    ("room: 150 ms delay, reverb, SNR 15 dB", 0.15, 15, 0.4),
    ("noisy room: 150 ms delay, reverb, SNR 5 dB", 0.15, 5, 0.6),
    ("very noisy: 150 ms delay, reverb, SNR 0 dB", 0.15, 0, 0.6),
)


def decode(ffmpeg, path, start, duration):
    raw = subprocess.run(
        [ffmpeg, "-v", "error", "-ss", str(start), "-t", str(duration), "-i", path,
         "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        check=True, capture_output=True).stdout  # fmt: skip
    return np.frombuffer(raw, dtype="<f4").astype(np.float64)


def true_beats(path, start, duration):
    """Beats of a truth file or beat map, relative to the clip [start, start + dur)."""
    data = json.loads(open(path).read())
    beats = np.asarray(data["beats_s"], dtype=float) + data.get("clip_start_s", 0.0)
    return beats[(beats >= start) & (beats < start + duration)] - start


def room(y, delay_s, snr_db, rt60_s, seed):
    """The clip as a microphone in a room would record it."""
    rng = np.random.default_rng(seed)
    out = np.concatenate([np.zeros(int(delay_s * SR)), y])
    if rt60_s > 0:
        n = int(rt60_s * SR)
        ir = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
        ir *= 0.35 / np.sqrt(np.sum(ir**2))
        ir[0] = 1.0
        out = scipy.signal.fftconvolve(out, ir)[: len(out)]
    if snr_db is not None:
        noise = scipy.signal.lfilter([1.0], [1.0, -0.95], rng.standard_normal(len(out)))
        noise += 3 * np.sin(2 * np.pi * 120 * np.arange(len(out)) / SR)
        noise *= np.sqrt(np.mean(out**2) / np.mean(noise**2) / 10 ** (snr_db / 10))
        out = out + noise
    return out


class Listener:
    """Causal tempo and phase estimates feeding a beat-clock PLL."""

    def __init__(self, window_s=6.0, alpha=0.25, gamma=0.15):
        self.window_s, self.alpha, self.gamma = window_s, alpha, gamma
        self.theta = None  # beat count at t_prev
        self.T = None  # beat period [s]
        self.t_prev = None

    def estimate(self, env, t):
        """(period, time of the last beat <= t) from envelope frames up to t - delay."""
        end = int((t - ANALYSIS_DELAY_S) * FPS)
        start = max(0, end - int(self.window_s * FPS))
        if end - start < int(3.0 * FPS):
            return None
        w = env[start:end]
        bpm = librosa.feature.tempo(
            onset_envelope=w, sr=SR, hop_length=HOP, start_bpm=110, std_bpm=1.0
        )[0]
        period = 60.0 / float(bpm)
        if self.T is not None:  # the tempogram often reports half or double tempo
            for factor in (0.5, 2.0):
                if abs(period * factor / self.T - 1.0) < 0.15:
                    period *= factor
        times = (start + np.arange(len(w))) / FPS
        weights = np.exp((times - times[-1]) / 2.0)  # recent beats count more
        frames = np.arange(len(w))

        def comb_fit(per, step):
            best, best_score = 0.0, -1.0
            for off in np.arange(0.0, per, step):
                x = (np.arange(times[0] + off, times[-1], per) - times[0]) * FPS
                x = x[(x >= 0) & (x < len(w) - 1)]
                wts = np.interp(x, frames, weights)
                score = np.sum(np.interp(x, frames, w) * wts) / max(1e-9, wts.sum())
                if score > best_score:
                    best, best_score = off, score
            return best, best_score

        # Refine the coarse tempogram period with the comb: +-4 % in 0.1 % steps.
        candidates = period * (1.0 + np.arange(-0.04, 0.0401, 0.001))
        period = max((comb_fit(c, 0.008)[1], c) for c in candidates)[1]
        offset, _ = comb_fit(period, 0.002)
        span = times[-1] - times[0] - offset
        last = times[0] + offset + period * math.floor(span / period)
        return period, last - ONSET_LAG_S

    def update(self, t, est):
        if self.theta is not None:
            self.theta += (t - self.t_prev) / self.T
        self.t_prev = t
        if est is None:
            return
        period, last = est
        if self.theta is None:
            self.T, self.theta = period, (t - last) / period
            return
        at_last = self.theta - (t - last) / self.T  # should be an integer
        err = round(at_last) - at_last
        self.theta += self.alpha * err
        if abs(period / self.T - 1.0) < 0.15:
            self.T += self.gamma * (period - self.T)
        elif abs(err) > 0.3:  # a new tempo that the loop cannot pull in: restart
            self.T, self.theta = period, (t - last) / period

    def next_beats(self, t, n=2):
        """Predicted beat times after t."""
        frac = self.theta - math.floor(self.theta)
        return t + (1.0 - frac) * self.T + self.T * np.arange(n)


def lock_time(times, ok):
    for i in range(len(ok)):
        if ok[i:].mean() >= 0.9 and ok[i : i + 4].all():
            return float(times[i])
    return None


def evaluate(y, beats, switch_at=None):
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP, aggregate=np.median)
    listener = Listener()
    predictions = []  # (time of prediction, predicted beat time)
    t, next_estimate = 0.5, 0.0
    while t < len(y) / SR - 0.5:
        est = None
        if t >= next_estimate:
            est = listener.estimate(env, t)
            next_estimate = t + 0.25
        listener.update(t, est)
        if listener.theta is not None:
            predictions += [(t, b) for b in listener.next_beats(t)]
        t += 0.02
    pred = np.array(predictions)
    rows = []
    for b in beats:  # the prediction made 0.2-0.4 s before each true beat
        ahead = pred[(b - pred[:, 0] > 0.2) & (b - pred[:, 0] < 0.4), 1]
        if len(ahead):
            rows.append((b, 1000 * (ahead[np.argmin(np.abs(ahead - b))] - b)))
    rows = np.array(rows)
    ok = np.abs(rows[:, 1]) <= 35
    lock = lock_time(rows[:, 0], ok)
    result = {"beats": len(rows), "lock_s": None if lock is None else round(lock, 1)}
    if lock is not None:
        after = rows[rows[:, 0] >= lock + 2.0, 1]
        if len(after):
            result["error_ms_mean"] = round(float(after.mean()), 1)
            result["error_ms_sd"] = round(float(after.std()), 1)
            result["within_35ms"] = round(float(np.mean(np.abs(after) <= 35)), 3)
    if switch_at is not None:
        post = rows[:, 0] > switch_at
        relock = lock_time(rows[post, 0], ok[post])
        result["relock_after_switch_s"] = (
            None if relock is None else round(relock - switch_at, 1)
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--audio", required=True)
    parser.add_argument("--truth", required=True, help="beat map or truth JSON")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=46.0)
    parser.add_argument("--switch_audio", default=None)
    parser.add_argument("--switch_truth", default=None)
    parser.add_argument("--switch_start", type=float, default=0.0)
    parser.add_argument("--switch_duration", type=float, default=12.0)
    parser.add_argument("--switch_after", type=float, default=20.0, help="[s]")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    parser.add_argument("--out", default=None, help="write the results as JSON")
    args = parser.parse_args()
    if not args.ffmpeg:
        raise SystemExit("ffmpeg not found; pass --ffmpeg")

    y = decode(args.ffmpeg, args.audio, args.start, args.duration)
    beats = true_beats(args.truth, args.start, args.duration)
    results = []
    for label, delay, snr, rt60 in CONDITIONS:
        r = evaluate(room(y, delay, snr, rt60, seed=1), beats + delay)
        results.append({"condition": label} | r)
        print(json.dumps(results[-1], ensure_ascii=False))
    if args.switch_audio:
        a = y[: int(args.switch_after * SR)]
        b = decode(
            args.ffmpeg, args.switch_audio, args.switch_start, args.switch_duration
        )
        tb = true_beats(args.switch_truth, args.switch_start, args.switch_duration)
        truth = np.concatenate(
            [beats[beats < args.switch_after], tb + args.switch_after]
        )
        delay = 0.15
        mic = room(np.concatenate([a, b]), delay, 15, 0.4, seed=2)
        r = evaluate(mic, truth + delay, switch_at=args.switch_after + delay)
        results.append({"condition": "song switch, room SNR 15 dB"} | r)
        print(json.dumps(results[-1], ensure_ascii=False))
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(results, handle, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
