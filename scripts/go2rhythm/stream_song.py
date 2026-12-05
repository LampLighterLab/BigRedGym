"""Play a song and stream its squat schedule to the Go2 (the conductor).

Run on the laptop that plays the music. It plays the clip described by a beat
map from beat_map.py and computes, about 50 times a second, the squat command
at the moment the sound leaves the sound card. It uses beat_schedule.py, the
schedule the simulated demos use. Each command goes to the robot's
PhaseReceiver as one UDP datagram (go2_deploy/utility/phase_stream.py). The
deploy implementation must run with schedule_source = "stream". The robot
caps amplitude and frequency itself and stands still when the stream stops.

Song clock: with sounddevice (PortAudio) it is the sound card's own clock (the
time each audio buffer reaches the DAC). --silent plays nothing and runs the
clock from the start, for dry runs without sound. Wireless speakers add a
delay of their own; use a wired speaker.

Keys while it runs: ] makes the squats 10 ms earlier, [ 10 ms later; q ramps
down and quits. Every datagram is also logged to a CSV next to the beat map
(or --log).

Usage, from the repository root (Linux needs `sudo apt install libportaudio2`):
  uv run --frozen --with sounddevice python scripts/go2rhythm/stream_song.py \
      --beats SONG_beats.json [--robot 192.168.123.18] [--amp 0.02] \
      [--offset_ms 0] [--audio SONG.mp3] [--silent]
"""

import argparse
import csv
import json
import os
import select
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from beat_schedule import BeatSchedule  # noqa: E402

from go2_deploy.utility.phase_stream import DEFAULT_PORT, PhaseSender  # noqa: E402

AUDIO_RATE = 48000
STEP_MS = 10  # offset change per key press
FADE_S = 1.5  # zero-amplitude datagrams sent before quitting


def find_ffmpeg(explicit=None):
    found = explicit or os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


def decode_clip(ffmpeg, audio, start, duration):
    """Stereo float32 PCM [frames, 2] of the clip at AUDIO_RATE."""
    raw = subprocess.run(
        [ffmpeg, "-v", "error", "-ss", str(start), "-t", str(duration),
         "-i", str(audio), "-ac", "2", "-ar", str(AUDIO_RATE), "-f", "f32le", "-"],
        check=True,
        capture_output=True,
    ).stdout  # fmt: skip
    return np.frombuffer(raw, dtype="<f4").reshape(-1, 2).copy()


class SilentClock:
    """Song clock without audio: starts at 0 when start() is called."""

    def __init__(self, duration):
        self.duration = duration
        self.t0 = None

    def start(self):
        self.t0 = time.monotonic()

    def song_s(self, t):
        return None if self.t0 is None else t - self.t0

    def finished(self, t):
        return self.t0 is not None and t - self.t0 > self.duration

    def stop(self):
        pass


class AudioClock:
    """Plays PCM through PortAudio; the song clock is the sound card's DAC time."""

    def __init__(self, pcm, rate=AUDIO_RATE):
        import sounddevice

        self.sd = sounddevice
        self.pcm, self.rate = pcm, rate
        self.next_frame = 0
        self.anchor = None  # (first frame of the last buffer, its DAC time)
        self.lock = threading.Lock()
        self.stream = sounddevice.OutputStream(
            samplerate=rate,
            channels=2,
            dtype="float32",
            latency="low",
            callback=self._callback,
        )
        self.clock_offset = 0.0  # time.monotonic() minus the stream clock

    def _callback(self, outdata, frames, time_info, status):
        start = self.next_frame
        chunk = self.pcm[start : start + frames]
        outdata[: len(chunk)] = chunk
        outdata[len(chunk) :] = 0.0
        self.next_frame += frames
        dac = time_info.outputBufferDacTime
        if dac <= 0.0:  # some host APIs leave it unset
            dac = time_info.currentTime + self.stream.latency
        with self.lock:
            self.anchor = (start, dac)

    def start(self):
        self.clock_offset = time.monotonic() - self.stream.time
        self.stream.start()

    def song_s(self, t):
        with self.lock:
            anchor = self.anchor
        if anchor is None:
            return None
        frame, dac = anchor
        return frame / self.rate + (t - (dac + self.clock_offset))

    def finished(self, t):
        song_s = self.song_s(t)
        return song_s is not None and song_s >= len(self.pcm) / self.rate

    def stop(self):
        self.stream.stop()
        self.stream.close()


class Keys:
    """Single key presses from a terminal, without blocking (Unix)."""

    def __init__(self):
        self.enabled = sys.stdin.isatty()
        if self.enabled:
            import termios
            import tty

            self.termios = termios
            self.saved = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())

    def read(self):
        if not self.enabled:
            return ""
        out = ""
        while select.select([sys.stdin], [], [], 0)[0]:
            out += sys.stdin.read(1)
        return out

    def close(self):
        if self.enabled:
            self.termios.tcsetattr(sys.stdin, self.termios.TCSADRAIN, self.saved)


def command(sched, song_s):
    """Squat command (phase, freq, amp) at song time song_s, or standing."""
    if song_s is None:
        return 0.0, 1.0 / (sched.k * sched.ibi), 0.0
    return sched.at(song_s)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--beats", type=Path, required=True, help="beat_map.py output")
    parser.add_argument("--audio", type=Path, default=None, help="default: the map's")
    parser.add_argument("--robot", default="192.168.123.18", help="receiver host")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--amp", type=float, default=0.02, help="squat amplitude [m]")
    parser.add_argument("--center", type=float, default=0.0, help="center offset [m]")
    parser.add_argument("--max_squat_hz", type=float, default=1.6)
    parser.add_argument("--every", default="auto", help="auto, 1, 2 or 4 beats")
    parser.add_argument(
        "--offset_ms",
        type=float,
        default=0.0,
        help="positive makes the squats earlier (network and robot lag)",
    )
    parser.add_argument("--rate", type=float, default=50.0, help="datagrams per s")
    parser.add_argument("--silent", action="store_true", help="no audio, clock only")
    parser.add_argument("--ffmpeg", default=None)
    parser.add_argument("--log", type=Path, default=None)
    args = parser.parse_args()

    beat_map = json.loads(args.beats.read_text())
    duration = beat_map["clip_duration_s"]
    try:
        sched = BeatSchedule(
            beat_map, args.amp, 0.0, args.max_squat_hz, args.every, end_s=duration
        )
    except ValueError as error:
        raise SystemExit(str(error)) from None
    if args.silent:
        clock = SilentClock(duration)
    else:
        ffmpeg = find_ffmpeg(args.ffmpeg)
        if not ffmpeg:
            raise SystemExit("ffmpeg not found: install it or pass --ffmpeg")
        audio = args.audio or Path(beat_map["audio"])
        pcm = decode_clip(ffmpeg, audio, beat_map.get("clip_start_s", 0.0), duration)
        try:
            clock = AudioClock(pcm)
        except (ImportError, OSError) as error:
            raise SystemExit(
                f"audio unavailable ({error}): run with --with sounddevice, "
                "install libportaudio2, or pass --silent"
            ) from None
    log_path = args.log or args.beats.with_name(
        args.beats.stem + time.strftime("_stream_%Y%m%d-%H%M%S.csv")
    )
    sender = PhaseSender(args.robot, args.port)
    keys = Keys()
    offset = args.offset_ms / 1000.0
    period = 1.0 / args.rate
    print(
        f"{sched.bpm:.1f} BPM, squat every {sched.k} beat(s) at "
        f"{1.0 / (sched.k * sched.ibi):.3f} Hz, {100 * args.amp:.1f} cm; "
        f"streaming to {args.robot}:{args.port}. Keys: ] earlier, [ later, q quit"
    )
    with open(log_path, "w", newline="") as handle:
        log = csv.writer(handle)
        log.writerow([
            "t_send", "song_s", "offset_ms", "phase", "freq", "amp",
            "seq", "audio_s", "center", "fading",
        ])  # fmt: skip
        clock.start()
        quit_at = None
        phase, freq = command(sched, None)[:2]
        next_tick = time.monotonic()
        next_print = next_tick
        try:
            while True:
                now = time.monotonic()
                keys_pressed = keys.read()
                offset += (
                    STEP_MS
                    / 1000.0
                    * (keys_pressed.count("]") - keys_pressed.count("["))
                )
                if quit_at is None and ("q" in keys_pressed or clock.finished(now)):
                    quit_at = now
                audio_s = clock.song_s(now)
                song = None if audio_s is None else audio_s + offset
                phase, freq, amp = command(sched, song)
                if quit_at is not None:
                    amp = 0.0
                seq = sender.send(phase, freq, amp, args.center, song_s=song)
                log.writerow(
                    [f"{now:.6f}", "" if song is None else f"{song:.6f}",
                     f"{1000 * offset:.1f}", f"{phase:.6f}", f"{freq:.6f}",
                     f"{amp:.5f}", seq,
                     "" if audio_s is None else f"{audio_s:.6f}",
                     f"{args.center:.5f}", quit_at is not None]
                )  # fmt: skip
                if now >= next_print:
                    shown = "-" if song is None else f"{song:6.2f} s"
                    print(
                        f"\rsong {shown}  offset {1000 * offset:+.0f} ms  "
                        f"amp {100 * amp:.1f} cm  ",
                        end="",
                        flush=True,
                    )
                    next_print = now + 0.5
                if quit_at is not None and now - quit_at > FADE_S:
                    break
                next_tick += period
                time.sleep(max(0.0, next_tick - time.monotonic()))
        except KeyboardInterrupt:
            for _ in range(int(FADE_S * args.rate)):  # ramp the robot down
                sender.send(phase, freq, 0.0, args.center)
                time.sleep(period)
        finally:
            clock.stop()
            keys.close()
            sender.close()
    print(f"\nfinal offset {1000 * offset:+.0f} ms; log: {log_path}")


if __name__ == "__main__":
    main()
