"""Beat-phase stream: a conductor sends the squat command, the robot follows it.

A conductor that knows the song clock, such as the laptop that plays the music
(scripts/go2rhythm/stream_song.py), sends the current squat command about 50
times a second. Each command is one small JSON datagram over UDP: beat phase
[rad], squat frequency [Hz], amplitude [m] and center offset [m].

The robot side, PhaseReceiver, timestamps each datagram on arrival in a
background thread and keeps the newest one. The deploy control loop polls it
once per tick. Between datagrams it extrapolates the phase at the commanded
frequency, so the policy sees a continuous phase despite network jitter.
Whatever arrives, the receiver enforces its own limits:

- frequency and center offset ranges;
- an amplitude cap, including the training cap on A (2 pi f)^2 / g;
- an amplitude slew limit;
- a timeout, after which the amplitude ramps to zero and the robot stands still.

Pure Python (standard library only), so it runs inside the deploy loop.
"""

import json
import math
import socket
import threading
import time

PROTOCOL = "go2rhythm-phase-stream-v1"
DEFAULT_PORT = 9870
GRAVITY = 9.81
FIELDS = ("phase", "freq", "amp", "center")


def encode(seq, phase, freq, amp, center=0.0, song_s=None, t_send=None):
    """One datagram: the squat command at the conductor's send time."""
    msg = {
        "protocol": PROTOCOL,
        "seq": int(seq),
        "phase": float(phase),
        "freq": float(freq),
        "amp": float(amp),
        "center": float(center),
        "t_send": time.monotonic() if t_send is None else float(t_send),
    }
    if song_s is not None:
        msg["song_s"] = float(song_s)
    return json.dumps(msg, separators=(",", ":")).encode()


def decode(data):
    """Datagram bytes -> message dict, or None unless it is well-formed v1."""
    try:
        msg = json.loads(data)
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(msg, dict) or msg.get("protocol") != PROTOCOL:
        return None
    try:
        out = {"seq": int(msg["seq"])}
        for key in FIELDS:
            out[key] = float(msg[key])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(out[key]) for key in FIELDS):
        return None
    return out


def _clamp(value, low, high):
    return min(max(value, low), high)


class PhaseSender:
    """Conductor side: sends squat commands to the robot's receiver."""

    def __init__(self, host, port=DEFAULT_PORT):
        self.address = (host, int(port))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.seq = 0

    def send(self, phase, freq, amp, center=0.0, song_s=None):
        self.seq += 1
        datagram = encode(self.seq, phase, freq, amp, center, song_s)
        self.sock.sendto(datagram, self.address)
        return self.seq

    def close(self):
        self.sock.close()


class PhaseReceiver:
    """Robot side: follows a phase stream, polled once per control tick.

    With port=None nothing is bound: messages are injected with receive(),
    as the tests and the simulated network do.
    """

    def __init__(
        self, port=DEFAULT_PORT, host="0.0.0.0", *, timeout_s=0.5,
        freq_range=(0.5, 1.5), amp_max=0.03, amp_rate=0.02,
        center_range=(-0.04, 0.04), max_norm_accel=0.72,
    ):  # fmt: skip
        self.timeout_s = timeout_s
        self.freq_range = freq_range
        self.amp_max = amp_max
        self.amp_rate = amp_rate  # [m/s]
        self.center_range = center_range
        self.max_norm_accel = max_norm_accel
        self._lock = threading.Lock()
        self._inbox = []
        self._stop = threading.Event()
        self.sock = None
        self._thread = None
        self.received = 0
        self.rejected = 0
        self.reset()
        if port is not None:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.bind((host, int(port)))
            self.sock.settimeout(0.2)
            self._thread = threading.Thread(target=self._listen, daemon=True)
            self._thread.start()

    @property
    def port(self):
        return None if self.sock is None else self.sock.getsockname()[1]

    def reset(self):
        """Forget the stream and stand still (amplitude 0)."""
        with self._lock:
            self._inbox.clear()
        self.packet = None  # newest accepted message
        self.t_packet = None  # its local arrival time
        self.phase = 0.0
        self.freq = _clamp(1.0, *self.freq_range)
        self.amp = 0.0
        self.center = 0.0
        self.t_prev = None

    def _listen(self):
        while not self._stop.is_set():
            try:
                data, _ = self.sock.recvfrom(2048)
            except TimeoutError:
                continue
            except OSError:  # socket closed
                return
            t = time.monotonic()
            msg = decode(data)
            with self._lock:
                if msg is None:
                    self.rejected += 1
                else:
                    self._inbox.append((msg, t))

    def receive(self, msg, t):
        """Accept a decoded message that arrived at local time t.

        The newest sequence number wins. An older one is a late or duplicate
        datagram, unless the stream had timed out (a restarted conductor).
        """
        if (
            self.packet is not None
            and msg["seq"] <= self.packet["seq"]
            and not self.timed_out(t)
        ):
            self.rejected += 1
            return False
        self.packet, self.t_packet = msg, t
        self.received += 1
        return True

    def timed_out(self, t):
        return self.t_packet is None or t - self.t_packet > self.timeout_s

    def amp_cap(self, freq):
        omega = 2 * math.pi * freq
        return min(self.amp_max, self.max_norm_accel * GRAVITY / omega**2)

    def update(self, t):
        """Squat command at local time t.

        Returns (phase [rad], frequency [Hz], amplitude [m], center offset [m]).
        """
        with self._lock:
            inbox, self._inbox = self._inbox, []
        for msg, t_arrival in inbox:
            self.receive(msg, t_arrival)
        dt = 0.0 if self.t_prev is None else _clamp(t - self.t_prev, 0.0, 0.1)
        self.t_prev = t
        if self.packet is None:
            self.phase = (self.phase + 2 * math.pi * self.freq * dt) % (2 * math.pi)
            target = 0.0
        else:
            self.freq = _clamp(self.packet["freq"], *self.freq_range)
            self.center = _clamp(self.packet["center"], *self.center_range)
            age = t - self.t_packet
            self.phase = (self.packet["phase"] + 2 * math.pi * self.freq * age) % (
                2 * math.pi
            )
            amp = _clamp(self.packet["amp"], 0.0, self.amp_cap(self.freq))
            target = 0.0 if self.timed_out(t) else amp
        step = self.amp_rate * dt
        self.amp = _clamp(target, self.amp - step, self.amp + step)
        # The cap is hard: a higher frequency lowers it at once, not at the slew rate.
        self.amp = min(self.amp, self.amp_cap(self.freq))
        return self.phase, self.freq, self.amp, self.center

    def close(self):
        self._stop.set()
        if self.sock is not None:
            self.sock.close()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
