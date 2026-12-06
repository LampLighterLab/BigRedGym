"""Squat schedule from a beat map: beat phase, squat frequency, amplitude vs time.

Pure numpy with no simulator imports, so one schedule can drive both the
simulated demo and a deployed policy: the only input is the song clock.

Squats fall on every k-th beat, where k is the smallest of 1, 2, 4 that keeps
the squat rate at or below max_hz. With k > 1 the squat beats are the ones
that carry the drums: the offset whose beats hold the largest combined share
of kick-range and full-band onset strength. Between squat beats the phase
advances linearly from 2 pi j to 2 pi (j + 1), so the squat bottom (phase 0)
lands on the beat and the phase stays continuous through tempo changes.
"""

import math

import numpy as np

MAX_NORM_ACCEL = 0.8 * 0.9  # training cap on A (2 pi f)^2 / g, with a 10 % margin
RAMP_SQUATS, SKIP_SQUATS = 2, 2


def strong_offset(k, low, full):
    """Offset p in range(k) whose beats p, p + k, ... carry the drums.

    Each band votes with its share of onset strength. The kick band alone can
    flip between sections when bass notes fall off the beat; the full band
    alone prefers snares over kicks.
    """
    votes = np.zeros(k)
    for strength in (np.asarray(low, float), np.asarray(full, float)):
        sums = np.array([strength[p::k].sum() for p in range(k)])
        votes += sums / max(1e-9, sums.sum())
    return int(np.argmax(votes))


class BeatSchedule:
    """Beat phase, squat frequency, and amplitude from a beat map.

    Times are seconds on the schedule clock, which starts lead_in seconds
    before the audio clip does.
    """

    def __init__(
        self, beat_map, amp, lead_in, max_hz, every="auto", parity="auto", end_s=None,
        center=0.27,
    ):  # fmt: skip
        beats = np.asarray(beat_map["beats_s"], dtype=float) + lead_in
        low = np.asarray(beat_map["beat_low_strength"], dtype=float)
        full = np.asarray(beat_map["beat_onset_strength"], dtype=float)
        if end_s is not None:
            keep = beats <= end_s
            beats, low, full = beats[keep], low[keep], full[keep]
        if len(beats) < 4:
            raise ValueError("need at least 4 beats")
        ibi = float(np.median(np.diff(beats)))
        if every == "auto":
            k = 1
            while 1.0 / (k * ibi) > max_hz and k < 4:
                k *= 2
        else:
            k = int(every)
        if parity == "auto":
            parity = strong_offset(k, low, full)
        self.beats, self.k, self.parity = beats, k, int(parity)
        self.squats = beats[self.parity :: k]
        if len(self.squats) < 2 * RAMP_SQUATS + SKIP_SQUATS + 2:
            raise ValueError("too few squat beats: use a longer clip")
        self.amp, self.ibi, self.center = amp, ibi, center
        self.bpm = 60.0 / ibi
        p0 = self.squats[1] - self.squats[0]
        p1 = self.squats[-1] - self.squats[-2]
        # Ramp up over the first squats, down after the last ones.
        self.ramp = (self.squats[0] - 0.5 * p0, self.squats[RAMP_SQUATS])
        self.fade = (self.squats[-1 - RAMP_SQUATS], self.squats[-1] + 0.5 * p1)

    def envelope(self, t, freq):
        up = np.clip((t - self.ramp[0]) / (self.ramp[1] - self.ramp[0]), 0.0, 1.0)
        down = np.clip((self.fade[1] - t) / (self.fade[1] - self.fade[0]), 0.0, 1.0)
        cap = MAX_NORM_ACCEL * 9.81 / (2 * math.pi * freq) ** 2
        return min(self.amp, cap) * float(min(up, down))

    def at(self, t):
        """Phase [rad], squat frequency [Hz], and amplitude [m] at time t."""
        s = self.squats
        j = int(np.clip(np.searchsorted(s, t, side="right") - 1, 0, len(s) - 2))
        period = s[j + 1] - s[j]
        phase = 2 * math.pi * (j + (t - s[j]) / period)
        return phase, 1.0 / period, self.envelope(t, 1.0 / period)

    def target(self, t):
        """Base-height target [m]: bottoms out on each squat beat."""
        phase, _, amp = self.at(t)
        return self.center - amp * math.cos(phase)

    def local_bpm(self, t):
        """Median tempo of the (up to) four beat intervals around time t."""
        i = int(np.clip(np.searchsorted(self.beats, t) - 1, 0, len(self.beats) - 2))
        lo, hi = max(0, i - 2), min(len(self.beats) - 1, i + 2)
        return 60.0 / float(np.median(np.diff(self.beats[lo : hi + 1])))

    def steady(self):
        """Squat beats at full amplitude, after SKIP_SQUATS settling squats."""
        idx = np.arange(len(self.squats))
        ok = (self.squats >= self.ramp[1]) & (self.squats <= self.fade[0])
        ok &= idx >= RAMP_SQUATS + SKIP_SQUATS
        return idx[ok]

    @property
    def max_squat_hz(self):
        return float((1.0 / np.diff(self.squats)).max())


class CausalBeatSchedule(BeatSchedule):
    """Beat phase from a phase-locked loop that only sees beats already reported.

    Emulates a live beat tracker: beat n is reported latency_s after it occurs,
    and that latency is known and compensated. After WARMUP reports the loop
    starts from their median interval. On each later report it moves the beat
    count toward n at the reported beat (phase gain alpha) and the period
    toward the latest inter-beat interval (gain gamma). Between reports the
    phase extrapolates at the current period, so the robot anticipates beats
    it has not heard yet. Metrics still use the beat map's beat times.
    """

    WARMUP = 4

    def __init__(
        self, beat_map, amp, lead_in, max_hz, every, parity, end_s, dt, latency_s,
        alpha, gamma,
    ):  # fmt: skip
        super().__init__(beat_map, amp, lead_in, max_hz, every, parity, end_s)
        self.dt = dt
        reports = self.beats + latency_s
        grid = np.arange(0.0, float(end_s) + 2.0, dt)
        count = np.full(len(grid), np.nan)
        period = np.full(len(grid), np.nan)
        theta = T = None
        n = 0
        for i, t in enumerate(grid):
            if theta is not None:
                theta += dt / T
            while n < len(reports) and reports[n] <= t:
                beat = self.beats[n]
                if n + 1 == self.WARMUP:
                    T = float(np.median(np.diff(self.beats[: n + 1])))
                    theta = n + (t - beat) / T
                elif n + 1 > self.WARMUP:
                    at_beat = theta - (t - beat) / T
                    theta += alpha * (n - at_beat)
                    T += gamma * ((beat - self.beats[n - 1]) - T)
                n += 1
            if theta is not None:
                count[i], period[i] = theta, T
        self.count, self.period = count, period
        ready = int(np.argmax(~np.isnan(count)))
        t0 = float(grid[ready])
        self.ramp = (t0, t0 + RAMP_SQUATS * self.k * float(period[ready]))

    def at(self, t):
        i = int(np.clip(round(t / self.dt), 0, len(self.count) - 1))
        if np.isnan(self.count[i]):
            return 0.0, 1.0 / (self.k * self.ibi), 0.0
        phase = 2 * math.pi * (self.count[i] - self.parity) / self.k
        freq = 1.0 / (self.k * self.period[i])
        return phase, freq, self.envelope(t, freq)


def _wrap(angle):
    """Angle in (-pi, pi]."""
    return math.pi - (math.pi - angle) % (2 * math.pi)


class SongSequence:
    """Songs played one after another, with a phase-continuous handover at each switch.

    Segment i is a BeatSchedule built with lead_in 0. Its clip starts playing at
    t_start on the sequence clock and runs until the next segment starts. At a
    switch the commanded phase does not jump: the difference between the
    running command and the new song's phase is absorbed linearly over
    transition_squats of the new song's squat periods. The squat bottoms then
    converge onto the new beats while the commanded frequency stays within
    about 25 % of the new tempo. Training also switched tempo with a
    continuous phase. The new song's own amplitude ramp applies from its clip
    start. The interface matches BeatSchedule, so the demos accept either.
    """

    def __init__(self, transition_squats=2.0):
        self.transition_squats = transition_squats
        self.segments = []
        self.squats = self.beats = np.zeros(0)
        self._owner = np.zeros(0, dtype=int)

    def append(self, schedule, t_start, label=""):
        """Start schedule's clip at t_start, ending the current segment."""
        delta = t_transition = 0.0
        if self.segments:
            if t_start <= self.segments[-1]["t_start"]:
                raise ValueError("segments must start in increasing time order")
            running = self.at(t_start)[0]  # the previous segment's command
            phase, freq, _ = schedule.at(0.0)
            delta = _wrap(running - phase)
            t_transition = self.transition_squats / freq
        self.segments.append(
            {
                "schedule": schedule,
                "t_start": float(t_start),
                "label": label,
                "delta": delta,
                "t_transition": t_transition,
            }
        )
        self._index()

    def _end(self, i):
        if i + 1 < len(self.segments):
            return self.segments[i + 1]["t_start"]
        return math.inf

    def _index(self):
        squats, beats, owner = [], [], []
        for i, seg in enumerate(self.segments):
            end, sched = self._end(i), seg["schedule"]
            s = sched.squats + seg["t_start"]
            s = s[s < end]
            b = sched.beats + seg["t_start"]
            squats.append(s)
            beats.append(b[b < end])
            owner.append(np.full(len(s), i))
        self.squats = np.concatenate(squats)
        self.beats = np.concatenate(beats)
        self._owner = np.concatenate(owner)

    def segment_index(self, t):
        starts = [seg["t_start"] for seg in self.segments]
        return max(0, int(np.searchsorted(starts, t, side="right")) - 1)

    def at(self, t):
        """Phase [rad], squat frequency [Hz], and amplitude [m] at time t."""
        seg = self.segments[self.segment_index(t)]
        local = t - seg["t_start"]
        phase, freq, amp = seg["schedule"].at(local)
        if 0.0 <= local < seg["t_transition"]:
            phase += seg["delta"] * (1.0 - local / seg["t_transition"])
            freq -= seg["delta"] / (2 * math.pi * seg["t_transition"])
        return phase, freq, amp

    def target(self, t):
        phase, _, amp = self.at(t)
        return self.center - amp * math.cos(phase)

    def steady(self):
        """Steady squats of every segment, clear of each switch and its handover."""
        out = []
        for i, seg in enumerate(self.segments):
            sched = seg["schedule"]
            where = np.flatnonzero(self._owner == i)
            own = set(sched.steady().tolist())
            for q, j in enumerate(where[1:-1], start=1):
                t = self.squats[j]
                period = self.squats[j + 1] - t
                settled = t - seg["t_start"] >= seg["t_transition"] + period
                if q in own and settled and t + period <= self._end(i):
                    out.append(j)
        return np.array(out, dtype=int)

    def owner(self, j):
        """Segment index of squat beat j."""
        return int(self._owner[j])

    def label_at(self, t):
        return self.segments[self.segment_index(t)]["label"]

    def k_at(self, t):
        return self.segments[self.segment_index(t)]["schedule"].k

    def local_bpm(self, t):
        seg = self.segments[self.segment_index(t)]
        return seg["schedule"].local_bpm(t - seg["t_start"])

    @property
    def first(self):
        return self.segments[0]

    @property
    def ramp(self):
        r = self.first["schedule"].ramp
        return (r[0] + self.first["t_start"], r[1] + self.first["t_start"])

    @property
    def center(self):
        return self.first["schedule"].center

    @property
    def k(self):
        return self.first["schedule"].k

    @property
    def bpm(self):
        return self.first["schedule"].bpm

    @property
    def parity(self):
        return self.first["schedule"].parity

    @property
    def max_squat_hz(self):
        return max(seg["schedule"].max_squat_hz for seg in self.segments)
