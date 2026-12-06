"""Beat-phase stream: datagram format, extrapolation, limits, timeout, UDP."""

import json
import math
import time

import pytest

from go2_deploy.utility.phase_stream import (
    PROTOCOL,
    PhaseReceiver,
    PhaseSender,
    decode,
    encode,
)

TAU = 2 * math.pi


def message(seq, phase=0.0, freq=1.0, amp=0.02, center=0.0):
    return decode(encode(seq, phase, freq, amp, center, t_send=0.0))


def receiver(**kwargs):
    return PhaseReceiver(port=None, **kwargs)


def run(rx, t0, t1, dt=0.02):
    """Update at every control tick in [t0, t1]; return the outputs."""
    out = []
    for k in range(round((t1 - t0) / dt) + 1):
        out.append(rx.update(t0 + k * dt))
    return out


def test_datagrams_round_trip_and_malformed_ones_are_rejected():
    msg = decode(encode(7, 1.5, 0.97, 0.02, -0.01, song_s=12.0, t_send=3.0))
    assert msg == {"seq": 7, "phase": 1.5, "freq": 0.97, "amp": 0.02, "center": -0.01}
    good = json.loads(encode(1, 0.0, 1.0, 0.02))
    assert decode(b"not json") is None
    assert decode(json.dumps(good | {"protocol": "other"}).encode()) is None
    assert decode(json.dumps({k: v for k, v in good.items() if k != "amp"})) is None
    assert decode(json.dumps(good | {"freq": "fast"}).encode()) is None
    assert decode(json.dumps(good).replace("1.0", "NaN").encode()) is None
    assert good["protocol"] == PROTOCOL


def test_phase_is_extrapolated_between_datagrams():
    rx = receiver()
    rx.receive(message(1, phase=0.0, freq=1.0), t=10.0)
    phase, freq, _, _ = rx.update(10.25)
    assert freq == 1.0
    assert phase == pytest.approx(math.pi / 2)
    rx.receive(message(2, phase=math.pi, freq=1.0), t=10.5)
    assert rx.update(10.5)[0] == pytest.approx(math.pi)


def test_newest_sequence_wins_until_the_stream_times_out():
    rx = receiver(timeout_s=0.5)
    assert rx.receive(message(5, phase=1.0), t=1.0)
    assert not rx.receive(message(4, phase=2.0), t=1.1)  # late datagram
    assert not rx.receive(message(5, phase=2.0), t=1.1)  # duplicate
    assert rx.packet["phase"] == 1.0
    # A restarted conductor counts from 1 again; accepted after a timeout.
    assert rx.receive(message(1, phase=3.0), t=2.0)
    assert rx.packet["phase"] == 3.0


def test_amplitude_ramps_at_the_slew_rate_and_respects_the_caps():
    rx = receiver(amp_max=0.03, amp_rate=0.02)
    seq = 0
    amps = []
    for k in range(51):  # 1 s of ticks, a datagram every tick
        seq += 1
        t = k * 0.02
        rx.receive(message(seq, phase=TAU * t, freq=1.0, amp=0.05), t=t)
        amps.append(rx.update(t)[2])
    assert amps[25] == pytest.approx(0.01)  # 0.5 s at 2 cm/s
    assert max(amps) == pytest.approx(0.02)  # still ramping toward the 3 cm cap
    assert all(b - a <= 0.02 * 0.02 + 1e-12 for a, b in zip(amps, amps[1:]))
    # Frequency and center are clamped; the acceleration cap binds at 2 Hz.
    rx = receiver(amp_max=0.10, freq_range=(0.5, 2.0), center_range=(-0.04, 0.04))
    rx.receive(message(1, freq=3.0, amp=0.10, center=0.5), t=0.0)
    rx.amp = 0.10
    _, freq, amp, center = rx.update(0.0)
    assert (freq, center) == (2.0, 0.04)
    assert amp == pytest.approx(0.72 * 9.81 / (TAU * 2.0) ** 2)


def test_lost_stream_ramps_to_standing_without_a_phase_jump():
    rx = receiver(timeout_s=0.5, amp_rate=0.02)
    seq = 0
    for k in range(101):  # 2 s of a steady 1 Hz, 2 cm stream
        seq += 1
        t = k * 0.02
        rx.receive(message(seq, phase=TAU * t % TAU, freq=1.0, amp=0.02), t=t)
        rx.update(t)
    assert rx.amp == pytest.approx(0.02)
    out = run(rx, 2.02, 4.0)  # the stream stops at t = 2.0
    amps = [o[2] for o in out]
    assert min(amps[:24]) == pytest.approx(0.02)  # holds for the 0.5 s timeout
    assert amps[-1] == 0.0  # then 1 s down at 2 cm/s
    steps = [(b[0] - a[0]) % TAU for a, b in zip(out, out[1:])]
    assert max(steps) == pytest.approx(TAU * 0.02)  # phase keeps advancing smoothly
    assert min(steps) == pytest.approx(TAU * 0.02)


def test_nothing_received_means_standing_still():
    rx = receiver()
    out = run(rx, 0.0, 1.0)
    assert all(o[2] == 0.0 for o in out)


def test_udp_datagrams_reach_the_receiver():
    rx = PhaseReceiver(port=0, host="127.0.0.1")
    tx = PhaseSender("127.0.0.1", rx.port)
    try:
        tx.send(1.0, 0.9, 0.02, 0.01)
        deadline = time.monotonic() + 2.0
        while rx.packet is None and time.monotonic() < deadline:
            rx.update(time.monotonic())
            time.sleep(0.01)
        assert rx.packet is not None
        assert (rx.packet["freq"], rx.packet["center"]) == (0.9, 0.01)
        assert rx.received == 1
    finally:
        tx.close()
        rx.close()
