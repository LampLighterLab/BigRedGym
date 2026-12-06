"""Squat schedule from a beat map: metrical level, strong beats, phase, amplitude."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "go2rhythm"))

from beat_schedule import (  # noqa: E402
    MAX_NORM_ACCEL,
    RAMP_SQUATS,
    BeatSchedule,
    CausalBeatSchedule,
    SongSequence,
    strong_offset,
)

LEAD_IN = 2.0


def beat_map(period, count=64, drum_offset=0, first=0.5):
    """Evenly spaced beats; drums (kick or snare) on every second one."""
    idx = np.arange(count)
    drums = idx % 2 == drum_offset
    return {
        "beats_s": list(first + idx * period),
        # Kicks on every fourth beat only; snares make the full band strong on
        # the others, as in a kick-snare backbeat.
        "beat_low_strength": list(np.where(idx % 4 == drum_offset, 5.0, 1.0)),
        "beat_onset_strength": list(np.where(drums, 6.0, 2.0)),
    }


def schedule(period, **kwargs):
    return BeatSchedule(beat_map(period, **kwargs), 0.04, LEAD_IN, 1.6)


@pytest.mark.parametrize(
    ("bpm", "every"), [(58, 1), (90, 1), (116, 2), (170, 2), (232, 4)]
)
def test_metrical_level_keeps_the_squat_rate_at_or_below_the_limit(bpm, every):
    sched = schedule(60.0 / bpm)
    assert sched.k == every
    assert 1.0 / np.median(np.diff(sched.squats)) <= 1.6


@pytest.mark.parametrize("drum_offset", [0, 1])
def test_squats_fall_on_the_beats_that_carry_the_drums(drum_offset):
    sched = schedule(60.0 / 116, drum_offset=drum_offset)
    assert sched.parity == drum_offset


def test_strong_offset_combines_both_bands():
    # The kick band alone is ambiguous here; the full band decides.
    low = np.tile([3.0, 3.0], 16)
    full = np.tile([2.0, 6.0], 16)
    assert strong_offset(2, low, full) == 1
    # A kick-snare backbeat: kicks win although snares are louder overall.
    low = np.tile([6.0, 1.0], 16)
    full = np.tile([4.0, 6.0], 16)
    assert strong_offset(2, low, full) == 0


def test_squat_bottom_lands_on_each_squat_beat():
    sched = schedule(60.0 / 116)
    for j in sched.steady()[:-1]:  # the fade-out starts at the last steady squat
        beat = sched.squats[j]
        phase, freq, amp = sched.at(beat)
        assert math.cos(phase) == pytest.approx(1.0)
        assert amp == pytest.approx(0.04)
        assert freq == pytest.approx(116 / 60 / 2)
        assert sched.target(beat) == pytest.approx(sched.center - 0.04)
        half = 0.5 / freq
        assert sched.target(beat + half) == pytest.approx(sched.center + 0.04)


def test_phase_is_continuous_through_a_tempo_change():
    slow = 0.5 + 0.6 * np.arange(16)
    fast = 0.5 + 0.6 * 16 + 0.45 * np.arange(24)
    beats = list(slow) + list(fast)
    drums = np.arange(40) % 2 == 0
    sched = BeatSchedule(
        {
            "beats_s": beats,
            "beat_low_strength": list(np.where(drums, 5.0, 1.0)),
            "beat_onset_strength": list(np.where(drums, 6.0, 2.0)),
        },
        0.03,
        LEAD_IN,
        1.6,
        every=2,
    )
    t = np.arange(LEAD_IN, sched.squats[-1], 0.005)
    phase = np.array([sched.at(x)[0] for x in t])
    assert np.all(np.diff(phase) > 0)
    assert np.diff(phase).max() < 2 * math.pi * 0.005 / (2 * 0.45) * 1.01
    freqs = {round(sched.at(x)[1], 3) for x in t}
    assert {round(1 / 1.2, 3), round(1 / 0.9, 3)} <= freqs


def test_amplitude_ramps_in_and_out_and_respects_the_acceleration_cap():
    sched = schedule(60.0 / 116)
    assert sched.at(0.0)[2] == 0.0  # standing before the music
    assert sched.at(sched.ramp[0])[2] == pytest.approx(0.0)
    mid = 0.5 * (sched.ramp[0] + sched.ramp[1])
    assert sched.at(mid)[2] == pytest.approx(0.02)
    assert sched.at(sched.squats[RAMP_SQUATS])[2] == pytest.approx(0.04)
    assert sched.at(sched.fade[1] + 1.0)[2] == 0.0
    # 0.08 m at 1.6 Hz would need more than the training acceleration cap.
    fast = BeatSchedule(beat_map(1 / 1.6), 0.08, LEAD_IN, 1.6)
    _, freq, amp = fast.at(fast.squats[fast.steady()[0]])
    assert amp < 0.08
    assert amp * (2 * math.pi * freq) ** 2 / 9.81 == pytest.approx(MAX_NORM_ACCEL)


def test_too_short_a_clip_is_rejected():
    with pytest.raises(ValueError, match="too few squat beats"):
        BeatSchedule(beat_map(60.0 / 116, count=10), 0.04, LEAD_IN, 1.6)


def test_causal_schedule_locks_to_a_steady_beat_without_look_ahead():
    period, dt, latency = 60.0 / 116, 0.02, 0.1
    bm = beat_map(period, count=80)
    offline = BeatSchedule(bm, 0.04, LEAD_IN, 1.6, end_s=42.0)
    causal = CausalBeatSchedule(
        bm, 0.04, LEAD_IN, 1.6, "auto", "auto", 42.0, dt, latency, 0.5, 0.5
    )
    # Nothing is known before the fourth beat has been reported.
    first_report = causal.beats[CausalBeatSchedule.WARMUP - 1] + latency
    assert causal.at(first_report - 2 * dt)[2] == 0.0
    for beat in offline.squats[8:30]:
        t = round(beat / dt) * dt
        want = offline.at(t)[0]
        got = causal.at(t)[0]
        error = (got - want + math.pi) % (2 * math.pi) - math.pi
        assert abs(error) < 2 * math.pi * 0.01 / (2 * period)  # within 10 ms


def clip_schedule(bpm, count=64, first=0.3):
    """A clip's schedule on its own clock (lead_in 0), as a song sequence uses it."""
    return BeatSchedule(beat_map(60.0 / bpm, count=count, first=first), 0.03, 0.0, 1.6)


def wrapped(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def test_song_switch_keeps_the_phase_continuous_and_converges_on_the_new_beats():
    a, b = clip_schedule(116), clip_schedule(140, first=0.17)
    seq = SongSequence(transition_squats=2.0)
    seq.append(a, 0.0, "A")
    seq.append(b, 20.0, "B")
    f_b = b.at(0.0)[1]
    t_handover = 2.0 / f_b
    # No phase jump at the switch.
    before, after = seq.at(20.0 - 1e-6)[0], seq.at(20.0)[0]
    assert abs(wrapped(after - before)) < 1e-3
    # During the handover the frequency stays within 25 % of the new tempo.
    for t in np.arange(20.0, 20.0 + t_handover, 0.01):
        assert abs(seq.at(t)[1] / f_b - 1.0) <= 0.25 + 1e-9
    # Afterwards the command is the new song's own schedule.
    for t in np.arange(20.0 + t_handover, 30.0, 0.05):
        assert wrapped(seq.at(t)[0] - b.at(t - 20.0)[0]) == pytest.approx(0.0, abs=1e-9)
        assert seq.at(t)[1] == pytest.approx(b.at(t - 20.0)[1])
    # Before the switch it is the old song's schedule.
    for t in np.arange(1.0, 20.0, 0.25):
        assert seq.at(t) == pytest.approx(a.at(t))
    assert (seq.label_at(19.9), seq.label_at(20.1)) == ("A", "B")
    assert (seq.k_at(10.0), seq.k_at(25.0)) == (2, 2)


def test_song_sequence_beats_end_at_the_switch_and_steady_squats_avoid_it():
    a, b = clip_schedule(116), clip_schedule(140, first=0.17)
    seq = SongSequence()
    seq.append(a, 0.0, "A")
    seq.append(b, 20.0, "B")
    owners = np.array([seq.owner(j) for j in range(len(seq.squats))])
    assert np.all(seq.squats[owners == 0] < 20.0)
    assert np.all(seq.squats[owners == 1] >= 20.0)
    assert np.all(np.diff(seq.squats) > 0)
    steady = seq.steady()
    assert len(steady) > 10
    f_b = b.at(0.0)[1]
    for j in steady:
        t = seq.squats[j]
        if seq.owner(j) == 0:
            assert t + 1.0 / a.at(0.0)[1] <= 20.0  # a full period before the switch
        else:
            assert t >= 20.0 + 2.0 / f_b  # after the handover
    assert seq.max_squat_hz == pytest.approx(max(a.max_squat_hz, b.max_squat_hz))


def test_out_of_order_segments_are_rejected():
    seq = SongSequence()
    seq.append(clip_schedule(116), 5.0)
    with pytest.raises(ValueError, match="increasing"):
        seq.append(clip_schedule(140), 5.0)
