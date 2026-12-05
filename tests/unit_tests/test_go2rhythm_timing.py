"""Fixed-tempo timing regressions independent of physics."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import evaluate_go2rhythm as rhythm
from scripts.go2rhythm.analyze_grf import trial_rows
from scripts.go2rhythm.evaluate_events import SWITCH_S, Scenario


def trace_for(freq, dt, seconds, shift=0.0, amp=0.02):
    t = np.arange(1, round((4 + seconds) / dt) + 1) * dt
    h = rhythm.CENTER - amp * np.cos(2 * np.pi * freq * (t - rhythm.STAND_S - shift))
    return {
        "h": h[:, None],
        "margin": np.full((len(t), 1, 3), 0.1),
        "speed": np.zeros((len(t), 1, 3)),
        "torque": np.zeros((len(t), 1, 3)),
        "term": np.zeros((len(t), 1), dtype=bool),
        "tilt": np.zeros((len(t), 1)),
        "fz": np.ones((len(t), 1)),
        "feet": np.full((len(t), 1), 4),
        "slip": np.zeros((len(t), 1)),
    }


def test_grf_uses_named_feet_and_force_share(tmp_path):
    path = tmp_path / "C_nominal_video_a0.04_f1_s123_n1.npz"
    forces = np.zeros((1000, 1, 4, 3))
    forces[..., 2] = [12, 30, 52, 6]
    forces[-2:, 0, 0, 2] = 4
    meta = {
        "cells": [[1.0, 0.04]],
        "dt": 0.02,
        "arguments": {"dr": False, "seed": 123, "replicas": 1},
        "conditions": {"foot_names": ["RL_foot", "FL_foot", "FR_foot", "RR_foot"]},
    }
    np.savez_compressed(
        path,
        metadata=json.dumps(meta),
        foot_grf_world_n=forces,
        body_weight_n=[100],
        fz=forces[..., 2].sum(axis=2) / 100,
        feet=(forces[..., 2] > rhythm.CONTACT_N).sum(axis=2),
        term=np.zeros((1000, 1), dtype=bool),
    )
    left_hind = next(row for row in trial_rows(path) if row["foot"] == "RL_foot")
    assert left_hind["mean_fz_bw"] == pytest.approx(0.12, abs=0.0003)
    assert left_hind["support_share_pct"] == pytest.approx(12, abs=0.03)
    assert left_hind["loaded_pct"] < 100
    assert left_hind["longest_unloaded_s"] == 0.04


@pytest.mark.parametrize("freq", [0.4, 0.5, 0.625, 0.875, 1.5, 2.25, 3.25])
@pytest.mark.parametrize("dt,seconds", [(0.02, 16), (0.02, 19.3), (0.013, 22.17)])
@pytest.mark.parametrize("shift", [-0.035, 0, 0.035])
def test_v2_recovers_substep_timing_on_partial_cycle_traces(freq, dt, seconds, shift):
    trace = trace_for(freq, dt, seconds, shift)
    row = rhythm.summarize(trace, dt, 0, freq, 0.02, rhythm.PROTOCOL_V2)
    assert row["n_beats"] == row["n_expected_beats"] >= 2
    assert row["mean_async_ms"] == pytest.approx(1000 * shift, abs=0.2)
    assert row["async_sd_ms"] < 0.2
    assert row["sync_pass"] and row["safety_pass"]


@pytest.mark.parametrize(
    "freq,mean,sd", [(0.4, 33.3, 73.6), (0.5, 8.0, 60.1), (0.625, 14.3, 31.6)]
)
def test_v1_retains_historical_timing(freq, mean, sd):
    trace = trace_for(freq, 0.02, 16)
    row = rhythm.summarize(trace, 0.02, 0, freq, 0.02)
    assert row["mean_async_ms"] == pytest.approx(mean, abs=0.1)
    assert row["async_sd_ms"] == pytest.approx(sd, abs=0.1)
    assert not row["sync_pass"]


@pytest.mark.parametrize("seconds,amp", [(16, 0), (2, 0.02), (4.4, 0.02)])
def test_v2_invalidates_flat_or_short_traces(seconds, amp):
    freq, dt = 1.0, 0.02
    trace = trace_for(freq, dt, seconds, amp=amp)
    row = rhythm.summarize(trace, dt, 0, freq, 0.02, rhythm.PROTOCOL_V2)
    assert not row["phase_metrics_valid"] and not row["sync_pass"]
    assert row["mean_async_ms"] is row["async_sd_ms"] is row["phase_lock_R"] is None
    assert row["safety_pass"]
    if amp != 0:
        assert row["n_expected_beats"] == (1 if seconds == 4.4 else 0)


def test_v2_keeps_beat_to_beat_variation():
    freq, dt = 0.625, 0.02
    trace = trace_for(freq, dt, 16)
    t = np.arange(1, len(trace["h"]) + 1) * dt
    phase = 2 * np.pi * freq * (t - rhythm.STAND_S)
    shift = 0.06 * np.cos(phase / 2)
    trace["h"][:, 0] = rhythm.CENTER - 0.02 * np.cos(phase - 2 * np.pi * freq * shift)
    row = rhythm.summarize(trace, dt, 0, freq, 0.02, rhythm.PROTOCOL_V2)
    assert row["phase_metrics_valid"]
    assert row["async_sd_ms"] > 30
    assert not row["sync_pass"]


def test_rescore_archive_writes_both_protocols(tmp_path, monkeypatch):
    trace = trace_for(0.625, 0.02, 16)
    metadata = {
        "dt": 0.02,
        "cells": [[0.625, 0.02]],
        "trained": [],
        "conditions": {},
        "arguments": {"replicas": 1},
    }
    archive = tmp_path / "trace.npz"
    np.savez_compressed(archive, metadata=json.dumps(metadata), **trace)
    output = tmp_path / "metrics.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_go2rhythm",
            "--rescore",
            str(archive),
            "--output",
            str(output),
            "--protocol",
            "both",
        ],
    )
    rhythm.main()
    v1 = json.loads(output.with_suffix(".v1.json").read_text())["results"][0]
    v2 = json.loads(output.with_suffix(".v2.json").read_text())["results"][0]
    assert v1["gain"] == v2["gain"]
    assert v1["safety_pass"] == v2["safety_pass"]
    assert not v1["sync_pass"] and v2["sync_pass"]


@pytest.mark.parametrize("kind, changed_hz", [("up", 1.2), ("down", 0.8)])
def test_switch_preview_changes_advanced_command_only(kind, changed_hz):
    causal = Scenario(kind, 0.03, 1, 123, 0.02)
    announced = Scenario(kind, 0.03, 1, 123, 0.02, announced=True)
    before = SWITCH_S - 0.05
    assert causal.reference(before) == announced.reference(before)
    assert causal.reference(before, 0.1)[1] == 1.0
    assert announced.reference(before, 0.1)[1] == changed_hz
    assert causal.reference(SWITCH_S, 0.1) == announced.reference(SWITCH_S, 0.1)
    t = SWITCH_S - 1e-6
    assert causal.reference(t)[0] == pytest.approx(causal.reference(SWITCH_S)[0])


def test_push_updates_only_the_scheduled_world():
    scenario = Scenario("push", 0.03, 3, 5110, 0.02)
    scenario.event_steps[:] = [400, 410, 420]
    masks = []
    env = SimpleNamespace(
        root_states=torch.zeros((3, 13)),
        _backend=SimpleNamespace(reset_state=masks.append),
    )
    scenario.apply_push(env, 410)
    assert len(masks) == 1
    assert masks[0].tolist() == [False, True, False]
    assert not env.root_states[[0, 2]].any()
    assert env.root_states[1, 7:9].norm() == pytest.approx(0.25)
