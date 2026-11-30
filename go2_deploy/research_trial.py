"""One operator-initiated hardware research trial per capture."""

from bisect import bisect_right
from dataclasses import asdict, dataclass
from itertools import accumulate
import json
import math
from pathlib import Path
import re
from threading import Lock


# (duration_s, commanded forward m/s), from the staged evaluation maneuvers.
MANEUVERS = {
    "stand_1_stop": ((1.0, 0.0), (3.0, 1.0), (3.0, 0.0)),
    "steady_0p5": ((4.0, 0.5),),
    "steady_1p0": ((4.0, 1.0),),
}
PROTOCOL = "go2-staged-hardware-v1"
MAX_LOWSTATE_AGE_S = 0.10
JOYSTICK_DEADBAND = 0.10


def _number(value, label, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{label} must be {'positive' if positive else 'nonnegative'}")
    return float(value)


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value.strip()


@dataclass(frozen=True)
class TrialPlan:
    trial_number: int
    maneuver: str
    policy_id: str
    checkpoint_sha256: str
    training_seed: int
    training_friction_range: tuple[float, float]
    training_noise_scale: float
    surface_type: str
    surface_id: str
    measured_friction_coefficient: float | None
    friction_measurement: str | None
    automated: bool
    schedule: tuple[tuple[float, float], ...]
    ta_approved_by: str | None

    def metadata(self):
        return asdict(self)


def read_trial_plan(path, *, automated=False):
    return parse_trial_plan(json.loads(Path(path).read_text()), automated=automated)


def parse_trial_plan(data, *, automated=False):
    if not isinstance(data, dict):
        raise ValueError("Trial manifest must contain a JSON object")
    maneuver = _text(data.get("maneuver"), "maneuver")
    if maneuver not in MANEUVERS:
        raise ValueError(f"Unknown maneuver {maneuver!r}")
    scheduled = MANEUVERS[maneuver]
    approver = None
    if automated:
        approval = data.get("ta_approval")
        if not isinstance(approval, dict):
            raise ValueError("Automated trials require a TA-approved schedule")
        approver = _text(approval.get("approved_by"), "ta_approval.approved_by")
        approved = approval.get("schedule")
        if not isinstance(approved, list) or len(approved) != len(scheduled):
            raise ValueError("TA-approved schedule must cover all maneuver stages")
        stages = []
        for stage, (duration_limit, speed_limit) in zip(
            approved, scheduled, strict=True
        ):
            if not isinstance(stage, list) or len(stage) != 2:
                raise ValueError("Each approved stage needs [duration_s, forward_m_s]")
            duration = _number(stage[0], "stage duration", positive=True)
            speed = _number(stage[1], "stage speed", positive=speed_limit > 0)
            if duration > duration_limit or speed > speed_limit:
                raise ValueError(
                    "Approved stage exceeds its simulation speed or duration"
                )
            stages.append((duration, speed))
        scheduled = tuple(stages)

    trial_number = data.get("trial_number")
    if type(trial_number) is not int or trial_number < 1:
        raise ValueError("trial_number must be a positive integer")
    seed = data.get("training_seed")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("training_seed must be a nonnegative 32-bit integer")
    digest = _text(data.get("checkpoint_sha256"), "checkpoint_sha256").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("checkpoint_sha256 must be a SHA-256 hex digest")
    bounds = data.get("training_friction_range")
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise ValueError("training_friction_range must contain two bounds")
    low, high = (_number(bound, "training friction") for bound in bounds)
    if low > high:
        raise ValueError("Training friction bounds are reversed")
    surface_type = _text(data.get("surface_type"), "surface_type")
    friction = data.get("measured_friction_coefficient")
    method = data.get("friction_measurement")
    if friction is not None:
        friction = _number(friction, "measured friction")
        method = _text(method, "friction_measurement")
    return TrialPlan(
        trial_number=trial_number,
        maneuver=maneuver,
        policy_id=_text(data.get("policy_id"), "policy_id"),
        checkpoint_sha256=digest,
        training_seed=seed,
        training_friction_range=(low, high),
        training_noise_scale=_number(
            data.get("training_noise_scale"), "training noise"
        ),
        surface_type=surface_type,
        surface_id=_text(data.get("surface_id", surface_type), "surface_id"),
        measured_friction_coefficient=friction,
        friction_measurement=method,
        automated=automated,
        schedule=scheduled,
        ta_approved_by=approver,
    )


def verify_trial_bundle(plan, cfg):
    bundle = cfg.bundle_meta or {}
    if cfg.task_name != "go2trot_staged_v2":
        raise ValueError("Research trials require a staged Go2 policy bundle")
    if bundle.get("provenance", {}).get("checkpoint_sha256") != plan.checkpoint_sha256:
        raise ValueError("Trial checkpoint_sha256 does not match the loaded bundle")


class ResearchTrial:
    """Single-use trial state shared by input, publish, and watchdog threads."""

    def __init__(self, plan, record_event):
        self.plan = plan
        self.record_event = record_event
        self._lock = Lock()
        self.status = "ready"
        self.end_reason = None
        self.started_at = None
        self.stage_index = -1
        self._stage_ends = tuple(accumulate(duration for duration, _ in plan.schedule))

    @property
    def active(self):
        return self.status in ("pending", "running")

    def request_start(self, t):
        with self._lock:
            if self.status != "ready":
                return False
            self.status = "pending"
            self.record_event(t, "trial_start_requested")
            return True

    def abort(self, t, reason):
        with self._lock:
            if not self.active:
                return False
            self._finish(t, "aborted", reason)
            return True

    def complete_manual(self, t):
        with self._lock:
            if self.plan.automated or self.status != "running":
                return False
            self._finish(t, "completed", "operator")
            return True

    def _finish(self, t, status, reason):
        self.end_reason = reason
        self.status = status
        self.record_event(t, f"trial_{status}", reason)

    def command(self, t, policy_due):
        """Return (stage index, forward speed) for automation, or None for manual."""
        with self._lock:
            if self.status == "pending" and policy_due:
                self.status = "running"
                self.started_at = t
                self.record_event(t, "trial_started")
            if self.status != "running" or not self.plan.automated:
                return None

            index = bisect_right(self._stage_ends, t - self.started_at)
            if index > self.stage_index + 1:
                self._finish(t, "aborted", "missed_stage")
                return None
            if index == len(self.plan.schedule):
                self._finish(t, "completed", "schedule_elapsed")
                return None
            if policy_due and index != self.stage_index:
                self.stage_index = index
                self.record_event(t, "stage_started", str(index))
            return self.stage_index, self.plan.schedule[self.stage_index][1]
