"""Analyze recorded Go2 hardware trials with optional synchronized external pose."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

from go2_deploy.research_trial import MAX_LOWSTATE_AGE_S, PROTOCOL

POSE_POSITION = ("x_m", "y_m", "z_m")
POSE_QUATERNION = ("qw", "qx", "qy", "qz")
COMMAND_FIELDS = ("command_vx_m_s", "command_vy_m_s", "command_yaw_rate_rad_s")
BODY_SPEED = tuple(f"base_{axis}_body_m_s" for axis in "vx vy vz".split())
WORLD_SPEED = tuple(f"base_{axis}_world_m_s" for axis in "vx vy vz".split())
WORLD_POSITION = tuple(f"base_{axis}_world_m" for axis in "xyz")
IMU_FIELDS = (
    "imu_rpy_r",
    "imu_rpy_p",
    "imu_rpy_y",
    "imu_gyro_x",
    "imu_gyro_y",
    "imu_gyro_z",
    "imu_accel_x",
    "imu_accel_y",
    "imu_accel_z",
)
METRICS = (
    "mean_forward_velocity_m_s",
    "tracking_rmse_m_s",
    "moving_tracking_rmse_m_s",
    "yaw_tracking_rmse_rad_s",
    "rise_time_s",
    "stopping_distance_m",
    "max_pitch_excursion_rad",
    "max_roll_excursion_rad",
    "publish_interval_p99_s",
    "policy_interval_p99_s",
)
MOVING_SPEED = 0.01
STOP_SPEED = 0.15
MAX_MOVING_RMSE = 0.75
MIN_TRACKING_FRACTION = 0.5
RISE_FRACTION = 0.9
FORWARD_COMMAND_TOLERANCE_M_S = 0.05


def _number(value):
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) else None


def _vector(row, fields):
    return np.array([_number(row.get(key)) for key in fields], dtype=float)


def _rows(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _true(value):
    return str(value).lower() in ("true", "1")


class ExternalPose:
    """An external rigid-body pose stream in the deployment monotonic clock."""

    def __init__(self, path, offset_s, max_gap_s):
        with path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if not {"t", *POSE_POSITION}.issubset(reader.fieldnames or ()):
                raise ValueError("External pose requires t,x_m,y_m,z_m columns")
            rows = list(reader)
        self.t = np.array([_number(row["t"]) for row in rows], dtype=float) + offset_s
        if not np.isfinite(self.t).all() or np.any(np.diff(self.t) <= 0):
            raise ValueError("External pose timestamps must be finite and increasing")
        self.position = np.array([_vector(row, POSE_POSITION) for row in rows])
        self.quaternion = np.array([_vector(row, POSE_QUATERNION) for row in rows])
        self.valid = np.array(
            [not row.get("valid") or _true(row["valid"]) for row in rows], dtype=bool
        )
        self.max_gap_s = max_gap_s

    def sample(self, t):
        missing = np.full(3, np.nan)
        if len(self.t) < 2 or t < self.t[0] or t > self.t[-1]:
            return missing, missing, missing
        high = max(1, int(np.searchsorted(self.t, t)))
        low = high - 1
        dt = self.t[high] - self.t[low]
        points = self.position[low : high + 1]
        if dt > self.max_gap_s or not (
            self.valid[low : high + 1].all() and np.isfinite(points).all()
        ):
            return missing, missing, missing

        u = max(0.0, min(1.0, (t - self.t[low]) / dt))
        world_velocity = (points[1] - points[0]) / dt
        position = points[0] + u * (points[1] - points[0])
        quats = self.quaternion[low : high + 1]
        norms = np.linalg.norm(quats, axis=1)
        if not np.isfinite(quats).all() or (norms < 1e-8).any():
            return position, world_velocity, missing

        q0, q1 = quats / norms[:, None]
        if np.dot(q0, q1) < 0:
            q1 = -q1
        q = (1 - u) * q0 + u * q1
        q /= np.linalg.norm(q)
        axis = -q[1:]
        twice_cross = 2 * np.cross(axis, world_velocity)
        body_velocity = (
            world_velocity + q[0] * twice_cross + np.cross(axis, twice_cross)
        )
        return position, world_velocity, body_velocity


def _trial_window(events):
    timed = [
        (t, event) for event in events if (t := _number(event.get("t"))) is not None
    ]
    timed.sort(key=lambda pair: pair[0])
    start = next((t for t, e in timed if e["event"] == "trial_started"), None)
    terminal = next(
        (
            (t, e)
            for t, e in timed
            if e["event"] in ("trial_completed", "trial_aborted")
            and (start is None or t >= start)
        ),
        (None, {}),
    )
    end, event = terminal
    status = (
        event["event"].removeprefix("trial_")
        if event
        else ("not_started" if start is None else "interrupted")
    )
    fell = any(
        e["event"] == "fall_observed"
        and start is not None
        and start <= t
        and (end is None or t <= end)
        for t, e in timed
    )
    return start, end, status, event.get("reason"), fell


def _intervals(control, start, end, max_gap_s):
    if start is None:
        return []
    policy = []
    for row in control:
        t = _number(row.get("t_publish"))
        if (
            row.get("state") == "CUSTOM_CTRL"
            and _true(row.get("new_policy_target"))
            and t is not None
            and t >= start
            and (end is None or t < end)
        ):
            policy.append((t, row))
    if end is not None:
        policy.append((end, None))
    intervals = []
    for (begin, row), (finish, following) in zip(policy, policy[1:]):
        step = _number(row.get("policy_step"))
        next_step = (
            _number(following.get("policy_step")) if following is not None else None
        )
        contiguous = following is None or (step is not None and next_step == step + 1)
        valid = (
            0 < finish - begin <= max_gap_s
            and contiguous
            and _true(row.get("publish_ok"))
        )
        intervals.append((begin, finish, row, valid))
    return intervals


def _aligned_samples(intervals, lowstate, pose, start, max_age_s):
    samples = []
    missing = np.full(3, np.nan)
    for begin, end, row, valid in intervals:
        position, world, body = (
            pose.sample(end) if pose is not None else (missing, missing, missing)
        )
        message = lowstate.get(row.get("lowstate_sample_id"), {})
        sensor_t = _number(row.get("lowstate_t"))
        progress_t = _number(row.get("lowstate_progress_t"))
        fresh = (
            sensor_t is not None
            and progress_t is not None
            and 0 <= begin - sensor_t <= max_age_s
            and 0 <= begin - progress_t <= max_age_s
            and _number(message.get("t")) == sensor_t
            and message.get("tick") == row.get("lowstate_tick")
        )
        command = _vector(row, COMMAND_FIELDS)
        samples.append(
            {
                "time_s": end - start,
                "command_time_s": begin - start,
                "interval_s": end - begin,
                "policy_step": row.get("policy_step"),
                "stage_index": row.get("stage_index"),
                "command_source": row.get("command_source"),
                "valid_control": bool(valid and np.isfinite(command).all()),
                "valid_imu": bool(fresh),
                **dict(zip(COMMAND_FIELDS, command, strict=True)),
                **dict(zip(WORLD_POSITION, position, strict=True)),
                **dict(zip(WORLD_SPEED, world, strict=True)),
                **dict(zip(BODY_SPEED, body, strict=True)),
                **{
                    key: _number(message.get(key)) if fresh else None
                    for key in IMU_FIELDS
                },
            }
        )
    return samples


def _stop_result(
    samples, moving, complete, maneuver, stop_duration, time_tolerance, origin
):
    if not complete or maneuver != "stand_1_stop" or not moving.any() or moving[-1]:
        return None, None
    onset = int(np.flatnonzero(moving)[-1]) + 1
    window = samples[onset:]
    elapsed = window[-1]["time_s"] - window[0]["command_time_s"]
    if elapsed < stop_duration - time_tolerance or not all(
        s["valid_control"] for s in window
    ):
        return None, None
    speed = np.array([np.linalg.norm(_vector(s, WORLD_SPEED)[:2]) for s in window])
    if not np.isfinite(speed).all():
        return None, None
    if speed[-1] > STOP_SPEED:
        return False, None

    above = np.flatnonzero(speed > STOP_SPEED)
    stop = int(above[-1]) + 1 if above.size else 0
    points = np.array(
        [origin, *[_vector(s, WORLD_POSITION) for s in window[: stop + 1]]]
    )
    distance = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1).sum()
    return True, _number(distance)


def _timing_percentile(control, start, end, field):
    values = [
        dt
        for row in control
        if row.get("state") == "CUSTOM_CTRL"
        and _true(row.get("publish_ok"))
        and (t := _number(row.get("t_publish"))) is not None
        and start is not None
        and t >= start
        and (end is None or t < end)
        and (dt := _number(row.get(field))) is not None
        and dt > 0
    ]
    return float(np.percentile(values, 99)) if values else None


def _maneuver_matched(samples, moving, schedule, duration_tolerance):
    if not samples:
        return False
    boundaries = np.r_[0, np.flatnonzero(np.diff(moving)) + 1, len(samples)]
    if len(boundaries) != len(schedule) + 1:
        return False
    for first, last, (duration, speed) in zip(
        boundaries[:-1], boundaries[1:], schedule, strict=True
    ):
        stage = samples[first:last]
        elapsed = stage[-1]["time_s"] - stage[0]["command_time_s"]
        allowed = FORWARD_COMMAND_TOLERANCE_M_S if speed else MOVING_SPEED
        if abs(elapsed - duration) > duration_tolerance or any(
            abs(s["command_vx_m_s"] - speed) > allowed
            or abs(s["command_vy_m_s"]) > MOVING_SPEED
            or abs(s["command_yaw_rate_rad_s"]) > MOVING_SPEED
            for s in stage
        ):
            return False
    return True


def trial_metrics(
    run, *, pose_path=None, offset_s=0.0, max_pose_gap_s=0.10, max_policy_gap_s=0.06
):
    metadata = json.loads((run / "meta.json").read_text())
    if (
        metadata.get("protocol") != PROTOCOL
        or metadata.get("recording_domain") != "hardware"
    ):
        raise ValueError(f"Expected hardware trial metadata in {run}")
    plan = metadata["trial"]
    control = _rows(run / "control.csv")
    source = {
        row["sample_id"]: row
        for row in _rows(run / "lowstate.csv")
        if row.get("sample_id")
    }
    start, end, status, reason, fell = _trial_window(_rows(run / "events.csv"))
    footer = run / "logging_status.json"
    try:
        log = json.loads(footer.read_text()) if footer.is_file() else {}
    except (OSError, json.JSONDecodeError):
        log = {}
    log_complete = (
        bool(log)
        and not log.get("writer_error")
        and not (log.get("dropped_rows_by_stream", {}).get("events"))
    )
    pose = (
        ExternalPose(pose_path, offset_s, max_pose_gap_s)
        if pose_path is not None
        else None
    )
    intervals = _intervals(control, start, end, max_policy_gap_s)
    samples = _aligned_samples(
        intervals,
        source,
        pose,
        start,
        metadata.get("max_lowstate_age_s", MAX_LOWSTATE_AGE_S),
    )
    commands = np.array([_vector(s, COMMAND_FIELDS) for s in samples]).reshape(-1, 3)
    body_speeds = np.array([_vector(s, BODY_SPEED) for s in samples]).reshape(-1, 3)
    valid = np.array([s["valid_control"] for s in samples], dtype=bool)
    speed = np.linalg.norm(commands[:, :2], axis=1)
    moving = speed > MOVING_SPEED
    trackable = np.isfinite(body_speeds[:, :2]).all(axis=1) & valid
    moving_valid = moving & trackable
    errors = np.linalg.norm(body_speeds[:, :2] - commands[:, :2], axis=1)

    def rmse(values):
        return float(np.sqrt(np.mean(np.square(values)))) if len(values) else None

    tracking = rmse(errors[moving_valid])
    forward = body_speeds[moving_valid, 0]
    yaw_errors = [
        s["imu_gyro_z"] - s["command_yaw_rate_rad_s"]
        for s in samples
        if s["valid_control"] and s["imu_gyro_z"] is not None
    ]
    pitch = [abs(s["imu_rpy_p"]) for s in samples if s["imu_rpy_p"] is not None]
    roll = [abs(s["imu_rpy_r"]) for s in samples if s["imu_rpy_r"] is not None]
    complete = bool(
        status == "completed"
        and samples
        and log_complete
        and not log.get("dropped_rows_by_stream", {}).get("control")
        and valid.all()
        and samples[0]["command_time_s"] <= max_policy_gap_s
    )
    maneuver_matched = complete and _maneuver_matched(
        samples, moving, plan["schedule"], max_policy_gap_s
    )

    # Match the simulated threshold and use the actual zero-command publish as
    # the position reference. Stopping requires the complete final window.
    transitions = (
        np.flatnonzero(np.r_[False, moving[1:] & ~moving[:-1]]) if samples else []
    )
    rise_time = None
    if len(transitions):
        onset = transitions[0]
        if valid[onset - 1] and valid[onset]:
            for k in range(onset, len(samples)):
                if not moving[k] or not trackable[k]:
                    break
                projected = np.dot(body_speeds[k, :2], commands[k, :2]) / speed[k]
                if projected >= RISE_FRACTION * speed[onset]:
                    rise_time = samples[k]["time_s"] - samples[onset]["command_time_s"]
                    break
    origin = np.full(3, np.nan)
    if pose is not None and moving.any() and not moving[-1]:
        stop_at = int(np.flatnonzero(moving)[-1]) + 1
        origin = pose.sample(intervals[stop_at][0])[0]
    stopped, distance = _stop_result(
        samples,
        moving,
        complete,
        plan["maneuver"],
        plan["schedule"][-1][0],
        max_policy_gap_s,
        origin,
    )

    tracking_passed = None
    if maneuver_matched and moving.any() and trackable[moving].all():
        projected = np.sum(body_speeds[moving, :2] * commands[moving, :2], axis=1)
        projected /= speed[moving]
        tracking_passed = bool(
            tracking <= MAX_MOVING_RMSE
            and projected.mean() >= MIN_TRACKING_FRACTION * speed[moving].mean()
        )
    survived = (
        False if fell else (True if status == "completed" and log_complete else None)
    )
    stop_required = plan["maneuver"] == "stand_1_stop"
    success = False if fell else None
    if (
        survived
        and tracking_passed is not None
        and (not stop_required or stopped is not None)
    ):
        success = tracking_passed and (not stop_required or stopped)

    return {
        "recording_domain": "hardware",
        "trial_id": metadata["trial_id"],
        "trial_number": plan["trial_number"],
        "trial_status": status,
        "termination_reason": reason,
        "survived": survived,
        "fall_observed": fell,
        "success": success,
        "tracking_passed": tracking_passed,
        "stopping_passed": stopped,
        "recording_complete": complete,
        "command_profile_matched": maneuver_matched,
        "pose_source": str(pose_path) if pose_path is not None else None,
        "recorded_intervals": len(samples),
        "valid_control_intervals": int(valid.sum()),
        "tracking_samples": int(trackable.sum()),
        "moving_tracking_samples": int(moving_valid.sum()),
        "imu_samples": sum(s["valid_imu"] for s in samples),
        "control_rows_dropped": log.get("dropped_rows_by_stream", {}).get("control"),
        "lowstate_rows_dropped": log.get("dropped_rows_by_stream", {}).get("lowstate"),
        "policy_id": plan["policy_id"],
        "checkpoint_sha256": plan["checkpoint_sha256"],
        "policy_sha256": metadata.get("policy_sha256"),
        "training_seed": plan["training_seed"],
        "training_friction_min": plan["training_friction_range"][0],
        "training_friction_max": plan["training_friction_range"][1],
        "training_noise_scale": plan["training_noise_scale"],
        "surface_type": plan["surface_type"],
        "surface_id": plan["surface_id"],
        "measured_friction_coefficient": plan["measured_friction_coefficient"],
        "friction_measurement": plan["friction_measurement"],
        "maneuver": plan["maneuver"],
        "command_mode": "automated" if plan["automated"] else "manual",
        "schedule": json.dumps(plan["schedule"], separators=(",", ":")),
        "mean_forward_velocity_m_s": float(forward.mean()) if len(forward) else None,
        "tracking_rmse_m_s": rmse(errors[trackable]),
        "moving_tracking_rmse_m_s": tracking,
        "yaw_tracking_rmse_rad_s": rmse(yaw_errors),
        "rise_time_s": rise_time,
        "stopping_distance_m": distance,
        "max_pitch_excursion_rad": max(pitch, default=None),
        "max_roll_excursion_rad": max(roll, default=None),
        "publish_interval_p99_s": _timing_percentile(
            control, start, end, "publish_interval_s"
        ),
        "policy_interval_p99_s": _timing_percentile(
            control, start, end, "policy_interval_s"
        ),
    }, samples


def _write_table(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: None
                    if isinstance(value, (float, np.floating))
                    and not math.isfinite(value)
                    else value
                    for key, value in row.items()
                }
            )


def run_metrics(
    input_dir,
    output_dir,
    *,
    pose_csv=None,
    offset_s=0.0,
    max_pose_gap_s=0.10,
    max_policy_gap_s=0.06,
):
    for label, gap in (("pose", max_pose_gap_s), ("policy", max_policy_gap_s)):
        if not math.isfinite(gap) or gap <= 0:
            raise ValueError(f"Maximum {label} gap must be finite and positive")
    if not math.isfinite(offset_s):
        raise ValueError("Pose clock offset must be finite")
    if not input_dir.is_dir():
        raise ValueError(f"Capture directory does not exist: {input_dir}")
    runs = (
        [input_dir]
        if (input_dir / "meta.json").is_file()
        else sorted(
            path.parent
            for path in input_dir.rglob("meta.json")
            if json.loads(path.read_text()).get("protocol") == PROTOCOL
        )
    )
    if not runs:
        raise ValueError(f"No hardware research captures in {input_dir}")
    if pose_csv is not None and len(runs) != 1:
        raise ValueError("--pose-csv requires one capture directory")

    records, traces = [], []
    for run in runs:
        pose_path = pose_csv
        if pose_path is None and (run / "external_pose.csv").is_file():
            pose_path = run / "external_pose.csv"
        result, samples = trial_metrics(
            run,
            pose_path=pose_path,
            offset_s=offset_s,
            max_pose_gap_s=max_pose_gap_s,
            max_policy_gap_s=max_policy_gap_s,
        )
        records.append(result)
        traces.append(samples)

    group_fields = (
        "recording_domain",
        "policy_id",
        "checkpoint_sha256",
        "policy_sha256",
        "training_seed",
        "training_friction_min",
        "training_friction_max",
        "training_noise_scale",
        "surface_type",
        "surface_id",
        "measured_friction_coefficient",
        "friction_measurement",
        "maneuver",
        "command_mode",
        "schedule",
    )
    groups = defaultdict(list)
    for record in records:
        key = tuple(record[field] for field in group_fields)
        groups[key].append(record)
    summary = []
    for key, group in groups.items():
        row = dict(zip(group_fields, key, strict=True))
        scored = [r["success"] for r in group if r["success"] is not None]
        row.update(
            trials=len(group),
            scored_trials=len(scored),
            successes=sum(scored),
            success_rate=sum(scored) / len(group)
            if len(scored) == len(group)
            else None,
        )
        for metric in METRICS:
            values = [record[metric] for record in group if record[metric] is not None]
            row[f"mean_{metric}"] = float(np.mean(values)) if values else None
            row[f"std_{metric}"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else None
            )
            row[f"n_{metric}"] = len(values)
        summary.append(row)

    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "timeseries").mkdir()
    for index, (record, samples) in enumerate(zip(records, traces, strict=True)):
        relative = f"timeseries/trial_{index:04d}.csv"
        record["timeseries"] = relative if samples else None
        if samples:
            _write_table(output_dir / relative, samples, list(samples[0]))
    _write_table(output_dir / "per_trial.csv", records, list(records[0]))
    _write_table(output_dir / "summary.csv", summary, list(summary[0]))
    (output_dir / "metrics_metadata.json").write_text(
        json.dumps(
            {
                "protocol": f"{PROTOCOL}-metrics",
                "recording_domain": "hardware",
                "captures": [str(run) for run in runs],
                "pose_time_offset_s": offset_s,
                "max_pose_gap_s": max_pose_gap_s,
                "max_policy_gap_s": max_policy_gap_s,
                "moving_command_m_s": MOVING_SPEED,
                "stop_speed_m_s": STOP_SPEED,
                "rise_fraction": RISE_FRACTION,
                "max_moving_rmse_m_s": MAX_MOVING_RMSE,
                "min_tracking_fraction": MIN_TRACKING_FRACTION,
                "forward_command_tolerance_m_s": FORWARD_COMMAND_TOLERANCE_M_S,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--pose-csv", type=Path, help="External pose for a single capture"
    )
    parser.add_argument(
        "--pose-time-offset-s",
        type=float,
        default=0.0,
        help="Add to external pose clock",
    )
    parser.add_argument("--max-pose-gap-s", type=float, default=0.10)
    parser.add_argument("--max-policy-gap-s", type=float, default=0.06)
    args = parser.parse_args()
    try:
        records = run_metrics(
            args.input_dir,
            args.output_dir,
            pose_csv=args.pose_csv,
            offset_s=args.pose_time_offset_s,
            max_pose_gap_s=args.max_pose_gap_s,
            max_policy_gap_s=args.max_policy_gap_s,
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Wrote metrics for {len(records)} hardware trials to {args.output_dir}")


if __name__ == "__main__":
    main()
