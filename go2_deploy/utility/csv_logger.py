import csv
import json
import os
import queue
from threading import Thread
import time
from datetime import datetime, timezone

from go2_deploy.research_trial import MAX_LOWSTATE_AGE_S, PROTOCOL

REMOTE_BUTTONS = [
    "L1",
    "L2",
    "R1",
    "R2",
    "A",
    "B",
    "X",
    "Y",
    "Up",
    "Down",
    "Left",
    "Right",
    "Select",
    "Start",
    "F1",
    "F3",
]

# Producers drop rows rather than waiting for disk or for queue capacity.
QUEUE_MAXSIZE = 20000
EVENT_QUEUE_MAXSIZE = 256
FLUSH_INTERVAL = 1.0
EVENT_COLUMNS = ("t", "event", "reason", "state")

RESEARCH_CONTROL_COLUMNS = (
    "t_publish",
    "publish_seq",
    "publish_interval_s",
    "publish_ok",
    "policy_step",
    "new_policy_target",
    "policy_interval_s",
    "lowstate_sample_id",
    "lowstate_t",
    "lowstate_tick",
    "lowstate_progress_t",
    "command_vx_m_s",
    "command_vy_m_s",
    "command_yaw_rate_rad_s",
    "command_source",
    "trial_status",
    "stage_index",
    "phase_used_rad",
    "gait_frequency_hz",
    "gait_reference_blend",
)


def _numbered(prefix, count):
    return [f"{prefix}_{i}" for i in range(count)]


def _values(obj, name, count):
    values = getattr(obj, name, None)
    return values if values is not None and len(values) == count else (None,) * count


def new_run_dir(log_root="logs/deploy"):
    """Create a unique timestamped capture directory."""
    directory = os.path.join(log_root, datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f"))
    os.makedirs(directory, exist_ok=False)
    return directory


class _Stream:
    def __init__(self, path, header):
        self.file = open(path, "w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        self.writer.writerow(header)


class CSVLogger:
    """Queue numeric snapshots for the background CSV writer."""

    def __init__(
        self, main_controller, log_root="logs/deploy", run_dir=None, plan=None
    ):
        self.main_controller = main_controller
        cfg = main_controller.cfg
        self.plan = plan
        self.start_monotonic = time.monotonic()
        start_wall = datetime.now(timezone.utc)
        self.run_dir = run_dir if run_dir is not None else new_run_dir(log_root)
        self.obs_columns = [
            column
            for obs in cfg.obs_vector
            for column in _numbered("obs_" + obs, cfg.obs_sizes[obs])
        ]
        headers = {
            "lowstate": self._lowstate_header(),
            "sportmodestate": self._sportmodestate_header(),
            "control": self._control_header(),
        }
        if plan is not None:
            headers["events"] = EVENT_COLUMNS
        self.streams = {
            key: _Stream(os.path.join(self.run_dir, f"{key}.csv"), header)
            for key, header in headers.items()
        }
        self._last_times = {}
        self._publish_seq = 0

        metadata = {
            "start_wall_clock": start_wall.isoformat(),
            "start_monotonic": self.start_monotonic,
            "task_name": cfg.task_name,
            "ctrl_freq": cfg.ctrl_freq,
            "kp": cfg.kp,
            "kd": cfg.kd,
            "exp_moving_avg": cfg.exp_moving_avg,
            "ema_smoothing_factor": cfg.ema_smoothing_factor,
            "obs_vector": list(cfg.obs_vector),
            "policy_bundle": cfg.bundle_meta,
            "policy_run_dir": cfg.run_dir,
        }
        if plan is not None:
            metadata.update(
                protocol=PROTOCOL,
                recording_domain="hardware",
                trial_id=os.path.basename(self.run_dir),
                trial=plan.metadata(),
                policy_sha256=(cfg.bundle_meta or {}).get("policy_sha256"),
                max_lowstate_age_s=MAX_LOWSTATE_AGE_S,
            )
        self._write_json("meta.json", metadata)

        self.queue = queue.Queue(maxsize=QUEUE_MAXSIZE)
        self.event_queue = queue.Queue(maxsize=EVENT_QUEUE_MAXSIZE)
        self.dropped_by_stream = dict.fromkeys(self.streams, 0)
        self._last_flush_time = time.monotonic()
        self._closed = False
        self.writer_error = None
        self.writer_thread = Thread(
            target=self._writer_loop, name="go2-csv-writer", daemon=True
        )
        self.writer_thread.start()

    def _write_json(self, name, metadata):
        with open(os.path.join(self.run_dir, name), "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2)

    def _lowstate_header(self):
        header = [
            "t",
            "state",
            "tick",
            "crc",
            "imu_quat_w",
            "imu_quat_x",
            "imu_quat_y",
            "imu_quat_z",
            "imu_gyro_x",
            "imu_gyro_y",
            "imu_gyro_z",
            "imu_accel_x",
            "imu_accel_y",
            "imu_accel_z",
            "imu_rpy_r",
            "imu_rpy_p",
            "imu_rpy_y",
        ]
        for i in range(12):
            header += [
                f"motor{i}_q",
                f"motor{i}_dq",
                f"motor{i}_ddq",
                f"motor{i}_tau_est",
                f"motor{i}_temperature",
            ]
        header += _numbered("foot_force", 4)
        header += ["power_v", "power_a"]
        header += ["Lx", "Ly", "Rx", "Ry", "lin_vel_x", "lin_vel_y", "yaw_vel"]
        header += REMOTE_BUTTONS
        if self.plan is not None:
            header += ["sample_id", "host_interval_s"] + _numbered("foot_force_est", 4)
        return header

    def _sportmodestate_header(self):
        header = (
            [
                "t",
                "state",
                "stamp_sec",
                "stamp_nanosec",
                "error_code",
                "mode",
                "progress",
                "gait_type",
                "body_height",
                "foot_raise_height",
                "position_x",
                "position_y",
                "position_z",
                "velocity_x",
                "velocity_y",
                "velocity_z",
                "yaw_speed",
            ]
            + _numbered("foot_force", 4)
            + ["imu_rpy_r", "imu_rpy_p", "imu_rpy_y"]
            + _numbered("foot_position_body", 12)
            + _numbered("foot_speed_body", 12)
        )
        if self.plan is not None:
            header += ["host_interval_s"]
        return header

    def _control_header(self):
        # action_* is the scaled residual. The staged policy bypasses the EMA.
        header = (
            ["t", "state", "phase"]
            + self.obs_columns
            + _numbered("action", 12)
            + _numbered("smoothed_action", 12)
            + _numbered("lowcmd_q", 12)
            + ["kp", "kd", "kp_mult", "kd_mult"]
        )
        if self.plan is not None:
            header += list(RESEARCH_CONTROL_COLUMNS) + _numbered("raw_action", 12)
        return header

    def log_lowstate(self, t, msg, remote_controller, sample_id=None):
        imu = getattr(msg, "imu_state", None)
        row = [
            t,
            self.main_controller._state.name,
            getattr(msg, "tick", None),
            getattr(msg, "crc", None),
            *_values(imu, "quaternion", 4),
            *_values(imu, "gyroscope", 3),
            *_values(imu, "accelerometer", 3),
            *_values(imu, "rpy", 3),
        ]
        motors = getattr(msg, "motor_state", None)
        for i in range(12):
            motor = motors[i] if motors is not None and len(motors) > i else None
            row += [
                getattr(motor, name, None)
                for name in ("q", "dq", "ddq", "tau_est", "temperature")
            ]
        row += list(_values(msg, "foot_force", 4))
        row += [getattr(msg, "power_v", None), getattr(msg, "power_a", None)]
        row += [
            remote_controller.Lx,
            remote_controller.Ly,
            remote_controller.Rx,
            remote_controller.Ry,
            remote_controller.lin_vel_x,
            remote_controller.lin_vel_y,
            remote_controller.yaw_vel,
        ]
        # The remote decoder reuses these lists for the next packet.
        row += [list(getattr(remote_controller, button)) for button in REMOTE_BUTTONS]
        if self.plan is not None:
            row += [sample_id, self._interval("lowstate", t)]
            row += list(_values(msg, "foot_force_est", 4))
        self._enqueue("lowstate", row)

    def log_sportmodestate(self, t, msg):
        stamp = getattr(msg, "stamp", None)
        row = [
            t,
            self.main_controller._state.name,
            getattr(stamp, "sec", None),
            getattr(stamp, "nanosec", None),
            getattr(msg, "error_code", None),
            getattr(msg, "mode", None),
            getattr(msg, "progress", None),
            getattr(msg, "gait_type", None),
            getattr(msg, "body_height", None),
            getattr(msg, "foot_raise_height", None),
            *_values(msg, "position", 3),
            *_values(msg, "velocity", 3),
            getattr(msg, "yaw_speed", None),
            *_values(msg, "foot_force", 4),
            *_values(getattr(msg, "imu_state", None), "rpy", 3),
            *_values(msg, "foot_position_body", 12),
            *_values(msg, "foot_speed_body", 12),
        ]
        if self.plan is not None:
            row.append(self._interval("sportmodestate", t))
        self._enqueue("sportmodestate", row)

    def log_control(self, t, obs, action, smoothed_action, lowcmd, *, research=None):
        cfg = self.main_controller.cfg
        sample = research or {}
        row = [
            t,
            sample.get("state", self.main_controller._state.name),
            getattr(self.main_controller, "phase", ""),
        ]
        row += obs.tolist() if obs is not None else [None] * len(self.obs_columns)
        row += action.tolist() if action is not None else [None] * 12
        row += smoothed_action.tolist() if smoothed_action is not None else [None] * 12
        row += [lowcmd.motor_cmd[i].q for i in range(12)]
        row += [
            cfg.kp,
            cfg.kd,
            self.main_controller.kp_mult,
            self.main_controller.kd_mult,
        ]
        if self.plan is not None:
            if "t_publish" in sample:
                t_publish = sample["t_publish"]
                self._publish_seq += 1
                sample["publish_seq"] = self._publish_seq
                sample["publish_interval_s"] = self._interval("publish", t_publish)
                if sample.get("new_policy_target"):
                    sample["policy_interval_s"] = self._interval("policy", t_publish)
            row += [sample.get(key) for key in RESEARCH_CONTROL_COLUMNS]
            raw = sample.get("raw_action")
            row += raw.tolist() if raw is not None else [None] * 12
        self._enqueue("control", row)

    def log_event(self, t, event, reason=""):
        if self.plan is not None:
            self._enqueue(
                "events", (t, event, reason, self.main_controller._state.name)
            )

    def _interval(self, stream, t):
        last = self._last_times.get(stream)
        self._last_times[stream] = t
        return None if last is None else t - last

    @property
    def dropped_rows(self):
        return sum(self.dropped_by_stream.values())

    def _enqueue(self, stream, row):
        if self._closed or self.writer_error is not None:
            return
        target = self.event_queue if stream == "events" else self.queue
        try:
            target.put_nowait((stream, row))
        except queue.Full:
            self.dropped_by_stream[stream] += 1

    def _writer_loop(self):
        try:
            while not self._closed or not (
                self.queue.empty() and self.event_queue.empty()
            ):
                try:
                    stream, row = self.event_queue.get_nowait()
                except queue.Empty:
                    try:
                        stream, row = self.queue.get(timeout=0.05)
                    except queue.Empty:
                        self._flush_if_due()
                        continue
                self.streams[stream].writer.writerow(row)
                self._flush_if_due()
        except OSError as exc:
            self.writer_error = str(exc)
        finally:
            for stream in self.streams.values():
                try:
                    stream.file.close()
                except OSError as exc:
                    self.writer_error = str(exc)
            if self.plan is not None:
                try:
                    self._write_json(
                        "logging_status.json",
                        {
                            "dropped_rows_by_stream": self.dropped_by_stream,
                            "writer_error": self.writer_error,
                        },
                    )
                except OSError as exc:
                    self.writer_error = str(exc)

    def _flush_if_due(self):
        t = time.monotonic()
        if t < self._last_flush_time + FLUSH_INTERVAL:
            return
        for stream in self.streams.values():
            stream.file.flush()
        self._last_flush_time = t

    def close(self):
        # Called at shutdown. Only the writer owns the open streams.
        self._closed = True
        self.writer_thread.join(timeout=1.0)
        return not self.writer_thread.is_alive()
