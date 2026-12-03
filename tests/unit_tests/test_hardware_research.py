"""Hardware research capture, scheduling, and metrics tests without SDK or DDS."""

import csv
import json
import math
import runpy
import struct
import sys
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from go2_deploy.deploy_config import DeployConfig
from go2_deploy.hardware_metrics import ExternalPose, run_metrics
from go2_deploy.research_trial import (
    MANEUVERS,
    PROTOCOL,
    ResearchTrial,
    parse_trial_plan,
    verify_trial_bundle,
)
from go2_deploy.rl_controller import RLController
from go2_deploy.state import State
from go2_deploy.utility import csv_logger
from go2_deploy.utility.deploy_utility import PolicyTargetCycle
from go2_deploy.utility.import_custom_impl import load_custom_impl


def manifest(maneuver, schedule=None):
    return {
        "trial_number": 1,
        "maneuver": maneuver,
        "policy_id": "baseline_42",
        "checkpoint_sha256": "a" * 64,
        "training_seed": 42,
        "training_friction_range": [1.25, 1.25],
        "training_noise_scale": 0,
        "surface_type": "test surface",
        "measured_friction_coefficient": 0.8,
        "friction_measurement": "Synthetic fixture",
        "ta_approval": {
            "approved_by": "mock TA",
            "schedule": [list(stage) for stage in (schedule or MANEUVERS[maneuver])],
        },
    }


def read_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def write_rows(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class FakeThread:
    def __init__(self, **_):
        self.running = False

    def Start(self):
        self.running = True

    def IsAlive(self):
        return self.running

    def Wait(self):
        self.running = False


@pytest.fixture
def runtime(monkeypatch):
    imports = {
        "go2_deploy.utility.thread": {"RecurrentThread": FakeThread},
        "unitree_sdk2py.core": {"channel": None},
        "unitree_sdk2py.core.channel": {
            "ChannelPublisher": None,
            "ChannelSubscriber": None,
            "ChannelFactoryInitialize": None,
        },
        "unitree_sdk2py.idl.unitree_go.msg.dds_": {
            "LowCmd_": None,
            "LowState_": None,
            "SportModeState_": None,
        },
        "unitree_sdk2py.go2.sport.sport_client": {"SportClient": None},
        "unitree_sdk2py.comm.motion_switcher.motion_switcher_client": {
            "MotionSwitcherClient": None,
        },
        "unitree_sdk2py.utils.crc": {"CRC": None},
    }
    for module, attrs in imports.items():
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(**attrs))
    remote = runpy.run_module("go2_deploy.unitree_remote_controller")
    monkeypatch.setitem(
        sys.modules,
        "go2_deploy.unitree_remote_controller",
        SimpleNamespace(
            UnitreeRemoteController=remote["UnitreeRemoteController"],
            RCHandler=remote["RCHandler"],
        ),
    )
    return runpy.run_module("go2_deploy.main_controller")


class Rig:
    def __init__(self, runtime, plan, folder):
        main_type = runtime["MainController"]
        self.main = main = main_type.__new__(main_type)
        self.clock = 100.0
        self.folder = folder
        self.writes = []
        self.observations = []
        self.before_inference = lambda: None
        self.publish_ok = True
        mode = SimpleNamespace(name="")
        main_type._control_loop.__globals__["time"] = SimpleNamespace(
            monotonic=lambda: self.clock, sleep=lambda _: None
        )

        cfg = DeployConfig(load_custom_impl("go2trot_staged_v2"))
        cfg.bundle_meta = {
            "policy_sha256": "b" * 64,
            "provenance": {"checkpoint_sha256": "a" * 64},
        }
        verify_trial_bundle(plan, cfg)
        main.cfg = cfg
        main._state = State.CUSTOM_CTRL
        main._estop_flag = main._shutdown_flag = main._recovery_flag = False
        main._custom_ctrl_flag = main._intermediate_flag = main.shut_down = False
        main.kp_mult = main.kd_mult = 1.0
        main.obs_vec_size = cfg.obs_dim()
        main.rl_controller = RLController(cfg, self._actor)
        main.remote_controller = runtime["UnitreeRemoteController"](cfg)
        main.rc_handler = runtime["RCHandler"](main)
        main._init_buffers()
        main._init_custom_buffers()
        main._research_ready = True
        main._policy_cycle = PolicyTargetCycle(cfg, capture=True)
        main._reset_policy_cycle = True
        main._create_lowcmd_thread()
        main.lowcmd_thread.Start()
        main.motion_switcher_client = SimpleNamespace(
            ReleaseMode=lambda: setattr(mode, "name", ""),
            SelectMode=lambda name: setattr(mode, "name", name),
            CheckMode=lambda: (0, {"name": mode.name}),
        )
        main.sport_client = SimpleNamespace(RecoveryStand=lambda: 0)
        main.default_lowcmd = SimpleNamespace(
            motor_cmd=[SimpleNamespace(q=0.0, kp=0.0, kd=0.0) for _ in range(12)]
        )
        main.lowcmd_publisher = SimpleNamespace(Write=self._publish)
        main.crc = SimpleNamespace(Crc=lambda _: 0)
        main.csv_logger = csv_logger.CSVLogger(main, run_dir=folder, plan=plan)
        main.research_trial = ResearchTrial(plan, main.csv_logger.log_event)
        self.tick = 0

    def _actor(self, obs):
        self.observations.append(obs.clone())
        self.before_inference()
        return torch.full((12,), 0.5)

    def _publish(self, lowcmd):
        self.writes.append((self.clock, [motor.q for motor in lowcmd.motor_cmd]))
        return self.publish_ok

    def receive(self, t, *, joystick=0.0, tick=None, buttons=()):
        self.clock = t
        self.tick = self.tick + 1 if tick is None else tick
        remote = bytearray(40)
        struct.pack_into("<f", remote, 20, joystick)
        for button in buttons:
            remote[3] |= 1 << "ABXY".index(button)
        message = SimpleNamespace(
            wireless_remote=remote,
            tick=self.tick,
            imu_state=SimpleNamespace(
                quaternion=[1.0, 0.0, 0.0, 0.0],
                gyroscope=[0.1, -0.2, 0.3],
                rpy=[0.12, -0.2, 0.0],
            ),
            motor_state=[
                SimpleNamespace(q=q, dq=0.1)
                for q in self.main.cfg.default_dof_pos.tolist()
            ],
            foot_force=[100, 101, 102, 103],
        )
        self.main._on_lowstate_msg(message)

    def seed(self):
        self.receive(99.98, tick=2**32 - 1)
        self.receive(99.99, tick=0)

    def tick_control(self, t, **kwargs):
        self.receive(t, **kwargs)
        self.main._control_loop()

    def close(self):
        assert self.main.csv_logger.close()


@pytest.fixture
def rig_factory(runtime, tmp_path):
    rigs = []

    def create(maneuver="stand_1_stop", *, automated=True, schedule=None):
        folder = tmp_path / f"session_{len(rigs)}"
        folder.mkdir()
        plan = parse_trial_plan(manifest(maneuver, schedule), automated=automated)
        rig = Rig(runtime, plan, folder)
        rigs.append(rig)
        return rig

    yield create
    for rig in rigs:
        rig.close()


def test_automation_opt_in_and_approval_binds_schedule_and_policy():
    data = manifest("steady_1p0")
    data.pop("ta_approval")
    assert parse_trial_plan(data).automated is False
    with pytest.raises(ValueError, match="TA-approved"):
        parse_trial_plan(data, automated=True)
    data["ta_approval"] = {"approved_by": "mock TA", "schedule": [[4, 1.2]]}
    with pytest.raises(ValueError, match="exceeds"):
        parse_trial_plan(data, automated=True)
    data["ta_approval"]["schedule"] = [[5, 1.0]]
    with pytest.raises(ValueError, match="exceeds"):
        parse_trial_plan(data, automated=True)
    data["ta_approval"]["schedule"] = [[2, 0.5]]
    plan = parse_trial_plan(data, automated=True)
    assert plan.schedule == ((2.0, 0.5),)
    cfg = SimpleNamespace(task_name="go2trot_staged_v2", bundle_meta={})
    with pytest.raises(ValueError, match="does not match"):
        verify_trial_bundle(plan, cfg)


def test_remote_b_requests_automated_start_on_rising_edge(rig_factory):
    rig = rig_factory("steady_0p5")
    rig.seed()
    main = rig.main
    start = Mock(wraps=main.request_trial_start)
    main.request_trial_start = start

    rig.receive(100, buttons=("B",))
    start.assert_called_once_with()
    assert main.research_trial.status == "pending"

    rig.tick_control(100.01, buttons=("B",))
    start.assert_called_once_with()
    assert main.research_trial.status == "running"
    assert main.last_command.tolist() == [0.5, 0.0, 0.0]

    rig.receive(100.02)
    rig.receive(100.03, buttons=("B",))
    assert start.call_count == 2
    rig.close()
    events = read_rows(rig.folder / "events.csv")
    assert sum(row["event"] == "trial_start_requested" for row in events) == 1


@pytest.mark.parametrize(
    "blocker", ["recovery", "handoff", "joystick", "stale", "held_x"]
)
def test_remote_b_respects_start_checks(rig_factory, blocker):
    rig = rig_factory("steady_1p0")
    rig.seed()
    main = rig.main
    t = 100
    packet = {"buttons": ("B",)}
    if blocker == "recovery":
        main._state = State.RECOVERY
    elif blocker == "handoff":
        main._research_ready = False
    elif blocker == "joystick":
        packet["joystick"] = 0.25
    elif blocker == "stale":
        t = 100.2
        packet["tick"] = rig.tick
    elif blocker == "held_x":
        main.remote_controller.X[0] = 1
        packet["buttons"] = ("B", "X")

    rig.receive(t, **packet)
    assert main.research_trial.status == "ready"


@pytest.mark.parametrize("button", ["A", "X"])
def test_remote_a_and_x_take_priority_over_b(rig_factory, button):
    rig = rig_factory("steady_0p5")
    rig.seed()
    main = rig.main
    start = Mock(wraps=main.request_trial_start)
    main.request_trial_start = start

    rig.receive(100, buttons=(button, "B"))
    start.assert_not_called()
    assert main.research_trial.status == "ready"
    assert main._custom_ctrl_flag == (button == "A")
    assert main._estop_flag == (button == "X")


@pytest.mark.parametrize("maneuver", tuple(MANEUVERS))
def test_maneuvers_publish_exact_simulation_schedule_after_operator_start(
    rig_factory, maneuver
):
    rig = rig_factory(maneuver)
    main = rig.main
    assert not main.request_trial_start()
    rig.seed()
    rig.tick_control(99.999)
    assert main.research_trial.status == "ready"
    assert rig.observations[-1][6:9].tolist() == [0, 0, 0]
    assert main.request_trial_start()
    assert not main.request_trial_start()
    total = sum(t for t, _ in MANEUVERS[maneuver])
    for i in range(round(100 * total) + 4):
        rig.tick_control(100 + i / 100)
    assert main.research_trial.status == "completed"
    assert not main.request_trial_start()
    rig.receive(100 + total + 0.05, buttons=("B",))
    assert main.research_trial.status == "completed"
    rig.close()
    records = read_rows(rig.folder / "control.csv")
    policy = [
        row
        for row in records
        if row["command_source"] == "script" and row["new_policy_target"] == "True"
    ]
    counts = [
        sum(
            row["stage_index"] == str(index)
            and float(row["command_vx_m_s"]) == speed
            and float(row["command_vy_m_s"])
            == float(row["command_yaw_rate_rad_s"])
            == 0
            for row in policy
        )
        for index, (_, speed) in enumerate(MANEUVERS[maneuver])
    ]
    assert counts == [round(duration * 50) for duration, _ in MANEUVERS[maneuver]]
    assert len(policy) == sum(counts)
    assert any(
        row["command_source"] == "script"
        and row["raw_action_0"] == ""
        and row["new_policy_target"] == "False"
        for row in records
    )
    assert float(policy[0]["raw_action_0"]) == 0.5
    assert float(policy[0]["action_0"]) == pytest.approx(0.1)
    assert float(policy[0]["lowcmd_q_0"]) == pytest.approx(0.1)
    speed_rows = [row for row in policy if float(row["command_vx_m_s"]) > 0]
    assert float(speed_rows[0]["gait_reference_blend"]) == pytest.approx(0.018176)
    assert float(speed_rows[0]["phase_used_rad"]) >= 0
    assert float(policy[1]["policy_interval_s"]) == pytest.approx(0.02)
    assert float(records[-1]["command_vx_m_s"]) == 0
    assert read_rows(rig.folder / "events.csv")[-1]["event"] == "trial_completed"
    low = read_rows(rig.folder / "lowstate.csv")
    assert low[1]["host_interval_s"] != ""
    assert low[-1]["imu_accel_z"] == low[-1]["foot_force_est_0"] == ""
    assert low[-1]["foot_force_0"] == "100"
    assert {row["sample_id"] for row in low}.issuperset(
        row["lowstate_sample_id"] for row in policy
    )


def test_manual_research_starts_with_keyboard_and_records_joystick(
    rig_factory, monkeypatch
):
    rig = rig_factory("steady_0p5", automated=False)
    rig.seed()
    rig.receive(100, buttons=("B",))
    assert rig.main.research_trial.status == "ready"

    keyboard = runpy.run_module("go2_deploy.keyboard_handler")["KeyboardHandler"]
    monkeypatch.setattr("builtins.input", lambda: "t")
    keyboard(rig.main)._process_input()
    assert rig.main.research_trial.status == "pending"

    rig.tick_control(100.01, joystick=0.25)
    assert rig.main.complete_trial()
    assert not rig.main.request_trial_start()
    rig.close()
    row = read_rows(rig.folder / "control.csv")[0]
    assert float(row["command_vx_m_s"]) == 0.25 and row["command_source"] == "joystick"
    events = read_rows(rig.folder / "events.csv")
    assert events[-1]["event"] == "trial_completed"
    assert events[-1]["reason"] == "operator"


@pytest.mark.parametrize(
    "interruption",
    ["cancel", "joystick", "stale", "stale_override", "fall", "estop", "write"],
)
def test_safety_interruptions_latch_and_do_not_restart(rig_factory, interruption):
    rig = rig_factory("steady_0p5")
    rig.seed()
    main = rig.main
    assert main.request_trial_start()
    rig.tick_control(100)
    assert len(rig.writes) == 1
    if interruption == "cancel":
        assert main.cancel_trial()
        rig.tick_control(100.01)
    elif interruption == "joystick":
        rig.tick_control(100.01, joystick=0.25)
    elif interruption == "stale":
        rig.tick_control(100.12, tick=rig.tick)
    elif interruption == "stale_override":
        rig.tick_control(100.12, tick=rig.tick, joystick=0.25)
    elif interruption == "fall":
        assert main.report_fall()
        rig.tick_control(100.01)
    elif interruption == "estop":
        rig.tick_control(100.01, buttons=("X",))
    else:
        rig.publish_ok = False
        rig.tick_control(100.01)
    assert main.research_trial.status == "aborted"
    assert not main.request_trial_start()
    stops = interruption in ("stale", "stale_override", "fall", "estop", "write")
    assert main._estop_flag == stops
    if stops and interruption != "write":
        assert len(rig.writes) == 1
    if stops:
        main._watchdog_loop()
        main.switch_to_custom_controller()
        rig.receive(100.13)
        assert not main.request_trial_start()
    rig.receive(100.14, buttons=("B",))
    assert main.research_trial.status == "aborted"
    rig.close()
    events = read_rows(rig.folder / "events.csv")
    assert sum(event["event"] == "trial_started" for event in events) == 1
    assert "trial_aborted" in [event["event"] for event in events]
    assert ("fall_observed" in [event["event"] for event in events]) == (
        interruption == "fall"
    )
    if stops:
        assert "emergency_stop_activated" in [event["event"] for event in events]
    if interruption in ("cancel", "joystick"):
        row = read_rows(rig.folder / "control.csv")[-1]
        assert row["command_source"] == "joystick"
        assert (
            float(row["command_vx_m_s"])
            == {"cancel": 0.0, "joystick": 0.25}[interruption]
        )
        assert row["new_policy_target"] == "True"


def test_cancellation_during_inference_prevents_scripted_publish(rig_factory):
    rig = rig_factory("steady_1p0")
    rig.seed()
    assert rig.main.request_trial_start()
    rig.before_inference = rig.main.cancel_trial
    rig.tick_control(100)
    assert rig.main.research_trial.status == "aborted"
    assert not rig.writes


@pytest.mark.parametrize("fault", ["stale_policy_sample", "missed_stage"])
def test_old_policy_samples_and_skipped_stages_abort_automation(rig_factory, fault):
    rig = rig_factory()
    rig.seed()
    assert rig.main.request_trial_start()
    if fault == "stale_policy_sample":
        rig.before_inference = lambda: setattr(rig, "clock", rig.clock + 0.15)
        rig.tick_control(100)
        assert not rig.writes
    else:
        rig.tick_control(100)
        rig.tick_control(104.2)
        assert len(rig.writes) == 1
    assert rig.main._estop_flag
    assert rig.main.research_trial.status == "aborted"
    rig.close()
    events = read_rows(rig.folder / "events.csv")
    assert fault in [
        row["reason"] for row in events if row["event"] == "emergency_stop_requested"
    ]


def test_stalled_writer_sheds_telemetry_keeps_events_and_never_waits(
    rig_factory, monkeypatch
):
    monkeypatch.setattr(csv_logger, "QUEUE_MAXSIZE", 1)
    rig = rig_factory("steady_0p5")
    log = rig.main.csv_logger
    stream = log.streams["lowstate"]
    writer = stream.writer
    entered, release = Event(), Event()

    def slow_write(row):
        entered.set()
        assert release.wait(4)
        writer.writerow(row)

    stream.writer = SimpleNamespace(writerow=slow_write)
    rig.seed()
    assert entered.wait(2)
    assert rig.main.request_trial_start()
    # The file writer has a reference to the first row while the input decoder
    # processes later packets. The saved button value must be a snapshot.
    rig.main.remote_controller.X[0] = 1

    def run_loop():
        for i in range(100):
            rig.tick_control(100 + i * 0.01)
        rig.main.request_emergency_stop()

    control = Thread(target=run_loop)
    control.start()
    try:
        control.join(timeout=2)
        assert not control.is_alive()
        assert len(rig.writes) == 100
        assert log.dropped_rows > 0
        assert log.dropped_by_stream["events"] == 0
    finally:
        release.set()
        control.join()
    rig.close()
    assert any(
        row["event"] == "emergency_stop_requested"
        for row in read_rows(rig.folder / "events.csv")
    )
    footer = json.loads((rig.folder / "logging_status.json").read_text())
    assert footer["dropped_rows_by_stream"]["control"] > 0
    assert read_rows(rig.folder / "lowstate.csv")[0]["X"] == "[0, 0]"


def synthetic_capture(folder):
    schedule = ((0.02, 0), (0.04, 1.0), (0.06, 0))
    plan = parse_trial_plan(manifest("stand_1_stop", schedule), automated=True)
    (folder / "meta.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "recording_domain": "hardware",
                "trial_id": "fixture_1",
                "trial": plan.metadata(),
            }
        )
    )
    (folder / "logging_status.json").write_text('{"dropped_rows_by_stream": {}}')
    times = [100 + i * 0.02 for i in range(7)]
    actual = [0, 0.80, 0.95, 0.30, 0.10, 0]
    commanded = [0, 1, 1, 0, 0, 0]
    start, end = times[0], times[-1]
    write_rows(
        folder / "events.csv",
        [
            {"t": start, "event": "trial_started", "reason": ""},
            {"t": end, "event": "trial_completed", "reason": "schedule_elapsed"},
        ],
    )
    write_rows(
        folder / "control.csv",
        [
            {
                "t_publish": t,
                "state": "CUSTOM_CTRL",
                "new_policy_target": True,
                "policy_step": i + 1,
                "publish_ok": True,
                "policy_interval_s": 0.02,
                "command_vx_m_s": command,
                "command_vy_m_s": 0,
                "command_yaw_rate_rad_s": 0,
                "lowstate_t": t,
                "lowstate_progress_t": t,
                "lowstate_sample_id": i + 1,
                "lowstate_tick": i,
            }
            for i, (t, command) in enumerate(zip(times, commanded))
        ],
    )
    write_rows(
        folder / "lowstate.csv",
        [
            {
                "t": t,
                "sample_id": i + 1,
                "tick": i,
                "imu_rpy_p": -0.2,
                "imu_rpy_r": 0.1,
                "imu_gyro_z": 0.3,
            }
            for i, t in enumerate(times[:-1])
        ],
    )
    # Body faces world +Y. Track base motion in that direction with no lateral motion.
    positions = [0.0]
    for v in actual:
        positions.append(positions[-1] + v * 0.02)
    pose_path = folder / "pose.csv"
    write_rows(
        pose_path,
        [
            {
                "t": t - start,
                "x_m": 0,
                "y_m": y,
                "z_m": 0.3,
                "qw": math.sqrt(0.5),
                "qx": 0,
                "qy": 0,
                "qz": math.sqrt(0.5),
            }
            for t, y in zip(times, positions, strict=True)
        ],
    )
    return pose_path, start


def test_pose_clock_rotation_rmse_stopping_distance_and_csv_exports(tmp_path):
    pose, offset = synthetic_capture(tmp_path)
    out = tmp_path / "results"
    [row] = run_metrics(tmp_path, out, pose_csv=pose, offset_s=offset)
    assert row["moving_tracking_rmse_m_s"] == pytest.approx(
        math.sqrt((0.2**2 + 0.05**2) / 2)
    )
    assert row["mean_forward_velocity_m_s"] == pytest.approx(0.875)
    assert row["rise_time_s"] == pytest.approx(0.04)
    assert row["stopping_distance_m"] == pytest.approx(0.008)
    assert row["max_pitch_excursion_rad"] == 0.2
    assert row["max_roll_excursion_rad"] == 0.1
    assert row["yaw_tracking_rmse_rad_s"] == pytest.approx(0.3)
    assert row["recording_complete"] and row["success"]
    assert row["recording_domain"] == "hardware"
    assert (out / row["timeseries"]).is_file()
    assert read_rows(out / "summary.csv")[0]["n_stopping_distance_m"] == "1"


def test_missing_pose_or_stale_imu_remain_undefined_and_leave_no_false_success(
    tmp_path,
):
    synthetic_capture(tmp_path)
    rows = read_rows(tmp_path / "control.csv")
    for row in rows:
        row["lowstate_progress_t"] = "99.0"
    write_rows(tmp_path / "control.csv", rows)
    # The offline adapter must ignore any stale vendor odometry.
    write_rows(tmp_path / "sportmodestate.csv", [{"t": 100, "velocity_x": 1.0}])
    out = tmp_path / "results"
    [row] = run_metrics(tmp_path, out)
    assert row["tracking_samples"] == row["imu_samples"] == 0
    assert row["success"] is None and row["survived"]
    for name in ("tracking_rmse_m_s", "stopping_distance_m", "max_pitch_excursion_rad"):
        assert row[name] is None
        assert read_rows(out / "per_trial.csv")[0][name] == ""


def test_invalid_pose_and_missing_control_are_excluded(tmp_path):
    pose, offset = synthetic_capture(tmp_path)
    rows = read_rows(pose)
    for row in rows:
        row["valid"] = "true"
    rows[4]["valid"] = "false"
    write_rows(pose, rows)
    stream = ExternalPose(pose, offset_s=offset, max_gap_s=0.03)
    assert all(math.isnan(value) for value in stream.sample(100.08)[0])
    control = read_rows(tmp_path / "control.csv")
    control.pop(2)
    write_rows(tmp_path / "control.csv", control)
    [row] = run_metrics(tmp_path, tmp_path / "results", pose_csv=pose, offset_s=offset)
    assert not row["recording_complete"]
    assert row["success"] is None
    assert row["stopping_distance_m"] is None


def test_annotated_fall_retained_and_missing_terminal_not_scored(tmp_path):
    synthetic_capture(tmp_path)
    rows = read_rows(tmp_path / "events.csv")
    write_rows(tmp_path / "events.csv", [rows[0]])
    [missing] = run_metrics(tmp_path, tmp_path / "incomplete")
    assert missing["trial_status"] == "interrupted" and missing["success"] is None

    write_rows(
        tmp_path / "events.csv",
        [
            rows[0],
            {"t": 100.06, "event": "fall_observed", "reason": "operator"},
            {"t": 100.06, "event": "trial_aborted", "reason": "emergency_stop:fall"},
        ],
    )
    [fallen] = run_metrics(tmp_path, tmp_path / "fall")
    assert fallen["trial_status"] == "aborted" and fallen["fall_observed"]
    assert fallen["success"] is False and fallen["survived"] is False
    assert fallen["tracking_rmse_m_s"] is None
