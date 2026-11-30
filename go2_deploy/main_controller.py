import time
import threading
import math

from go2_deploy.research_trial import (
    JOYSTICK_DEADBAND,
    MAX_LOWSTATE_AGE_S,
    ResearchTrial,
)
from go2_deploy.state import State
from go2_deploy.unitree_remote_controller import UnitreeRemoteController, RCHandler
from go2_deploy.utility import deploy_utility
from go2_deploy.utility.csv_logger import CSVLogger
from go2_deploy.utility.thread import RecurrentThread

import torch
from unitree_sdk2py.core.channel import (
    ChannelSubscriber,
    ChannelPublisher,
)
from unitree_sdk2py.idl.unitree_go.msg.dds_ import (
    LowCmd_,
    LowState_,
    SportModeState_,
)
from unitree_sdk2py.go2.sport.sport_client import SportClient
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (
    MotionSwitcherClient,
)
from unitree_sdk2py.utils.crc import CRC


class MainController:
    # cfg and rl_controller must come from the same source (one bundle, or the
    # default DeployConfig); every component below shares this one cfg.
    def __init__(self, cfg, rl_controller, run_dir=None, research_plan=None):
        # Flags are monitored by watchdog_thread to switch between states
        self._state = State.EMERGENCY_STOP
        self._estop_flag = False
        self._recovery_flag = False
        self._intermediate_flag = False
        self._custom_ctrl_flag = False
        self._shutdown_flag = False
        self.shut_down = False  # set once a requested shutdown has finished

        self.cfg = cfg
        self.rl_controller = rl_controller
        self.remote_controller = UnitreeRemoteController(cfg)
        self.rc_handler = RCHandler(self)
        self.csv_logger = CSVLogger(self, run_dir=run_dir, plan=research_plan)

        self.obs_vec_size = cfg.obs_dim()

        self._init_buffers()
        self._init_custom_buffers()
        if research_plan is not None:
            self.research_trial = ResearchTrial(
                research_plan, self.csv_logger.log_event
            )
        self._policy_cycle = (
            deploy_utility.PolicyTargetCycle(cfg, capture=research_plan is not None)
            if cfg.custom_impl.policy_frequency is not None
            else None
        )
        self._reset_policy_cycle = False

        self._init_unitree_clients()

        self.default_lowcmd = deploy_utility.default_lowcmd(cfg)
        self.emergency_lowcmd = deploy_utility.emergency_lowcmd(cfg)

        # Change kp, kd using keyboard/RC input
        self.kp_mult = 1.0
        self.kd_mult = 1.0

        # Threads
        self._create_lowcmd_thread()
        self.emergency_lowcmd_thread = None
        self.watchdog_thread = RecurrentThread(
            interval=0.01, target=self._watchdog_loop
        )

        self.switch_to_recovery()
        self.watchdog_thread.Start()
        # At this point, buffers initialized, self._state = RECOVERY

    # Init --------------------------------------------------

    def _init_buffers(self):
        self.research_trial = None
        self._research_ready = False
        self._scripted_target = False
        self._research_control_sample = {}
        self._policy_sensor_sample = {}
        self._lowstate_sample_id = 0
        self._lowstate_t = None
        self._lowstate_tick = None
        self._lowstate_progress_t = None

        # SportModeState_: last recieved sportmode msg
        self.last_sportmodestate_msg = None
        self.last_sportmodestate_msg_lock = threading.Lock()

        # LowState_: last recieved lowstate msg
        self.last_lowstate_msg = None
        self.last_lowstate_msg_lock = threading.Lock()

        # torch tensor: obs vector computed from last_lowstate_msg
        self.last_obs = torch.zeros(self.obs_vec_size)
        self.last_obs_lock = threading.Lock()

        # torch.tensor((2, 12)): Last 2 actor outputs (in radians),
        # already averaged using exp moving avg (if applicable)
        self.last_action = torch.zeros((2, 12))
        self.last_action_lock = threading.Lock()

        # torch.tensor(3): [x_vel, y_vel, yaw_vel]
        self.last_command = torch.zeros(3)
        self.last_command_lock = threading.Lock()

        # Log obs freq / control freq
        self.last_terminal_output_time = time.monotonic()
        self.lowstate_obs_count = 0
        self.sportmodestate_obs_count = 0
        self.action_count = 0

    # initialize student-provided custom buffers
    def _init_custom_buffers(self):
        custom_buffers_dict = self.cfg.custom_impl.get_custom_buffers_dict()
        for key, value in custom_buffers_dict.items():
            setattr(self, key, value)

    # Unitree SDK pub/sub clients
    def _init_unitree_clients(self):
        self.lowcmd_publisher = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.lowcmd_publisher.Init()
        self.lowstate_subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.lowstate_subscriber.Init(self._on_lowstate_msg, 10)
        self.sportmodestate_subscriber = ChannelSubscriber(
            "rt/sportmodestate", SportModeState_
        )
        self.sportmodestate_subscriber.Init(self._on_sportmodestate_msg, 10)
        self.motion_switcher_client = MotionSwitcherClient()
        self.motion_switcher_client.SetTimeout(5.0)
        self.motion_switcher_client.Init()
        self.sport_client = SportClient()
        self.sport_client.SetTimeout(5.0)
        self.sport_client.Init()
        self.crc = CRC()

    # Read and write messages ---------------------------------------------

    # torch.tensor(12) -> LowCmd_
    def action_to_lowcmd(self, action):
        return deploy_utility.action_to_lowcmd(
            self, action, kp_mult=self.kp_mult, kd_mult=self.kd_mult
        )

    # LowState_ -> torch tensor
    def msg_to_obs(self, lowstate_msg):
        return deploy_utility.lowstate_to_obs(self, lowstate_msg)

    # Save the last lowstate msg, update velocity command
    def _on_lowstate_msg(self, msg):
        t = time.monotonic()
        with self.last_lowstate_msg_lock:
            self.last_lowstate_msg = msg
            self.remote_controller.parse(msg.wireless_remote)
            if self.research_trial is not None:
                self._record_lowstate_arrival(t, getattr(msg, "tick", None))
                sample_id = self._lowstate_sample_id
                deflected = self._joystick_deflected()
        self.rc_handler._process_input()

        trial = self.research_trial
        if trial is None:
            self.csv_logger.log_lowstate(t, msg, self.remote_controller)
        else:
            if trial.plan.automated and deflected:
                trial.abort(time.monotonic(), "manual_override")
            self.csv_logger.log_lowstate(t, msg, self.remote_controller, sample_id)
        self.lowstate_obs_count += 1

    def _record_lowstate_arrival(self, t, tick):
        self._lowstate_sample_id += 1
        self._lowstate_t = t
        previous = self._lowstate_tick
        if tick is not None and previous is not None:
            # Positive increments including uint32 wrap. A duplicate callback
            # does not refresh the source clock.
            step = (tick - previous) % 2**32
            if 0 < step < 2**31:
                self._lowstate_progress_t = t
            elif step >= 2**31:
                self._lowstate_progress_t = None
        self._lowstate_tick = tick

    def _joystick_deflected(self):
        rc = self.remote_controller
        return any(
            not math.isfinite(axis) or abs(axis) > JOYSTICK_DEADBAND
            for axis in (rc.Lx, rc.Ly, rc.Rx, rc.Ry)
        )

    # Save the last sportmodestate_msg
    def _on_sportmodestate_msg(self, msg):
        t = time.monotonic()
        with self.last_sportmodestate_msg_lock:
            self.last_sportmodestate_msg = msg
        self.csv_logger.log_sportmodestate(t, msg)
        self.sportmodestate_obs_count += 1

    # Main control loop ------------------------------------------

    # Process student-provided custom buffers in control loop
    def _process_custom_buffers(self, t):
        self.cfg.custom_impl.update_custom_buffers(self, t)

    # Read last lowstate msg, publish LowCmd_
    # KNOWN RISK: if this process dies outright (OOM, kill) while in
    # CUSTOM_CTRL, LowCmd_ stops and the RC's X can no longer reach us.
    # See "Known risks" in README_DEPLOY.md.
    def _control_loop(self):
        t = time.monotonic()
        state = self._state
        trial = self.research_trial
        if trial is not None:
            self._research_control_sample = {}
        if self._policy_cycle is not None and state == State.CUSTOM_CTRL:
            if self._estop_flag:
                return
            if self._scripted_target and (self._shutdown_flag or self._recovery_flag):
                return
            try:
                step = self._profiled_policy_step()
            except deploy_utility.InvalidPolicySample as exc:
                if trial is None:
                    print(f"Invalid custom policy sample: {exc}")
                self.request_emergency_stop("invalid_policy_sample")
                return
            if self._state != state or self._estop_flag:
                return
            if step is None:
                return
            action, lowcmd = step
            smoothed_action = action
        else:
            action, smoothed_action, lowcmd = self._regular_policy_step(t, state)

        lowcmd.crc = self.crc.Crc(lowcmd)
        if trial is None:
            self.lowcmd_publisher.Write(lowcmd)
            self.csv_logger.log_control(
                t, self.last_obs, action, smoothed_action, lowcmd
            )
        else:
            if self._scripted_target and (
                trial.status != "running"
                or self._state != state
                or self._estop_flag
                or self._shutdown_flag
                or self._recovery_flag
            ):
                return
            t_publish = time.monotonic()
            sample = self._research_control_sample
            if self._scripted_target and not self._sensor_fresh(
                t_publish,
                sample.get("lowstate_progress_t"),
                sample.get("lowstate_tick"),
            ):
                self.request_emergency_stop("stale_policy_sample")
                return
            publish_ok = self.lowcmd_publisher.Write(lowcmd)
            sample.update(t_publish=t_publish, publish_ok=publish_ok, state=state.name)
            if publish_ok is False and self._scripted_target:
                self.request_emergency_stop("publish_failure")
            self.csv_logger.log_control(
                t, self.last_obs, action, smoothed_action, lowcmd, research=sample
            )

        self.action_count += 1

    def _remote_command(self):
        return torch.tensor(
            [
                self.remote_controller.lin_vel_x,
                self.remote_controller.lin_vel_y,
                self.remote_controller.yaw_vel,
            ]
        )

    def _profiled_policy_step(self):
        # The callback updates the message and RC values under this lock.
        # Release it before inference so the next sensor message can arrive.
        with self.last_lowstate_msg_lock:
            lowstate = self.last_lowstate_msg
            command = self._remote_command()
            if self.research_trial is not None:
                sensor = {
                    "lowstate_sample_id": self._lowstate_sample_id,
                    "lowstate_t": self._lowstate_t,
                    "lowstate_tick": self._lowstate_tick,
                    "lowstate_progress_t": self._lowstate_progress_t,
                }
                deflected = self._joystick_deflected()
        with (
            self.last_command_lock,
            self.last_obs_lock,
            self.last_action_lock,
        ):
            if self._reset_policy_cycle:
                self._policy_cycle.reset(self)
                self._reset_policy_cycle = False
            trial = self.research_trial
            if trial is not None:
                now = time.monotonic()
                selected = self._trial_command(now, sensor, deflected)
                if self._estop_flag:
                    return None
                if selected is None and self._scripted_target:
                    # At takeover, refresh the manual target before publishing.
                    self._policy_cycle.release_hold()
                self._scripted_target = selected is not None
                if selected is not None:
                    command = command.new_tensor([selected[1], 0.0, 0.0])
            action, target = self._policy_cycle.step(self, lowstate, command)
            if trial is not None:
                self._capture_policy_sample(sensor, selected)
            lowcmd = deploy_utility.target_pos_to_lowcmd(
                self, target, kp_mult=self.kp_mult, kd_mult=self.kd_mult
            )
        return action, lowcmd

    def _trial_command(self, now, sensor, deflected):
        trial = self.research_trial
        if trial.plan.automated and (trial.active or self._scripted_target):
            if not self._sensor_fresh(
                now, sensor["lowstate_progress_t"], sensor["lowstate_tick"]
            ):
                self.request_emergency_stop("stale_lowstate")
                return None
        if not trial.active:
            return None
        if not self._research_ready or self._shutdown_flag or self._recovery_flag:
            trial.abort(now, "mode_exit")
            return None
        if trial.plan.automated:
            if not self.rc_handler.ABXY_on:
                self.request_emergency_stop("remote_stop_unavailable")
                return None
            if deflected:
                trial.abort(now, "manual_override")
                return None
        selected = trial.command(now, self._policy_cycle.due)
        if selected is None and trial.end_reason == "missed_stage":
            self.request_emergency_stop("missed_stage")
        return selected

    @staticmethod
    def _sensor_fresh(now, progress, tick):
        return (
            progress is not None
            and tick is not None
            and 0 <= now - progress <= MAX_LOWSTATE_AGE_S
        )

    def _capture_policy_sample(self, sensor, selected):
        cycle = self._policy_cycle
        if cycle.new_policy_target:
            self._policy_sensor_sample = sensor
        vx, vy, yaw = self.last_command.tolist()
        sample = {
            **self._policy_sensor_sample,
            **cycle.telemetry,
            "command_vx_m_s": vx,
            "command_vy_m_s": vy,
            "command_yaw_rate_rad_s": yaw,
            "command_source": "script" if selected is not None else "joystick",
            "trial_status": self.research_trial.status,
            "stage_index": None if selected is None else selected[0],
            "policy_step": cycle.policy_step,
            "new_policy_target": cycle.new_policy_target,
        }
        if not cycle.new_policy_target:
            sample.pop("raw_action", None)
        self._research_control_sample = sample

    def _regular_policy_step(self, t, state):
        self._process_custom_buffers(t)

        with self.last_command_lock:
            self.last_command = self._remote_command()

        with (
            self.last_lowstate_msg_lock,
            self.last_sportmodestate_msg_lock,
            self.last_obs_lock,
        ):
            self.last_obs = self.msg_to_obs(self.last_lowstate_msg)
            last_obs = self.last_obs.clone().detach()
        action = self._act(last_obs, state)

        with self.last_action_lock:
            self.last_action[1] = self.last_action[0]
            self.last_action[0] = action
            if self.cfg.exp_moving_avg:
                alpha = self.cfg.ema_smoothing_factor
                self.last_action[0] = (alpha * self.last_action[0]) + (
                    1 - alpha
                ) * self.last_action[1]

            lowcmd = self.action_to_lowcmd(self.last_action[0])
            smoothed_action = self.last_action[0].clone().detach()

        return action, smoothed_action, lowcmd

    # Return joint-position offsets from the static default posture, in radians.
    def _act(self, last_obs, state):
        if state == State.CUSTOM_CTRL:
            return self.rl_controller.act(last_obs)
        elif state == State.INTERMEDIATE:
            return deploy_utility.target_pos_to_action(self, self.intermediate_pos)
        else:
            return self.last_action[0]

    # Emergency stop ----------------------------------

    def emergency_stop(self):
        if self._state == State.EMERGENCY_STOP:
            self._estop_flag = False
            return

        self._state = State.EMERGENCY_STOP
        self._estop_flag = False
        self._research_ready = False
        trial = self.research_trial
        if trial is not None:
            now = time.monotonic()
            trial.abort(now, "emergency_stop")
            self.csv_logger.log_event(now, "emergency_stop_activated")

        if self.lowcmd_thread.IsAlive():
            self.lowcmd_thread.Wait()

        self.emergency_lowcmd_thread = RecurrentThread(
            interval=0.01, target=self._emergency_control_loop
        )
        self.motion_switcher_client.ReleaseMode()
        self.emergency_lowcmd_thread.Start()
        print("Emergency stop activated!")
        time.sleep(5)
        self.emergency_lowcmd_thread.Wait()
        self.emergency_lowcmd_thread = None
        self._create_lowcmd_thread()

        self.switch_to_recovery()
        self._estop_flag = False

    # Can implement checking for unsafe conditions automatically later
    # This should be the only thread that calls the functions to
    # change states
    def _watchdog_loop(self):
        if self.shut_down:
            return
        if self._shutdown_flag:
            # Same lie-down-and-stand-up as X; deploy.py exits once it's done.
            # In RECOVERY the robot is already standing under Unitree's control.
            if self._state != State.RECOVERY:
                self.emergency_stop()
            self.csv_logger.close()
            self.shut_down = True
        elif self._estop_flag:
            self.emergency_stop()
        elif self._recovery_flag:
            self.switch_to_recovery()
        elif self._intermediate_flag:
            self.switch_to_intermediate()
        elif self._custom_ctrl_flag:
            self.switch_to_custom_controller()

        t = time.monotonic()
        if t > self.last_terminal_output_time + self.cfg.terminal_log_period:
            self._output_terminal_info(t)

    # publish LowCmd_ damping messages
    def _emergency_control_loop(self):
        self.lowcmd_publisher.Write(self.emergency_lowcmd)

    # Switch between states -------------------------------------

    def request_emergency_stop(self, reason="operator"):
        self._estop_flag = True
        trial = self.research_trial
        if trial is None:
            print("Estop requested")
        else:
            now = time.monotonic()
            self.csv_logger.log_event(now, "emergency_stop_requested", reason)
            trial.abort(now, f"emergency_stop:{reason}")

    def request_recovery(self):
        self._recovery_flag = True
        self._abort_trial("recovery_requested")
        print("recovery requested")

    def request_intermediate(self):
        print("intermediate requested")
        self._intermediate_flag = True

    def request_shutdown(self):
        self._shutdown_flag = True
        self._abort_trial("shutdown")
        print("Shutdown requested: e-stop, stand back up, then exit")

    def request_custom_ctrl(self):
        print("custom ctrl requested")
        self._custom_ctrl_flag = True

    def request_trial_start(self):
        trial = self.research_trial
        if (
            trial is None
            or self._state != State.CUSTOM_CTRL
            or not self._research_ready
            or self._estop_flag
            or self._shutdown_flag
            or self._recovery_flag
        ):
            return False
        now = time.monotonic()
        if trial.plan.automated:
            with self.last_lowstate_msg_lock:
                if (
                    self._joystick_deflected()
                    or not self.rc_handler.ABXY_on
                    or not self._sensor_fresh(
                        time.monotonic(), self._lowstate_progress_t, self._lowstate_tick
                    )
                ):
                    return False
        return trial.request_start(now)

    def complete_trial(self):
        trial = self.research_trial
        return trial is not None and trial.complete_manual(time.monotonic())

    def _abort_trial(self, reason):
        trial = self.research_trial
        return trial is not None and trial.abort(time.monotonic(), reason)

    def cancel_trial(self):
        return self._abort_trial("operator_cancelled")

    def report_fall(self):
        trial = self.research_trial
        if trial is None or not trial.active:
            return False
        self._estop_flag = True
        self.csv_logger.log_event(time.monotonic(), "fall_observed", "operator")
        self.request_emergency_stop("fall")
        return True

    def switch_to_recovery(self):
        self._recovery_flag = False

        if self._state == State.RECOVERY:
            print("Already in recovery state!")
            return

        self._state = State.RECOVERY
        self._research_ready = False
        self._abort_trial("recovery")
        print("Switching to recovery state")

        if self.lowcmd_thread.IsAlive():
            self.lowcmd_thread.Wait()
            self._create_lowcmd_thread()

        # Necessary to allow MSC to start up after LowCmd_ stream stops
        time.sleep(5)

        self.motion_switcher_client.SelectMode("mcf")
        mode = self.motion_switcher_client.CheckMode()[1]["name"]
        while mode != "mcf":
            print("Failed to switch to sport mode, trying again in 5s")
            time.sleep(5)
            self.motion_switcher_client.SelectMode("mcf")
            mode = self.motion_switcher_client.CheckMode()[1]["name"]

        for _ in range(10):
            error_code = self.sport_client.RecoveryStand()
            if error_code == 0:
                print("call to RecoveryStand() succeeded")
                break
            time.sleep(1)
        else:
            print("RecoveryStand() did not succeed")
        time.sleep(10)
        print("Recovered")

    def switch_to_intermediate(self):
        self._intermediate_flag = False

        if self._state != State.RECOVERY:
            print("Must be in recovery state to switch to intermediate")
            return

        self._state = State.INTERMEDIATE
        self._research_ready = False
        print("Switching to intermediate")

        self.intermediate_pos = deploy_utility._get_obs_dof_pos_obs(
            self, self.last_lowstate_msg
        )
        if self._policy_cycle is not None:
            # The observation is an offset and the hold target is absolute.
            self.intermediate_pos += self.cfg.default_dof_pos

        self.motion_switcher_client.ReleaseMode()
        mode = self.motion_switcher_client.CheckMode()[1]["name"]
        while mode != "":
            print("Failed to switch to low state mode, trying again in 5s")
            time.sleep(5)
            self.motion_switcher_client.ReleaseMode()
            mode = self.motion_switcher_client.CheckMode()[1]["name"]

        self.lowcmd_thread.Start()

    def switch_to_custom_controller(self):
        self._custom_ctrl_flag = False

        if self._state != State.INTERMEDIATE and self._state != State.RECOVERY:
            print(
                "Must be in recovery or intermediate state "
                + "to switch to custom controller!"
            )
            return

        self._reset_policy_cycle = self._policy_cycle is not None
        self._research_ready = False
        self._scripted_target = False
        self._state = State.CUSTOM_CTRL
        print("Switching to custom controller")

        self.motion_switcher_client.ReleaseMode()
        mode = self.motion_switcher_client.CheckMode()[1]["name"]
        while mode != "":
            print("Failed to switch to low state mode, trying again in 5s")
            time.sleep(5)
            self.motion_switcher_client.ReleaseMode()
            mode = self.motion_switcher_client.CheckMode()[1]["name"]

        self._research_ready = True
        if not self.lowcmd_thread.IsAlive():
            self.lowcmd_thread.Start()

    # Utility -----------------------------------------------------

    def _create_lowcmd_thread(self):
        self.lowcmd_thread = RecurrentThread(
            interval=1 / self.cfg.ctrl_freq, target=self._control_loop
        )

    # maybe use later. claude's suggestion
    def _check_msc_mode(self, retries=5):
        for _ in range(retries):
            code, data = self.motion_switcher_client.CheckMode()
            if code == 0 and data is not None:
                return data.get("name")
        time.sleep(1)
        return None

    def _output_terminal_info(self, current_time):
        print(
            f"Logging to {self.csv_logger.run_dir} "
            + f"({self.csv_logger.dropped_rows} rows dropped)"
        )
        print(
            "\nlowstate obs freq = "
            + f"{self.lowstate_obs_count / (current_time - self.last_terminal_output_time):.5} Hz, "  # noqa: E501
            + "sportmodestate obs freq = "
            + f"{self.sportmodestate_obs_count / (current_time - self.last_terminal_output_time):.5} Hz, "  # noqa: E501
            + "custom policy control freq = "
            + f"{self.action_count / (current_time - self.last_terminal_output_time):.5} Hz"  # noqa: E501
        )
        print("Current mode: " + self._state.name)
        print("Keyboard command [RC command]: meaning")
        print(
            "<enter> [X]: emergency stop | c [A]: custom controller"  # noqa: E501
        )
        print(
            "i [Up]: increase kp (by 10%) | k [Down]: decrease kp | l [Right]: increase kd | j [Left]: decrease kd\n"  # noqa: E501
        )

        self.action_count = 0
        self.lowstate_obs_count = 0
        self.sportmodestate_obs_count = 0
        self.last_terminal_output_time = current_time
