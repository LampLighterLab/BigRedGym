"""Run oscillator bundles using the stock deployment classes as a base."""

import argparse
import signal
import time

import torch

from go2_deploy.custom_implementation.oscillator_bundle import (
    TASKS,
    export_checkpoint,
    load_oscillator_bundle,
)
from go2_deploy.rl_controller import RLController
from go2_deploy.state import State


class OscillatorRLController(RLController):
    def __init__(self, cfg, policy):
        super().__init__(cfg, policy)
        self.last_velocity = torch.zeros(2)
        self.last_grf = torch.zeros(4)

    @torch.no_grad()
    def act(self, obs_vector):
        action = super().act(obs_vector)
        velocity, grf = self.policy.estimate(obs_vector)
        if not torch.isfinite(torch.cat((velocity, grf))).all():
            raise RuntimeError("Nonfinite policy state estimate")
        self.last_velocity, self.last_grf = velocity, grf
        return action


def controller_class():
    # Loading/exporting a bundle does not require the hardware SDK.
    from go2_deploy.main_controller import MainController

    class OscillatorController(MainController):
        def __init__(self, cfg, rl_controller, run_dir=None):
            self.last_lowstate_time = None
            cfg.custom_impl._oscillator_runtime = True
            super().__init__(cfg, rl_controller, run_dir=run_dir)

        def _on_lowstate_msg(self, msg):
            now = time.monotonic()
            with self.last_lowstate_msg_lock:
                self.last_lowstate_msg = msg
                self.last_lowstate_time = now
                self.remote_controller.parse(msg.wireless_remote)
            self.rc_handler._process_input()
            self.csv_logger.log_lowstate(now, msg, self.remote_controller)
            self.lowstate_obs_count += 1

        def _process_custom_buffers(self, t):
            with self.last_lowstate_msg_lock:
                now = time.monotonic()
                if self.last_lowstate_time is None or now - self.last_lowstate_time > 0.1:
                    raise RuntimeError("Missing or stale LowState data")
                with self.last_command_lock:
                    self.last_command = torch.tensor([
                        self.remote_controller.lin_vel_x,
                        self.remote_controller.lin_vel_y,
                        self.remote_controller.yaw_vel,
                    ])
                super()._process_custom_buffers(now)

        def _act(self, obs):
            action = super()._act(obs)
            if action.shape != (12,) or not torch.isfinite(action).all():
                raise RuntimeError("Invalid policy action")
            validate = getattr(self.cfg.custom_impl, "validate_action", None)
            if self._state == State.CUSTOM_CTRL and validate is not None:
                validate(self, action)
            return action

        def _control_loop(self):
            if self._estop_flag or self._state not in (State.INTERMEDIATE, State.CUSTOM_CTRL):
                return
            try:
                super()._control_loop()
            except Exception as exc:
                print(f"Control error: {exc}")
                self.request_emergency_stop()

        def _create_lowcmd_thread(self):
            self.last_osc_update_t = None
            super()._create_lowcmd_thread()

    return OscillatorController


def deploy(interface, bundle):
    policy, cfg = load_oscillator_bundle(bundle)
    validate = getattr(cfg.custom_impl, "validate_hardware", None)
    if validate is not None:
        validate(cfg)
    rl = OscillatorRLController(cfg, policy)

    from unitree_sdk2py.core import channel
    from go2_deploy.keyboard_handler import KeyboardHandler
    from go2_deploy.utility.csv_logger import new_run_dir
    from go2_deploy.utility.terminal_log import TerminalLog

    run_dir = new_run_dir()
    terminal_log = TerminalLog(run_dir)
    channel.ChannelConfigHasInterface = channel.ChannelConfigHasInterface.replace(
        "<Verbosity>config</Verbosity>", "<Verbosity>none</Verbosity>"
    )
    controller_type = controller_class()
    channel.ChannelFactoryInitialize(0, interface)
    controller = controller_type(cfg, rl, run_dir=run_dir)
    terminal_log.state = lambda: controller._state.name

    def request_shutdown(signum, frame):
        controller.request_shutdown()

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, request_shutdown)
    keyboard_handler = KeyboardHandler(controller)
    while not controller.shut_down:
        time.sleep(0.2)
    terminal_log.record_exit("stopped")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("checkpoint")
    export.add_argument("destination")
    export.add_argument("--task", choices=TASKS, default=TASKS[0])
    check = commands.add_parser("check")
    check.add_argument("bundle")
    run = commands.add_parser("deploy")
    run.add_argument("interface")
    run.add_argument("--bundle", required=True)
    args = parser.parse_args()
    if args.command == "export":
        export_checkpoint(args.task, args.checkpoint, args.destination)
    elif args.command == "check":
        policy, cfg = load_oscillator_bundle(args.bundle)
        action = OscillatorRLController(cfg, policy).act(torch.zeros(cfg.obs_dim()))
        if not torch.isfinite(action).all():
            raise ValueError("Nonfinite oscillator action")
        print(f"Validated {cfg.task_name} bundle offline ({cfg.ctrl_freq} Hz)")
    else:
        deploy(args.interface, args.bundle)


if __name__ == "__main__":
    main()
