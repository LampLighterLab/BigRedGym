import argparse
import signal
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Deploy a policy to a Unitree Go2.")
    parser.add_argument("interface", help="Robot network interface, e.g. eth0")
    parser.add_argument(
        "--bundle",
        help="Policy bundle directory from scripts/export_go2_policy.py. "
        "Without it, the actor is built from the latest training run in logs/.",
    )
    parser.add_argument(
        "--task",
        help="Task name (e.g. go2trot); selects the CustomConfig subclass in "
        "go2_deploy/custom_implementation/. Required without --bundle; with "
        "--bundle it defaults to the bundle's task.",
    )
    parser.add_argument("--research-trial", type=Path, help="One research trial JSON")
    parser.add_argument(
        "--automated-trial",
        action="store_true",
        help="Allow an operator-started trial with the manifest's TA-approved schedule",
    )
    args = parser.parse_args()
    if not args.bundle and not args.task:
        parser.error("--task is required when not deploying from --bundle")
    if sys.platform != "linux":
        parser.error("Go2 deployment requires Linux (timerfd).")
    if args.automated_trial and args.research_trial is None:
        parser.error("--automated-trial requires --research-trial")
    if args.research_trial is not None and args.bundle is None:
        parser.error("--research-trial requires a staged --bundle")
    research_plan = None
    if args.research_trial is not None:
        from go2_deploy.research_trial import read_trial_plan

        try:
            research_plan = read_trial_plan(
                args.research_trial, automated=args.automated_trial
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))

    try:
        from unitree_sdk2py.core import channel
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    except ModuleNotFoundError as exc:
        if exc.name != "unitree_sdk2py":
            raise
        parser.error(
            "Unitree SDK is not installed. Follow README_DEPLOY.md, then run "
            "uv run --frozen --extra unitree_sdk python -m go2_deploy.deploy "
            "<interface> --task <task>."
        )

    from go2_deploy.utility.csv_logger import new_run_dir
    from go2_deploy.utility.terminal_log import TerminalLog

    # First, so terminal.log also covers policy loading and connection errors
    run_dir = new_run_dir()
    terminal_log = TerminalLog(run_dir)
    print(f"go2_deploy {' '.join(sys.argv[1:])}")

    from go2_deploy.main_controller import MainController
    from go2_deploy.keyboard_handler import KeyboardHandler
    from go2_deploy.rl_controller import RLController

    # Load the policy before touching the robot, so a bad bundle fails here.
    from go2_deploy.utility.import_custom_impl import load_custom_impl

    custom_impl = load_custom_impl(args.task) if args.task else None
    if args.bundle:
        from go2_deploy.policy_bundle import load_bundle

        # Without --task, load_bundle picks the impl for the bundle's task_name
        policy, cfg = load_bundle(args.bundle, custom_impl)
        print(f"Loaded policy bundle {args.bundle}")
    else:
        from go2_deploy.deploy_config import DeployConfig

        policy, cfg = None, DeployConfig(custom_impl)
    print(f"Using custom implementation {type(cfg.custom_impl).__name__}")
    rl_controller = RLController(cfg, policy)
    if research_plan is not None:
        from go2_deploy.research_trial import verify_trial_bundle

        try:
            verify_trial_bundle(research_plan, cfg)
        except ValueError as exc:
            parser.error(str(exc))

    # CycloneDDS 0.10.2 bug workaround
    channel.ChannelConfigHasInterface = channel.ChannelConfigHasInterface.replace(
        "<Verbosity>config</Verbosity>", "<Verbosity>none</Verbosity>"
    )

    ChannelFactoryInitialize(
        0,
        args.interface,
    )
    controller = MainController(
        cfg, rl_controller, run_dir=run_dir, research_plan=research_plan
    )
    terminal_log.state = lambda: controller._state.name

    # SIGTERM (the launcher's L2 + R2) and SIGHUP (tmux kill-session): run the
    # e-stop (lie down, stand back up) and exit, instead of dying mid-policy
    stop_signal = []

    def request_shutdown(signum, frame):
        stop_signal.append(signal.Signals(signum).name)
        controller.request_shutdown()

    signal.signal(signal.SIGTERM, request_shutdown)
    signal.signal(signal.SIGHUP, request_shutdown)
    keyboard_handler = KeyboardHandler(controller)  # noqa: F841

    print(
        "\nConnection successful! Keep the robot away from obstacles and "
        + "always have access to the remote controller\n"
    )

    while not controller.shut_down:
        time.sleep(0.2)
    terminal_log.record_exit(f"stopped ({stop_signal[0]})")


if __name__ == "__main__":
    main()
