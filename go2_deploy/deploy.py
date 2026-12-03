import argparse
import os
import sys
import time


def main():
    parser = argparse.ArgumentParser(description="Deploy a policy to a Unitree Go2.")
    parser.add_argument("interface", help="Robot network interface, e.g. eth0")
    parser.add_argument(
        "--task",
        choices=["go2trot", "go2stand"],
        default="go2trot",
        help="go2stand: stance -> kick-up -> balance, driven from the remote",
    )
    parser.add_argument(
        "--load_run", default=None, help="go2stand: run under logs/go2stand (latest)"
    )
    parser.add_argument(
        "--checkpoint", type=int, default=-1, help="go2stand: checkpoint (latest)"
    )
    args = parser.parse_args()
    # Before anything imports go2_deploy.deploy_config, which reads these.
    os.environ["GO2_DEPLOY_TASK"] = args.task
    if args.load_run is not None:
        os.environ["GO2STAND_LOAD_RUN"] = args.load_run
    os.environ["GO2STAND_CHECKPOINT"] = str(args.checkpoint)
    if sys.platform != "linux":
        parser.error("Go2 deployment requires Linux (timerfd).")

    try:
        from unitree_sdk2py.core import channel
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    except ModuleNotFoundError as exc:
        if exc.name != "unitree_sdk2py":
            raise
        parser.error(
            "Unitree SDK is not installed. Follow README_DEPLOY.md, then run "
            "uv run --frozen --extra unitree_sdk python -m go2_deploy.deploy "
            "<interface>."
        )

    from go2_deploy.main_controller import MainController
    from go2_deploy.keyboard_handler import KeyboardHandler

    # CycloneDDS 0.10.2 bug workaround
    channel.ChannelConfigHasInterface = channel.ChannelConfigHasInterface.replace(
        "<Verbosity>config</Verbosity>", "<Verbosity>none</Verbosity>"
    )

    ChannelFactoryInitialize(
        0,
        args.interface,
    )
    controller = MainController()  # noqa: F841
    keyboard_handler = KeyboardHandler(controller)  # noqa: F841

    print(
        "\nConnection successful! Keep the robot away from obstacles and "
        + "always have access to the remote controller\n"
    )

    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()
