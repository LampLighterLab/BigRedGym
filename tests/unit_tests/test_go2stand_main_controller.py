"""The course deploy's main loop and remote handler with go2stand's controller.

MainController and RCHandler pick up a controller's optional hooks
(go2_deploy/go2stand/controller.py docstring). These tests drive the real
methods with the Unitree SDK replaced by stand-ins, and check that a plain
policy (go2trot) still behaves exactly as before.
"""

import importlib.abc
import importlib.machinery
import sys
import threading
import types
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from go2_deploy.deploy_config import DeployConfig
from go2_deploy.go2stand.controller import Phase
from go2_deploy.state import State
from go2_deploy.utility.import_custom_impl import load_custom_impl


class _StubModule(types.ModuleType):
    """Any attribute is a MagicMock; any submodule is another stub."""

    def __init__(self, name):
        super().__init__(name)
        self.__path__ = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return mock.MagicMock(name=f"{self.__name__}.{name}")


class _StubSDK(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("unitree_sdk2py", "cyclonedds"):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        return _StubModule(spec.name)

    def exec_module(self, module):
        pass


SDK = ("unitree_sdk2py", "cyclonedds")


@pytest.fixture
def deploy(monkeypatch):
    """go2_deploy.main_controller and unitree_remote_controller, imported
    against stand-ins for the SDK."""
    stub = _StubSDK()
    sys.meta_path.insert(0, stub)
    # Everything imported from here on was built against the stand-ins, so
    # it all goes again afterwards (and anything stubbed already, before).
    for name in [n for n in sys.modules if n.split(".")[0] in SDK]:
        del sys.modules[name]
    before = set(sys.modules)
    try:
        import go2_deploy.main_controller as main_controller
        import go2_deploy.unitree_remote_controller as remote

        yield SimpleNamespace(
            MainController=main_controller.MainController, remote=remote
        )
    finally:
        sys.meta_path.remove(stub)
        for name in set(sys.modules) - before:
            del sys.modules[name]


class _Policy:
    def __call__(self, obs):
        return torch.zeros(12)


def _go2stand():
    impl = load_custom_impl("go2stand")
    cfg = DeployConfig(impl)
    from go2_deploy.go2stand.controller import build_controller

    return cfg, build_controller(cfg, impl.Controller, _Policy(), policy_stage=5)


def _plain():
    cfg = DeployConfig(load_custom_impl("go2trot"))
    rl = SimpleNamespace(act=lambda obs: torch.full((12,), 0.1))
    return cfg, rl


def _message(gyro=(0.0, 0.0, 0.0), joint_speed=0.0):
    return SimpleNamespace(
        imu_state=SimpleNamespace(quaternion=[1.0, 0.0, 0.0, 0.0], gyroscope=gyro),
        motor_state=[SimpleNamespace(q=0.0, dq=joint_speed) for _ in range(20)],
    )


def _main(deploy, cfg, rl, state=State.RECOVERY, msg=None):
    mc = deploy.MainController.__new__(deploy.MainController)
    mc.cfg, mc.rl_controller, mc._state = cfg, rl, state
    mc._estop_flag = mc._intermediate_flag = mc._custom_ctrl_flag = False
    mc.last_lowstate_msg = _message() if msg is None else msg
    mc.last_lowstate_msg_lock = threading.Lock()
    mc.kp_mult = mc.kd_mult = 1.0
    mc.default_lowcmd = SimpleNamespace(
        motor_cmd=[
            SimpleNamespace(q=0.0, dq=0.0, tau=0.0, kp=0.0, kd=0.0) for _ in range(20)
        ]
    )
    mc.motion_switcher_client = mock.MagicMock()
    mc.motion_switcher_client.CheckMode.return_value = (0, {"name": ""})
    mc.lowcmd_thread = mock.MagicMock()
    mc.lowcmd_thread.IsAlive.return_value = False
    return mc


def test_a_takes_over_a_still_robot_and_restarts_the_stance(deploy):
    cfg, ctl = _go2stand()
    ctl.phase = Phase.BALANCE  # left over from an earlier run
    mc = _main(deploy, cfg, ctl)
    mc.switch_to_custom_controller()
    assert mc._state == State.CUSTOM_CTRL
    assert ctl.phase == Phase.STANCE and ctl._ramp_from is None


@pytest.mark.parametrize(
    "msg, reason",
    [
        (_message(gyro=(0.0, 0.6, 0.0)), "rotating"),
        (_message(joint_speed=1.0), "joint moving"),
    ],
)
def test_a_is_refused_while_the_robot_moves(deploy, capsys, msg, reason):
    cfg, ctl = _go2stand()
    mc = _main(deploy, cfg, ctl, msg=msg)
    mc.switch_to_custom_controller()
    assert mc._state == State.RECOVERY
    assert reason in capsys.readouterr().out
    mc.motion_switcher_client.ReleaseMode.assert_not_called()


def test_a_fall_asks_for_an_estop(deploy):
    cfg, ctl = _go2stand()
    mc = _main(deploy, cfg, ctl, state=State.CUSTOM_CTRL)
    ctl.phase = Phase.BALANCE
    upright = torch.zeros(cfg.obs_dim())
    upright[5] = -1.0  # gravity straight down the body: four-leg stance
    mc._act(upright)
    assert mc._estop_flag


def test_feedforward_reaches_the_motors_only_in_custom_control(deploy):
    cfg, ctl = _go2stand()
    ctl.feedforward = (torch.ones(12), torch.full((12,), 2.0))
    mc = _main(deploy, cfg, ctl, state=State.CUSTOM_CTRL)
    cmd = mc.action_to_lowcmd(torch.zeros(12))
    assert all(m.dq == 1.0 and m.tau == 2.0 for m in cmd.motor_cmd[:12])
    assert all(m.kp == 60.0 and m.kd == 3.0 for m in cmd.motor_cmd[:12])
    mc._state = State.RECOVERY
    cmd = mc.action_to_lowcmd(torch.zeros(12))
    assert all(m.dq == 0.0 and m.tau == 0.0 for m in cmd.motor_cmd[:12])


def test_go2stand_has_no_intermediate_state(deploy, capsys):
    cfg, ctl = _go2stand()
    mc = _main(deploy, cfg, ctl)
    mc.switch_to_intermediate()
    assert mc._state == State.RECOVERY
    assert "no intermediate" in capsys.readouterr().out


def _buttons(**pressed):
    names = ("A", "B", "X", "Y", "Up", "Down", "Left", "Right", "F1")
    return SimpleNamespace(**{n: pressed.get(n, [0, 0]) for n in names})


def _press(deploy, mc, **pressed):
    mc.remote_controller = _buttons(**pressed)
    handler = deploy.remote.RCHandler(mc)
    mc.request_custom_ctrl = mock.MagicMock()
    mc.request_emergency_stop = mock.MagicMock()
    handler._process_input()
    return mc


def test_b_kicks_up_only_once_engaged(deploy, capsys):
    cfg, ctl = _go2stand()
    ctl.on_button_b = mock.MagicMock()
    mc = _main(deploy, cfg, ctl, state=State.RECOVERY)
    _press(deploy, mc, B=[1, 0])
    ctl.on_button_b.assert_not_called()
    assert "press A first" in capsys.readouterr().out
    mc._state = State.CUSTOM_CTRL
    _press(deploy, mc, B=[1, 0])
    ctl.on_button_b.assert_called_once()


def test_a_and_x_are_unchanged(deploy):
    cfg, ctl = _go2stand()
    mc = _press(deploy, _main(deploy, cfg, ctl), A=[1, 0])
    mc.request_custom_ctrl.assert_called_once()
    mc = _press(deploy, _main(deploy, cfg, ctl), X=[1, 0])
    mc.request_emergency_stop.assert_called_once()


def test_gain_buttons_are_off_for_go2stand_only(deploy):
    cfg, ctl = _go2stand()
    mc = _press(deploy, _main(deploy, cfg, ctl), Up=[1, 0], Right=[1, 0])
    assert (mc.kp_mult, mc.kd_mult) == (1.0, 1.0)
    cfg, rl = _plain()
    mc = _press(deploy, _main(deploy, cfg, rl), Up=[1, 0], Right=[1, 0])
    assert mc.kp_mult == pytest.approx(1.1) and mc.kd_mult == pytest.approx(1.1)


def test_a_plain_policy_runs_as_before(deploy):
    cfg, rl = _plain()
    assert (cfg.ctrl_freq, cfg.kp, cfg.kd, cfg.exp_moving_avg) == (100, 30.0, 2.0, True)
    mc = _main(deploy, cfg, rl)
    mc.switch_to_custom_controller()
    assert mc._state == State.CUSTOM_CTRL
    torch.testing.assert_close(mc._act(torch.zeros(1)), torch.full((12,), 0.1))
    assert not mc._estop_flag
    mc = _press(deploy, mc, B=[1, 0])  # B does nothing for go2trot
