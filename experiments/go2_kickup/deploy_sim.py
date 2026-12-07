"""The course deploy's own control loop driving the simulated Go2.

DeployedGo2 runs go2_deploy.main_controller.MainController._control_loop --
the unmodified course code: custom buffers, observation builder, RLController,
moving average and LowCmd_ -- against MuJoCo instead of the robot. Only what
touches hardware is replaced:

* the Unitree SDK (DDS channels, motion switcher, CRC) by stand-ins, so the
  module imports without it;
* LowState_ by a message built from the simulator (IMU quaternion and gyro,
  joint angles and speeds in Unitree motor order);
* the LowCmd_ publisher by the motors: each tick's (q, kp, kd) per motor is
  tracked by the motor PD law at the physics rate, with the sim-to-real
  errors of the training env (latency, gain and strength errors, encoder
  offsets, friction);
* time.monotonic() by the simulation clock, which is what the CustomConfig's
  update_custom_buffers sees as t.

A (press_a) does what switch_to_custom_controller does once Unitree's sport
mode has been released: the state becomes CUSTOM_CTRL. B (press_b) sets the
remote's B button the way UnitreeRemoteController.parse_button does.
"""

import importlib.abc
import importlib.machinery
import math
import types
from dataclasses import dataclass
from types import SimpleNamespace
from unittest import mock

import mujoco
import numpy as np
import torch

from experiments.go2_kickup.model import build_mujoco, urdf_limits

LEGS = ("FL", "FR", "RL", "RR")
# Unitree's own stand, which the robot is in when A is pressed.
UNITREE_STAND = np.array(4 * [0.0, 0.67, -1.3])
SDK = ("unitree_sdk2py", "cyclonedds")


@dataclass
class Errors:
    """Sim-to-real errors (training's ranges: latency 0-20 ms, kp/kd
    x0.9-1.1, strength x0.9-1.05, friction 0.6-1.1, encoder offsets +/-0.02
    rad)."""

    kp_scale: float = 1.0  # PD gains scaled together (kp and kd)
    motor_strength: float = 1.0  # all motor torque scaled
    friction: float | None = None  # ground/foot friction, None = model's
    latency_s: float = 0.0  # delay between command and motor
    offsets: np.ndarray | None = None  # encoder bias: measured = true + offset

    @classmethod
    def draw(cls, rng):
        return cls(
            latency_s=rng.uniform(0.0, 0.02),
            kp_scale=rng.uniform(0.9, 1.1),
            offsets=rng.uniform(-0.02, 0.02, 12),
            motor_strength=rng.uniform(0.9, 1.05),
            friction=rng.uniform(0.6, 1.1),
        )


class Joints:
    """The 12 actuated joints of the MuJoCo model, canonical order."""

    def __init__(self, model):
        effort, _ = urdf_limits()
        names = [f"{leg}_{j}_joint" for leg in LEGS for j in ("hip", "thigh", "calf")]
        ids = [model.joint(n).id for n in names]
        self.qpos = model.jnt_qposadr[ids]
        self.dof = model.jnt_dofadr[ids]
        self.effort = np.array([effort[n] for n in names])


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
        if fullname.split(".")[0] in SDK:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        return _StubModule(spec.name)

    def exec_module(self, module):
        pass


def main_controller_module():
    """go2_deploy.main_controller, importable without the Unitree SDK."""
    import sys

    try:
        import unitree_sdk2py  # noqa: F401
    except ModuleNotFoundError:
        if not any(isinstance(f, _StubSDK) for f in sys.meta_path):
            sys.meta_path.insert(0, _StubSDK())
    import go2_deploy.main_controller as module

    return module


class _Clock:
    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        return self.t

    def sleep(self, seconds):
        pass


class DeployedGo2:
    """A Go2 in MuJoCo under the course deploy, from a loaded policy bundle
    (policy, cfg = go2_deploy.policy_bundle.load_bundle(...))."""

    def __init__(self, policy, cfg, errors=None, visual=False, on_substep=None):
        from go2_deploy.rl_controller import RLController
        from go2_deploy.state import State
        from go2_deploy.utility.deploy_utility import QGYM_TO_UNITREE_JOINT_IDX

        self.State = State
        self.policy, self.cfg = policy, cfg
        self.errors = errors or Errors()
        self.on_substep = on_substep
        self.to_unitree = QGYM_TO_UNITREE_JOINT_IDX.numpy()

        self.model = build_mujoco(visual=visual)
        if self.errors.friction is not None:
            self.model.geom_friction[:, 0] = self.errors.friction
        self.data = mujoco.MjData(self.model)
        self.J = Joints(self.model)
        self.feet = [self.model.body(f"{leg}_foot").id for leg in LEGS]
        self.dt = self.model.opt.timestep
        self.n_sub = round(1.0 / (cfg.ctrl_freq * self.dt))
        offsets = self.errors.offsets
        self.offsets = np.zeros(12) if offsets is None else np.asarray(offsets)
        self.delay = round(self.errors.latency_s / self.dt)
        self.t = 0.0
        self._commands = []  # (q, kp, kd) per physics step, for the latency

        module = main_controller_module()
        self.clock = _Clock()
        module.time = self.clock  # time.monotonic() inside main_controller
        mc = module.MainController.__new__(module.MainController)
        # What MainController.__init__ sets up, minus the SDK clients and the
        # threads (we call _control_loop ourselves, once per tick).
        mc._state = State.RECOVERY
        mc._estop_flag = mc._recovery_flag = mc._intermediate_flag = False
        mc._custom_ctrl_flag = mc._shutdown_flag = mc.shut_down = False
        mc.cfg = cfg
        mc.rl_controller = RLController(cfg, policy)
        mc.remote_controller = module.UnitreeRemoteController(cfg)
        mc.csv_logger = mock.MagicMock()
        mc.obs_vec_size = cfg.obs_dim()
        mc._init_buffers()
        mc._init_custom_buffers()
        mc.default_lowcmd = SimpleNamespace(
            motor_cmd=[
                SimpleNamespace(q=0.0, dq=0.0, tau=0.0, kp=cfg.kp, kd=cfg.kd)
                for _ in range(20)
            ]
        )
        mc.kp_mult = mc.kd_mult = 1.0
        mc.crc = SimpleNamespace(Crc=lambda cmd: 0)
        mc.lowcmd_publisher = SimpleNamespace(Write=self._on_lowcmd)
        self.mc = mc
        self._lowcmd = None
        self._stand_on_four_feet()

    # -- the robot under Unitree's stand, before A -----------------------

    def _stand_on_four_feet(self, settle_s=1.5):
        d = self.data
        d.qpos[:] = 0.0
        d.qpos[2] = 0.40
        d.qpos[3] = 1.0
        d.qpos[self.J.qpos] = UNITREE_STAND
        mujoco.mj_forward(self.model, d)
        for _ in range(int(settle_s / self.dt)):
            q, qd = d.qpos[self.J.qpos], d.qvel[self.J.dof]
            tau = 60.0 * (UNITREE_STAND - q) - 3.0 * qd
            d.qfrc_applied[:] = 0.0
            d.qfrc_applied[self.J.dof] = np.clip(tau, -self.J.effort, self.J.effort)
            mujoco.mj_step(self.model, d)
        d.qvel[:] = 0.0

    # -- remote ------------------------------------------------------------

    def press_a(self):
        self.mc._state = self.State.CUSTOM_CTRL

    def press_b(self, down=True):
        rc = self.mc.remote_controller
        rc.B[1] = rc.B[0]
        rc.B[0] = 1 if down else 0

    # -- one control tick ----------------------------------------------------

    def _lowstate(self):
        d = self.data
        q = d.qpos[self.J.qpos] + self.offsets
        qd = d.qvel[self.J.dof]
        motors = [SimpleNamespace(q=0.0, dq=0.0, ddq=0.0) for _ in range(20)]
        for n in range(12):  # canonical joint n is Unitree motor to_unitree[n]
            motors[self.to_unitree[n]] = SimpleNamespace(q=q[n], dq=qd[n], ddq=0.0)
        return SimpleNamespace(
            imu_state=SimpleNamespace(
                quaternion=[float(v) for v in d.qpos[3:7]],  # w x y z
                gyroscope=[float(v) for v in d.qvel[3:6]],  # body frame
            ),
            motor_state=motors,
            wireless_remote=bytes(40),
        )

    def _on_lowcmd(self, lowcmd):
        cmd = lowcmd.motor_cmd
        q, kp, kd = np.zeros(12), np.zeros(12), np.zeros(12)
        for n in range(12):
            m = cmd[self.to_unitree[n]]
            q[n], kp[n], kd[n] = m.q, m.kp, m.kd
        self._lowcmd = (q, kp, kd)

    def tick(self):
        """One deploy control period: _control_loop, then the motors."""
        self.clock.t = self.t
        self.mc.last_lowstate_msg = self._lowstate()
        self.mc._control_loop()
        command = self._lowcmd
        e = self.errors
        for _ in range(self.n_sub):
            self._commands.append(command)
            if len(self._commands) > self.delay + 1:
                self._commands.pop(0)
            q_des, kp, kd = self._commands[0]
            d = self.data
            q = d.qpos[self.J.qpos] + self.offsets
            qd = d.qvel[self.J.dof]
            tau = e.kp_scale * (kp * (q_des - q) - kd * qd)
            tau = np.clip(tau, -self.J.effort, self.J.effort) * e.motor_strength
            d.qfrc_applied[:] = 0.0
            d.qfrc_applied[self.J.dof] = tau
            mujoco.mj_step(self.model, d)
            if self.on_substep is not None:
                self.on_substep(self)
        self.t += 1.0 / self.cfg.ctrl_freq

    # -- what the policy and the robot are doing -------------------------------

    @property
    def phase(self):
        """The policy's kick-up phase name (gym/envs/go2/go2stand_kickup.py)."""
        from gym.envs.go2.go2stand_kickup import PHASE_NAMES

        p = int(self.policy.kickup.phase)
        return PHASE_NAMES[p] if p >= 0 else "IDLE"

    @property
    def handover_stage(self):
        return int(self.policy.kickup.handover_stage)

    def pitch_and_rate(self):
        R = self.data.xmat[1].reshape(3, 3)
        return math.atan2(R[0, 2], R[2, 2]), float(self.data.qvel[4])

    def stage(self):
        """Curriculum stage whose start set holds the true state."""
        return int(self.policy.kickup.stage_needed(*self.pitch_and_rate()))

    def handstand_error(self):
        """Angle between the body and the trained handstand attitude."""
        p = float(self.policy.kickup.base_pitch)
        target = np.array(
            [[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]]
        )
        R = self.data.xmat[1].reshape(3, 3)
        return math.acos(np.clip((np.trace(target.T @ R) - 1) / 2, -1, 1))

    def rear_clear(self):
        return min(self.data.xpos[f][2] for f in self.feet[2:]) > 0.10 + 0.022

    def front_mid(self):
        return np.mean([self.data.xpos[f][:2] for f in self.feet[:2]], axis=0)


def load_policy(bundle_dir):
    """(policy, cfg) from a bundle, as go2_deploy.deploy --bundle loads it."""
    from go2_deploy.policy_bundle import load_bundle

    return load_bundle(bundle_dir)


def export_checkpoint(run_name, checkpoint, out_dir):
    """scripts/export_go2_policy.py for one checkpoint of
    logs/go2stand/<run_name> (it always takes the newest): the same
    setup_actor and export_bundle, with select_model pointed at
    model_<checkpoint>.pt."""
    import go2_deploy.rl_controller as rl_controller
    from go2_deploy.deploy_config import DeployConfig
    from go2_deploy.policy_bundle import export_bundle
    from go2_deploy.utility.import_custom_impl import load_custom_impl

    cfg = DeployConfig(load_custom_impl("go2stand"))
    with mock.patch.object(
        rl_controller,
        "select_model",
        lambda run_dir, ckpt: f"model_{checkpoint}.pt",
    ):
        actor = rl_controller.setup_actor(run_name, cfg)
    export_bundle(actor, cfg, out_dir, {"run_dir": cfg.run_dir})


def export_untrained(out_dir, policy_stage):
    """A bundle with an untrained network, handing over inside
    ``policy_stage``: for checking the kick-up before any training."""
    import gym.envs  # noqa: F401
    from go2_deploy.deploy_config import DeployConfig
    from go2_deploy.policy_bundle import export_bundle
    from go2_deploy.utility.import_custom_impl import load_custom_impl
    from gym.utils.task_registry import task_registry

    env_cfg, train_cfg = task_registry.get_cfgs(name="go2stand")
    env_cfg.env.num_envs = 1
    train_cfg.runner.device = "cpu"
    train_cfg.logging.enable_local_saving = False
    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    task_registry.set_log_dir_name(train_cfg)
    env = task_registry.make_env(
        name="go2stand", env_cfg=env_cfg, device="cpu", headless=True
    )
    actor = task_registry.make_alg_runner(env, train_cfg).alg.actor
    actor.kickup.handover_stage.fill_(int(policy_stage))
    with torch.no_grad():
        for p in actor.NN.parameters():
            p.zero_()  # the network holds the default pose: action 0
    export_bundle(actor, DeployConfig(load_custom_impl("go2stand")), out_dir)
