"""Stance -> kick-up -> balance, all in one control loop.

Stands in for RLController (the course deploy's policy runner) when the task
is go2stand: Go2StandBase.make_controller in
go2_deploy/custom_implementation/go2stand.py builds it around the exported
policy. MainController and RCHandler find its extra behaviour through these
attributes, which a plain RLController does not have:

    feedforward          (joint speed target, torque) to send with this
                         tick's target, or None
    fallen               set by act(): the robot tipped past the trained
                         limit, so MainController e-stops
    engage()             A was accepted: start over from STANCE
    engage_refusal(mc)   why A must be refused right now, or None
    on_button_b()        B: start the kick-up
    allow_intermediate   False: no INTERMEDIATE hold
    fixed_gains          True: the D-pad / keyboard kp, kd tweaks are off,
                         the policy only knows its trained gains
    status()             a line for the terminal

From A on, every tick publishes a PD target at the trained rate and gains;
phases change between ticks, never through a mode switch, so there is no
window with the motors uncommanded.

    STANCE   ease from the measured pose to the kick-up's start pose (or the
             four-leg stand without one) over stance_ramp_s, then hold it.
             B starts the kick-up.
    KICKUP   follow the kick-up's commands until it reports done.
    BALANCE  the trained policy through TargetPipeline. Past fall_tilt from
             the handstand attitude it asks for an e-stop.
"""

import math
import os
from enum import Enum, auto

import torch


class Phase(Enum):
    STANCE = auto()
    KICKUP = auto()
    BALANCE = auto()


class ObsLayout:
    """Slices of the deploy observation vector, from cfg.obs_vector."""

    def __init__(self, cfg):
        start = 0
        self.slices = {}
        for name in cfg.obs_vector:
            size = cfg.obs_sizes[name]
            self.slices[name] = slice(start, start + size)
            start += size
        self.dof_pos_scale = torch.as_tensor(
            getattr(cfg.DeployScaling, "dof_pos_obs", 1.0), dtype=torch.float
        )
        self.gravity_scale = torch.as_tensor(
            getattr(cfg.DeployScaling, "projected_gravity", 1.0), dtype=torch.float
        )
        self.ang_vel_scale = torch.as_tensor(
            getattr(cfg.DeployScaling, "base_ang_vel", 1.0), dtype=torch.float
        )

    def joint_offsets(self, obs):
        """Measured joint angles minus the default pose, radians."""
        return obs[self.slices["dof_pos_obs"]] * self.dof_pos_scale

    def gravity(self, obs):
        return obs[self.slices["projected_gravity"]] * self.gravity_scale

    def pitch_and_rate(self, obs):
        """Trunk pitch about the world y axis (pi/2 is vertical, nose down
        positive) from the measured gravity direction, and the body pitch
        rate from the gyro. Gravity in the base frame is (sin p, 0, -cos p)
        for a pure pitch p."""
        g = self.gravity(obs)
        w = obs[self.slices["base_ang_vel"]] * self.ang_vel_scale
        return math.atan2(g[0].item(), -g[2].item()), w[1].item()


class Go2StandController:
    allow_intermediate = False
    fixed_gains = True

    def __init__(self, cfg, settings, policy, pipeline, kickup=None):
        """cfg: the DeployConfig (obs layout, default pose, rate).
        settings: Go2StandBase.Controller (stance, limits, handstand pitch).
        policy: observation vector -> raw action (the exported actor)."""
        self.cfg = cfg
        self.settings = settings
        self.policy = policy
        self.pipeline = pipeline
        self.kickup = kickup
        self.layout = ObsLayout(cfg)
        p = settings.handstand_pitch
        self.handstand_gravity = torch.tensor([math.sin(p), 0.0, -math.cos(p)])
        default = torch.as_tensor(cfg.default_dof_pos, dtype=torch.float)
        self.default_dof_pos = default
        stance = torch.as_tensor(settings.stance_dof_pos, dtype=torch.float)
        self.stance_offset = stance - default
        self.stance_torque = torch.zeros(12)
        if kickup is not None:
            # Stand where the kick-up starts, held up by its static torque.
            command = kickup.stance_command()
            self.stance_offset = command.q - default
            self.stance_torque = command.tau
        self.dt = 1.0 / cfg.ctrl_freq
        self.engage()

    # -- operator requests ----------------------------------------------

    def engage(self):
        """Called on entering CUSTOM_CTRL: start over from STANCE."""
        self.phase = Phase.STANCE
        self._phase_t = 0.0
        self._ramp_from = None
        self._kickup_requested = False
        self.feedforward = None
        self.fallen = False

    def engage_refusal(self, main_controller):
        """Why A must be refused right now, or None. The controller takes the
        robot only when it stands still and upright."""
        from go2_deploy.utility import deploy_utility

        with main_controller.last_lowstate_msg_lock:
            msg = main_controller.last_lowstate_msg
        if msg is None:
            return "no LowState received yet"
        s = self.settings
        rate = torch.tensor(msg.imu_state.gyroscope).norm().item()
        speed = max(abs(m.dq) for m in msg.motor_state[:12])
        gravity = deploy_utility._get_obs_projected_gravity(main_controller, msg)
        upright = -gravity[2].item()
        if rate > s.engage_max_body_rate:
            return f"body rotating at {rate:.2f} rad/s"
        if speed > s.engage_max_joint_speed:
            return f"a joint moving at {speed:.2f} rad/s"
        if upright < s.engage_min_upright:
            return "not standing upright"
        return None

    def request_kickup(self):
        """B. Only from a settled stance, and only with a kick-up loaded."""
        if self.kickup is None:
            print("B ignored: no kick-up is loaded")
            return
        if self.phase != Phase.STANCE or not self.stance_settled:
            print("B ignored: wait until the stance ramp has finished")
            return
        self._kickup_requested = True

    on_button_b = request_kickup

    @property
    def stance_settled(self):
        return (
            self.phase == Phase.STANCE and self._phase_t >= self.settings.stance_ramp_s
        )

    def status(self):
        return f"go2stand phase: {self.phase.name}"

    # -- control tick ---------------------------------------------------

    def act(self, obs):
        """One control tick: target offset from the default pose, radians.

        Also sets ``feedforward`` -- (joint speed target, torque) to send
        with this target, canonical order, or None for zero -- and
        ``fallen``, which asks the caller to e-stop."""
        self.feedforward = None
        if self.phase == Phase.STANCE and self._kickup_requested:
            self._kickup_requested = False
            self.kickup.start(self.layout.joint_offsets(obs) + self.default_dof_pos)
            self._enter(Phase.KICKUP)

        if self.phase == Phase.STANCE:
            target = self._stance(obs)
        elif self.phase == Phase.KICKUP:
            command = self.kickup.command(self._phase_t)
            target = self.pipeline.track(command.q - self.default_dof_pos)
            self.feedforward = (command.dq, command.tau)
            if self.kickup.done(self._phase_t, *self.layout.pitch_and_rate(obs)):
                # The pipeline already holds this tick's target as "previous",
                # so the policy's first step filters and slews from it.
                self._enter(Phase.BALANCE)
                self._phase_t -= self.dt  # the += below lands it on 0
        else:
            if self.tilt(obs) > self.settings.fall_tilt:
                self.fallen = True
                return self.pipeline.previous.clone()
            with torch.no_grad():
                action = self.policy(obs)
            target = self.pipeline(action)

        self._phase_t += self.dt
        return target

    def tilt(self, obs):
        """Radians between the measured gravity direction and the one the
        trained handstand attitude would show."""
        g = self.layout.gravity(obs)
        cos = torch.dot(g, self.handstand_gravity) / (
            g.norm() * self.handstand_gravity.norm()
        ).clamp(min=1e-9)
        return torch.acos(cos.clamp(-1.0, 1.0)).item()

    # -- phases ---------------------------------------------------------

    def _enter(self, phase):
        self.phase = phase
        self._phase_t = 0.0

    def _stance(self, obs):
        if self._ramp_from is None:
            # First tick after the take-over: start from where the robot IS,
            # so the first command does not jerk it.
            self._ramp_from = self.layout.joint_offsets(obs).clone()
        s = min(self._phase_t / self.settings.stance_ramp_s, 1.0)
        s = s * s * (3.0 - 2.0 * s)  # smoothstep: zero speed at both ends
        if self.stance_torque.any():
            self.feedforward = (torch.zeros(12), s * self.stance_torque)
        return self.pipeline.track(
            self._ramp_from + s * (self.stance_offset - self._ramp_from)
        )


def build_controller(cfg, settings, policy, policy_stage, kickup=None):
    """The controller around ``policy``, with the kick-up plan at
    settings.kickup_plan handing over inside ``policy_stage`` -- the
    curriculum stage the policy's training run reached."""
    from go2_deploy.go2stand.kickup import planned_kickup
    from go2_deploy.go2stand.pipeline import TargetPipeline

    plan = settings.kickup_plan
    if kickup is None and plan and os.path.exists(plan):
        kickup = planned_kickup(settings, policy_stage)
        print(f"kick-up: {plan}, hands over inside curriculum stage {policy_stage}")
    elif kickup is None:
        print(f"kick-up: no plan at {plan}; B will be refused")
    pipeline = TargetPipeline.from_settings(
        settings, cfg.default_dof_pos, 1.0 / cfg.ctrl_freq
    )
    return Go2StandController(cfg, settings, policy, pipeline, kickup=kickup)
