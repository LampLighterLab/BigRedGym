"""Stance -> kick-up -> balance, all in one control loop.

Engaged by A (MainController.switch_to_custom_controller) while the robot
stands still in Unitree's sport mode. From then on every tick publishes a PD
target at the trained rate and gains; phases change between ticks, never
through a mode switch, so there is no window with the motors uncommanded.

    STANCE   ease from the measured pose to the kick-up's start pose (or
             cfg.stance_dof_pos without one) over cfg.stance_ramp_s, then
             hold it. B starts the kick-up.
    KICKUP   follow the kick-up's commands until it reports done.
    BALANCE  the trained policy through TargetPipeline. Past cfg.fall_tilt
             from the handstand attitude it asks for an e-stop.
"""

import math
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
    def __init__(self, cfg, actor, pipeline, handstand_gravity, kickup=None):
        """handstand_gravity: projected gravity (base frame) at the trained
        handstand attitude, for the fall check."""
        self.cfg = cfg
        self.actor = actor
        self.pipeline = pipeline
        self.kickup = kickup
        self.layout = ObsLayout(cfg)
        self.handstand_gravity = torch.as_tensor(handstand_gravity, dtype=torch.float)
        self.stance_offset = cfg.stance_dof_pos - cfg.default_dof_pos
        self.stance_torque = torch.zeros(12)
        if kickup is not None:
            # Stand where the kick-up starts, held up by its static torque.
            stance = kickup.stance_command()
            self.stance_offset = stance.q - cfg.default_dof_pos
            self.stance_torque = stance.tau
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

    def request_kickup(self):
        """B. Only from a settled stance, and only with a kick-up loaded."""
        if self.kickup is None:
            print("B ignored: no kick-up is loaded yet")
            return
        if self.phase != Phase.STANCE or not self.stance_settled:
            print("B ignored: wait until the stance ramp has finished")
            return
        self._kickup_requested = True

    @property
    def stance_settled(self):
        return self.phase == Phase.STANCE and self._phase_t >= self.cfg.stance_ramp_s

    # -- control tick ---------------------------------------------------

    def act(self, obs):
        """One control tick. Returns (target offset from cfg.default_dof_pos
        in radians, fallen). ``fallen`` asks the caller to e-stop.

        Also sets ``self.feedforward``: (joint speed target, torque) to send
        with this tick's target, canonical order, or None for zero."""
        self.feedforward = None
        if self.phase == Phase.STANCE and self._kickup_requested:
            self._kickup_requested = False
            self.kickup.start(self.layout.joint_offsets(obs) + self.cfg.default_dof_pos)
            self._enter(Phase.KICKUP)

        if self.phase == Phase.STANCE:
            target = self._stance(obs)
        elif self.phase == Phase.KICKUP:
            command = self.kickup.command(self._phase_t)
            target = self.pipeline.track(command.q - self.cfg.default_dof_pos)
            self.feedforward = (command.dq, command.tau)
            if self.kickup.done(self._phase_t, *self.layout.pitch_and_rate(obs)):
                # The pipeline already holds this tick's target as "previous",
                # so the policy's first step filters and slews from it.
                self._enter(Phase.BALANCE)
                self._phase_t -= self.dt  # the += below lands it on 0
        else:
            if self.tilt(obs) > self.cfg.fall_tilt:
                return self.pipeline.previous.clone(), True
            with torch.no_grad():
                action = self.actor.act_inference(obs.unsqueeze(0))
            target = self.pipeline(action)

        self._phase_t += self.dt
        return target, False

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
        s = min(self._phase_t / self.cfg.stance_ramp_s, 1.0)
        s = s * s * (3.0 - 2.0 * s)  # smoothstep: zero speed at both ends
        if self.stance_torque.any():
            self.feedforward = (torch.zeros(12), s * self.stance_torque)
        return self.pipeline.track(
            self._ramp_from + s * (self.stance_offset - self._ramp_from)
        )


def build_controller(cfg, kickup=None):
    """Load the trained actor and a one-robot env for its constants, and the
    kick-up plan at cfg.kickup_plan if there is one."""
    import os

    from go2_deploy.go2stand.kickup import PlannedKickup
    from go2_deploy.go2stand.policy import load_policy
    from go2_deploy.go2stand.pipeline import TargetPipeline

    actor, env = load_policy(cfg.load_run, cfg.checkpoint)
    gravity = env._target_projected_gravity[0].cpu()
    plan = getattr(cfg, "kickup_plan", None)
    if kickup is None and plan and os.path.exists(plan):
        stage = int(env.curriculum_stage_max)
        kickup = PlannedKickup.from_file(plan, env.cfg, policy_stage=stage)
        print(f"kick-up: {plan}, hands over inside curriculum stage {stage}")
    elif kickup is None:
        print(f"kick-up: no plan at {plan}; B will be refused")
    return Go2StandController(
        cfg, actor, TargetPipeline.from_env(env), gravity, kickup=kickup
    )
