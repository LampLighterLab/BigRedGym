"""The kick-up: four-leg stance -> handstand, inside our controller.

Go2StandController needs this shape from a kick-up:

    kickup.stance_command()      -- KickupCommand to stand in before the kick:
                                    the plan's start pose with the torque that
                                    holds it up, so the kick starts from the
                                    state it was planned from
    kickup.start(q_abs)          -- called once, with the measured joint angles
    kickup.command(t)            -- KickupCommand(q, dq, tau) t seconds after
                                    start: absolute PD target, target joint
                                    speed and feedforward torque, canonical
                                    joint order (FL FR RL RR x hip thigh calf)
    kickup.done(t, pitch, rate)  -- True once the robot is somewhere the
                                    balance policy was trained to catch; the
                                    controller hands over on that tick, with
                                    no state switch and no gap in commands

``pitch`` is the trunk pitch about the world y axis (pi/2 is vertical) and
``rate`` the body pitch rate, both from the IMU.

PlannedKickup plays a trajectory-optimized plan (experiments/go2_kickup):
a crouch on all four feet, then a kick that swings the rear legs up while the
front feet stay planted. The motors track it with the policy's own PD gains,
so there is no gain switch at the hand-over -- but only with the plan's joint
speeds and torques fed forward: measured in MuJoCo, PD on the positions alone
never gets up (78.8 deg) and without the torques it flips over.
"""

import math
from typing import NamedTuple, Protocol

import numpy as np
import torch


class KickupCommand(NamedTuple):
    q: torch.Tensor  # absolute joint target, radians
    dq: torch.Tensor  # joint speed target, rad/s
    tau: torch.Tensor  # feedforward torque, Nm


class Kickup(Protocol):
    def stance_command(self) -> KickupCommand: ...

    def start(self, q_abs: torch.Tensor) -> None: ...

    def command(self, t: float) -> KickupCommand: ...

    def done(self, t: float, pitch: float, rate: float) -> bool: ...


# Canonical joint n -> planar plan joint (front thigh, front calf, rear
# thigh, rear calf); None is a hip, which the planar plan holds at zero.
_PLAN_JOINT = (None, 0, 1, None, 0, 1, None, 2, 3, None, 2, 3)


class CurriculumStages:
    """Which go2stand curriculum stage first spawns a given lean and rate.

    The balance policy only ever started from the states its curriculum drew
    (gym/envs/go2/go2stand_curriculum.py, HandstandPendulum.sample), so the
    lowest stage whose set contains a state is how far training must have got
    before that state was something the policy had practised catching.

    The pendulum constants and stage energies are passed in as numbers (the
    deploy config writes them out) so the robot never imports the training
    code; tests/unit_tests/test_go2stand_deploy.py checks they reproduce
    HandstandPendulum exactly.
    """

    GRAVITY = 9.81

    def __init__(self, mass, length, inertia, base_pitch, lean_cap, energies):
        self.mgl = mass * self.GRAVITY * length
        self.inertia = float(inertia)
        self.base_pitch = float(base_pitch)
        self.lean_cap = float(lean_cap)
        self.epsilon = [float(e) for e in energies]

    def max_lean_at_rest(self, epsilon):
        argument = 1.0 - epsilon / self.mgl
        return math.pi if argument <= -1.0 else math.acos(argument)

    def rate_band(self, theta, epsilon):
        gap = self.mgl * (1.0 - math.cos(theta))
        lo = math.sqrt(max(2.0 * (gap - epsilon) / self.inertia, 0.0))
        hi = math.sqrt(max(2.0 * (gap + epsilon) / self.inertia, 0.0))
        return lo, hi

    def needed(self, pitch, rate):
        """Stage index, or None if no stage contains the state."""
        theta = float(pitch) - self.base_pitch
        rate = float(rate)
        for i, eps in enumerate(self.epsilon):
            cap = min(self.max_lean_at_rest(eps), self.lean_cap)
            if abs(theta) > cap:
                continue
            lo, hi = self.rate_band(theta, eps)
            # Past the at-rest lean the sampler only draws inward motion.
            if lo <= abs(rate) <= hi and (lo == 0.0 or rate * theta <= 0.0):
                return i
        return None


class PlannedKickup:
    """Play a kick-up plan; hand over when the balance policy can take it.

    Hand-over, checked every tick after lift-off:
      * the state is inside a curriculum stage the policy reached
        (``policy_stage``, from the checkpoint) -- the normal case;
      * or the state has got ``worsen_stages`` stages worse than the best it
        reached -- the kick is past its best moment and will not come back
        on its own, so the policy gets it now rather than later;
      * or the plan has ended ``grace_s`` ago.
    """

    def __init__(
        self,
        plan,
        stages,
        policy_stage,
        hip_target,
        worsen_stages=2,
        grace_s=0.25,
    ):
        """plan: mapping with t, q (7 x N), qd, tau (4 x N, per leg PAIR),
        liftoff_index. hip_target: the balance pose's four hip angles
        (FL FR RL RR), reached by the end of the swing."""
        self.t = np.asarray(plan["t"], dtype=float)
        self.q = np.asarray(plan["q"], dtype=float)[3:]
        self.qd = np.asarray(plan["qd"], dtype=float)[3:]
        self.tau = np.asarray(plan["tau"], dtype=float)
        self.liftoff = float(self.t[int(plan["liftoff_index"])])
        self.duration = float(self.t[-1])
        self.stages = stages
        self.policy_stage = int(policy_stage)
        self.hip_target = np.asarray(hip_target, dtype=float)
        self.worsen_stages = worsen_stages
        self.grace_s = grace_s
        self._best = None

    @classmethod
    def from_file(cls, path, stages, policy_stage, hip_target, **kwargs):
        with np.load(path) as plan:
            return cls(dict(plan), stages, policy_stage, hip_target, **kwargs)

    @property
    def start_pose(self):
        """The plan's first joint angles, canonical order."""
        return self.command(0.0).q

    def stance_command(self):
        """Stand in the start pose, the plan's static torque fed forward.

        Measured in MuJoCo: on PD alone the calves sag ~0.1 rad under the
        robot's weight, the kick starts from the wrong state and overshoots
        the handstand by 8 deg (hand-over stage 0 -> 8)."""
        c = self.command(0.0)
        return KickupCommand(c.q, torch.zeros(12), c.tau)

    def start(self, q_abs):
        self._best = None
        error = (
            (torch.as_tensor(q_abs, dtype=torch.float) - self.start_pose).abs().max()
        )
        if error > 0.15:
            print(f"kick-up: starting {error:.2f} rad away from the planned stance")

    def _interp(self, rows, t):
        return np.array([np.interp(t, self.t, row) for row in rows])

    def command(self, t):
        t = float(t)
        after = t >= self.duration
        tc = min(max(t, 0.0), self.duration)
        q4, qd4 = self._interp(self.q, tc), self._interp(self.qd, tc)
        tau4 = self._interp(self.tau, tc) / 2.0  # a pair's torque, per motor
        if after:
            qd4[:] = 0.0
        # Hips ease from zero (the planar plan's) to the balance pose over the
        # swing, with zero speed at both ends.
        s = np.clip((tc - self.liftoff) / (self.duration - self.liftoff), 0.0, 1.0)
        hips = self.hip_target * s * s * (3.0 - 2.0 * s)
        q, dq, tau = np.zeros(12), np.zeros(12), np.zeros(12)
        for n, j in enumerate(_PLAN_JOINT):
            if j is None:
                q[n] = hips[n // 3]
            else:
                q[n], dq[n], tau[n] = q4[j], qd4[j], tau4[j]
        as_t = lambda v: torch.as_tensor(v, dtype=torch.float)  # noqa: E731
        return KickupCommand(as_t(q), as_t(dq), as_t(tau))

    def done(self, t, pitch, rate):
        if t < self.liftoff:
            return False
        needed = self.stages.needed(pitch, rate)
        if needed is not None and needed <= self.policy_stage:
            return True
        rank = len(self.stages.epsilon) if needed is None else needed
        if self._best is None or rank < self._best:
            self._best = rank
        if rank >= self._best + self.worsen_stages and self._best < len(
            self.stages.epsilon
        ):
            return True
        return t >= self.duration + self.grace_s


def planned_kickup(settings, policy_stage, path=None):
    """The shipped kick-up plan, handing over inside ``policy_stage``, from
    the deploy settings (Go2StandBase.Controller)."""
    s = settings
    stages = CurriculumStages(
        s.pendulum_mass,
        s.pendulum_length,
        s.pendulum_inertia,
        s.handstand_pitch,
        s.stage_lean_cap,
        s.stage_energies,
    )
    hips = (-s.front_hip_target, s.front_hip_target)
    hips += (s.rear_hip_target, -s.rear_hip_target)
    path = s.kickup_plan if path is None else path
    return PlannedKickup.from_file(path, stages, int(policy_stage), hips)
