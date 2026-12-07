"""The kick-up and its hand-over to the balance policy, inside the policy.

The course deploy (go2_deploy, unchanged) runs one policy at 100 Hz:
observation in, joint-target offset out, an exponential moving average on
the offset, then a position-only PD command (kp 30, kd 2). There is no hook
for a second controller, so the whole sequence lives in the exported policy
itself, as TorchScript state that persists between calls:

    STANCE   from A: ease from the pose Unitree's stand left the robot in to
             the kick-up's crouch, over stance_ramp_s, then hold it
    KICK     once B has been pressed, the crouch has settled and the robot is
             still: play the trajectory-optimized plan, with pitch feedback
             on the front thighs once the rear feet leave the ground
    BALANCE  the trained network, from the first tick the robot is inside
             curriculum stage cfg.kickup.handover_stage -- states the
             training starts a share of its episodes from
    FALLEN   tipped more than fall_tilt from the handstand: targets follow
             the measured joints, so the motors only damp (kd) -- the robot
             folds instead of fighting; press X as usual

Two observation entries drive it, written by the deploy's CustomConfig
(go2_deploy/custom_implementation/go2stand.py) and zero in training:
seconds since custom control started (it restarts at 0 on every A, which is
what resets this state machine), and 1.0 once B has been pressed.

How the plan becomes position targets. The plan (experiments/go2_kickup,
gym/envs/go2/go2stand_kickup_plan.json) gives joint angles q, speeds dq and
torques tau. A motor running tau_m = kp (q* - q_m) - kd dq_m delivers exactly
tau + kp (q - q_m) + kd (dq - dq_m) -- the plan's torque plus PD around the
plan -- when q* = q + (tau + kd dq) / kp. The deploy's moving average,
y = alpha u + (1 - alpha) y_prev, is inverted exactly because the policy
observes y_prev (the dof_pos_target observation): u = (y - (1 - alpha)
y_prev) / alpha. So the motors see the converted plan with no filter lag.

Measured in MuJoCo (experiments/go2_kickup/closed_loop.py), the plan alone at
kp 30 / kd 2 undershoots the handstand by 8 degrees; the pitch feedback brings
it to 92 degrees on the nominal robot, and over 40 draws of the training's
sim-to-real errors the hand-over state is inside curriculum stage 4 at the
median and stage 11 at worst (plan alone: stage 10 median, 17 worst).
"""

import json
import math
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn

PLAN_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "go2stand_kickup_plan.json"
)

# Values of KickupThenBalance.phase (forward() spells them as literals:
# TorchScript cannot read module globals).
STANCE, KICK, BALANCE, FALLEN = 0, 1, 2, 3
PHASE_NAMES = ("STANCE", "KICK", "BALANCE", "FALLEN")

# Canonical joint n (FL FR RL RR x hip thigh calf) -> planar plan joint
# (front thigh, front calf, rear thigh, rear calf); -1 is a hip, which the
# planar plan holds at zero.
_PLAN_JOINT = (-1, 0, 1, -1, 0, 1, -1, 2, 3, -1, 2, 3)
FRONT_THIGHS = (1, 4)
REAR_THIGHS = (7, 10)
GRAVITY = 9.81


def load_plan(path=PLAN_FILE):
    with open(path) as f:
        plan = json.load(f)
    return {k: np.asarray(v) if isinstance(v, list) else v for k, v in plan.items()}


def plan_targets(plan, kp, kd, hip_target, dt):
    """The plan as absolute PD targets on a uniform ``dt`` grid.

    Returns a dict: ``grid`` (K x 12) targets at k * dt (rows past the plan's
    end repeat its last state), ``hold`` (12) the end pose held still,
    ``pitch`` / ``rate`` (K) the planned trunk pitch and pitch rate,
    ``stance`` (12) the start pose with its static torque, ``stance_offset``
    (12) that torque as a target offset, and ``liftoff`` / ``duration`` in
    seconds. hip_target: the four hip angles of the balance pose (FL FR RL
    RR), eased in over the swing with zero speed at both ends. The stance is
    the start pose held by plan["tau_static"], the measured static torques.
    """
    t = np.asarray(plan["t"], dtype=float)
    q = np.asarray(plan["q"], dtype=float)
    qd = np.asarray(plan["qd"], dtype=float)
    tau = np.asarray(plan["tau"], dtype=float) / 2.0  # a leg pair's, per motor
    liftoff = float(t[int(plan["liftoff_index"])])
    duration = float(t[-1])
    hip_target = np.asarray(hip_target, dtype=float)

    def row(tc, still=False):
        q4 = np.array([np.interp(tc, t, q[3 + j]) for j in range(4)])
        qd4 = (
            np.zeros(4)
            if still
            else np.array([np.interp(tc, t, qd[3 + j]) for j in range(4)])
        )
        tau4 = np.array([np.interp(tc, t, tau[j]) for j in range(4)])
        s = np.clip((tc - liftoff) / (duration - liftoff), 0.0, 1.0)
        hips = hip_target * s * s * (3.0 - 2.0 * s)
        out = np.zeros(12)
        for n, j in enumerate(_PLAN_JOINT):
            if j < 0:
                out[n] = hips[n // 3]
            else:
                out[n] = q4[j] + (tau4[j] + kd * qd4[j]) / kp
        return out

    steps = int(math.ceil(duration / dt)) + 2
    times = np.minimum(np.arange(steps) * dt, duration)
    q0 = np.zeros(12)
    for n, j in enumerate(_PLAN_JOINT):
        if j >= 0:
            q0[n] = q[3 + j][0]
    # The crouch holds the start pose with the torque measured to hold it
    # (optimize.static_hold_torque): the plan's own first torque already
    # accelerates into the kick.
    stance_offset = np.asarray(plan["tau_static"], dtype=float) / kp
    return {
        "grid": np.stack([row(tc) for tc in times]),
        "hold": row(duration, still=True),
        "pitch": np.interp(times, t, q[2]),
        "rate": np.interp(times, t, qd[2]),
        "stance": q0 + stance_offset,
        "stance_offset": stance_offset,
        "liftoff": liftoff,
        "duration": duration,
    }


def stage_table(pendulum, energies):
    """Per-stage constants for KickupThenBalance's stage test, which must
    reproduce HandstandPendulum.sample's sets: (lean cap per stage, energies,
    m g l, inertia, base pitch)."""
    caps = [
        min(pendulum.max_lean_at_rest(float(e)), pendulum.lean_cap) for e in energies
    ]
    mgl = pendulum.mass * GRAVITY * pendulum.length
    return (
        caps,
        [float(e) for e in energies],
        mgl,
        pendulum.inertia,
        pendulum.base_pitch,
    )


class KickupThenBalance(nn.Module):
    """forward(obs, balance) -> raw action, one control tick.

    obs is the deploy observation vector (1-D, scaled as the network sees
    it); balance is the trained network's raw action for that obs. Returns
    the raw action the deploy multiplies by the action scale.
    """

    def __init__(
        self,
        layout: Dict[str, Tuple[int, int]],
        obs_scale: torch.Tensor,
        action_scale: torch.Tensor,
        default_dof_pos: torch.Tensor,
        max_target: float,
        alpha: float,
        plan: Dict,
        plan_dt: float,
        stage_caps: List[float],
        stage_energies: List[float],
        mgl: float,
        inertia: float,
        base_pitch: float,
        settings,
    ):
        super().__init__()
        self.i_gyro = layout["base_ang_vel"][0]
        self.i_gravity = layout["projected_gravity"][0]
        self.i_q = layout["dof_pos"][0]
        self.i_dq = layout["dof_vel"][0]
        self.i_target = layout["dof_pos_target"][0]
        self.i_command = layout["command"][0]
        self.max_target = float(max_target)
        self.alpha = float(alpha)
        self.plan_dt = float(plan_dt)
        self.liftoff = float(plan["liftoff"])
        self.duration = float(plan["duration"])
        self.final_pitch = float(plan["pitch"][-1])
        # The "past its best" hand-over only counts once the plan is near the
        # handstand: mid-swing the state crosses the high stages' sets and
        # leaves them again, which says nothing about the kick going wrong.
        near = np.nonzero(
            np.asarray(plan["pitch"]) >= base_pitch - float(settings.near_handstand)
        )[0]
        self.t_near = float(near[0]) * float(plan_dt) if len(near) else 0.0
        self.n_stages = len(stage_energies)
        self.mgl = float(mgl)
        self.inertia = float(inertia)
        self.base_pitch = float(base_pitch)
        s = settings
        self.stance_ramp_s = float(s.stance_ramp_s)
        self.settle_s = float(s.settle_s)
        self.still_body_rate = float(s.still_body_rate)
        self.still_joint_speed = float(s.still_joint_speed)
        self.min_upright = float(s.min_upright)
        self.pitch_gain = float(s.pitch_gain)
        self.rate_gain = float(s.rate_gain)
        self.rear_pitch_gain = float(s.rear_pitch_gain)
        self.rear_rate_gain = float(s.rear_rate_gain)
        self.max_correction = float(s.max_correction)
        self.worsen_stages = int(s.worsen_stages)
        self.grace_s = float(s.grace_s)
        self.fall_tilt = float(s.fall_tilt)

        def f32(x):
            return torch.as_tensor(np.asarray(x), dtype=torch.float)

        # Constants. Not in the state dict: the plan comes from the run's own
        # source snapshot (the .json is saved with it), the rest from config.
        self.register_buffer("obs_scale", f32(obs_scale), persistent=False)
        self.register_buffer("action_scale", f32(action_scale), persistent=False)
        self.register_buffer("default_dof_pos", f32(default_dof_pos), persistent=False)
        self.register_buffer("grid", f32(plan["grid"]), persistent=False)
        self.register_buffer("hold", f32(plan["hold"]), persistent=False)
        self.register_buffer("plan_pitch", f32(plan["pitch"]), persistent=False)
        self.register_buffer("plan_rate", f32(plan["rate"]), persistent=False)
        self.register_buffer("stance", f32(plan["stance"]), persistent=False)
        self.register_buffer(
            "stance_offset", f32(plan["stance_offset"]), persistent=False
        )
        self.register_buffer("stage_caps", f32(stage_caps), persistent=False)
        self.register_buffer("stage_energies", f32(stage_energies), persistent=False)
        p = float(base_pitch)
        self.register_buffer(
            "handstand_gravity",
            f32([math.sin(p), 0.0, -math.cos(p)]),
            persistent=False,
        )
        thighs = torch.zeros(12)
        thighs[list(FRONT_THIGHS)] = 1.0
        self.register_buffer("front_thighs", thighs, persistent=False)
        thighs = torch.zeros(12)
        thighs[list(REAR_THIGHS)] = 1.0
        self.register_buffer("rear_thighs", thighs, persistent=False)

        # The curriculum stage the kick-up hands over inside
        # (cfg.kickup.handover_stage). A buffer so a test or a simulation can
        # move it on a loaded bundle; Go2StandRunner.load re-applies the
        # config's value over whatever an old checkpoint carried.
        self.register_buffer(
            "handover_stage", torch.tensor(int(s.handover_stage), dtype=torch.long)
        )

        # Run-time state, reset whenever the clock observation goes back.
        self.register_buffer(
            "phase", torch.full((), -1, dtype=torch.long), persistent=False
        )
        self.register_buffer("t_prev", torch.zeros(()), persistent=False)
        self.register_buffer("kick_t0", torch.zeros(()), persistent=False)
        self.register_buffer(
            "best_stage", torch.zeros((), dtype=torch.long), persistent=False
        )
        self.register_buffer("q_start", torch.zeros(12), persistent=False)

    # -- pieces ---------------------------------------------------------

    def stage_needed(self, pitch: float, rate: float) -> int:
        """Lowest curriculum stage whose start set contains (pitch, rate), or
        n_stages if none does (HandstandPendulum.sample's sets)."""
        theta = pitch - self.base_pitch
        gap = self.mgl * (1.0 - math.cos(theta))
        lo = torch.sqrt(
            torch.clamp(-(self.stage_energies - gap) * (2.0 / self.inertia), min=0.0)
        )
        hi = torch.sqrt(
            torch.clamp((self.stage_energies + gap) * (2.0 / self.inertia), min=0.0)
        )
        inside = (self.stage_caps >= abs(theta)) & (lo <= abs(rate)) & (hi >= abs(rate))
        if rate * theta > 0.0:
            # Past the at-rest lean the sets hold only inward motion.
            inside = inside & (lo == 0.0)
        hits = torch.nonzero(inside)
        if hits.numel() == 0:
            return self.n_stages
        return int(hits[0, 0].item())

    def planned(self, tk: float) -> Tuple[torch.Tensor, float, float]:
        """(absolute targets, pitch, pitch rate) of the plan tk s in."""
        if tk >= self.duration:
            return self.hold.clone(), self.final_pitch, 0.0
        x = max(tk, 0.0) / self.plan_dt
        i = min(int(math.floor(x)), self.grid.shape[0] - 2)
        w = x - float(i)
        target = (1.0 - w) * self.grid[i] + w * self.grid[i + 1]
        pitch = (1.0 - w) * float(self.plan_pitch[i]) + w * float(
            self.plan_pitch[i + 1]
        )
        rate = (1.0 - w) * float(self.plan_rate[i]) + w * float(self.plan_rate[i + 1])
        return target, pitch, rate

    def tilt(self, gravity: torch.Tensor) -> float:
        g = gravity / torch.clamp(torch.norm(gravity), min=1e-9)
        cos = torch.clamp(torch.dot(g, self.handstand_gravity), -1.0, 1.0)
        return float(torch.acos(cos).item())

    # -- one tick -------------------------------------------------------

    def forward(self, obs: torch.Tensor, balance: torch.Tensor) -> torch.Tensor:
        raw = obs * self.obs_scale
        gyro = raw[self.i_gyro : self.i_gyro + 3]
        gravity = raw[self.i_gravity : self.i_gravity + 3]
        q = raw[self.i_q : self.i_q + 12] + self.default_dof_pos
        dq = raw[self.i_dq : self.i_dq + 12]
        y_prev = raw[self.i_target : self.i_target + 12]
        clock = float(raw[self.i_command].item())
        kick_requested = bool(raw[self.i_command + 1].item() > 0.5)

        if int(self.phase.item()) < 0 or clock <= float(self.t_prev.item()):
            self.phase.fill_(0)  # STANCE
            self.q_start.copy_(q)
            self.best_stage.fill_(self.n_stages)
            self.kick_t0.fill_(0.0)
        self.t_prev.fill_(clock)
        phase = int(self.phase.item())
        pitch = math.atan2(float(gravity[0].item()), -float(gravity[2].item()))
        rate = float(gyro[1].item())

        target = q.clone()  # absolute; FALLEN keeps it at the measured pose
        if phase == 0:  # STANCE
            s = min(max(clock / self.stance_ramp_s, 0.0), 1.0)
            s = s * s * (3.0 - 2.0 * s)
            start = self.q_start + self.stance_offset
            target = start + s * (self.stance - start)
            still = (
                float(torch.norm(gyro).item()) < self.still_body_rate
                and float(torch.max(torch.abs(dq)).item()) < self.still_joint_speed
                and -float(gravity[2].item()) > self.min_upright
            )
            if kick_requested and clock >= self.stance_ramp_s + self.settle_s and still:
                self.phase.fill_(1)  # KICK
                self.kick_t0.fill_(clock)
        elif phase == 1:  # KICK
            tk = clock - float(self.kick_t0.item())
            target, plan_pitch, plan_rate = self.planned(tk)
            if tk >= self.liftoff:
                e_pitch, e_rate = pitch - plan_pitch, rate - plan_rate
                front = self.pitch_gain * e_pitch + self.rate_gain * e_rate
                rear = self.rear_pitch_gain * e_pitch + self.rear_rate_gain * e_rate
                c = self.max_correction
                front = min(max(front, -c), c)
                rear = min(max(rear, -c), c)
                target = target + front * self.front_thighs + rear * self.rear_thighs
                needed = self.stage_needed(pitch, rate)
                best = min(int(self.best_stage.item()), needed)
                self.best_stage.fill_(best)
                worse = (
                    tk >= self.t_near
                    and needed >= best + self.worsen_stages
                    and best < self.n_stages
                )
                if (
                    needed <= int(self.handover_stage.item())
                    or worse
                    or tk >= self.duration + self.grace_s
                ):
                    self.phase.fill_(2)  # BALANCE
        elif phase == 2:  # BALANCE
            if self.tilt(gravity) > self.fall_tilt:
                self.phase.fill_(3)  # FALLEN
            else:
                offset = torch.clamp(
                    balance * self.action_scale, -self.max_target, self.max_target
                )
                return offset / self.action_scale

        # Invert the deploy's moving average so the motors get ``target``.
        y = target - self.default_dof_pos
        u = (y - (1.0 - self.alpha) * y_prev) / self.alpha
        return u / self.action_scale


def build_kickup(env, obs_names, obs_sizes):
    """KickupThenBalance for a go2stand env and the actor's observation
    list, scripted (so a trace of the actor keeps its control flow)."""
    rename = {
        "base_ang_vel": "base_ang_vel",
        "projected_gravity_meas": "projected_gravity",
        "dof_pos_meas": "dof_pos",
        "dof_vel": "dof_vel",
        "dof_pos_target": "dof_pos_target",
        "kick_command": "command",
    }
    layout, scales, start = {}, [], 0
    for name, size in zip(obs_names, obs_sizes):
        if name in rename:
            layout[rename[name]] = (start, start + size)
        scale = env.scales.get(name, 1.0)
        scale = torch.as_tensor(scale, dtype=torch.float).flatten().cpu()
        scales.append(scale.expand(size) if scale.numel() == 1 else scale)
        start += size
    missing = set(rename.values()) - set(layout)
    if missing:
        raise ValueError(f"go2stand actor obs is missing {sorted(missing)}")
    cfg = env.cfg
    act = env.actuated_dof_indices.cpu()
    default = env.default_dof_pos[0].cpu().index_select(0, act)
    kp = float(cfg.control.stiffness["calf"])
    kd = float(cfg.control.damping["calf"])
    hips = default[[0, 3, 6, 9]].numpy()
    plan = plan_targets(load_plan(), kp, kd, hips, env.dt)
    caps, energies, mgl, inertia, base_pitch = stage_table(
        env._pendulum, env._curriculum_schedule
    )
    action_scale = (
        torch.as_tensor(env.scales["dof_pos_target"], dtype=torch.float).flatten().cpu()
    )
    module = KickupThenBalance(
        layout,
        torch.cat(scales),
        action_scale.expand(12) if action_scale.numel() == 1 else action_scale,
        default,
        cfg.control.max_dof_pos_target,
        cfg.control.target_filter_alpha,
        plan,
        env.dt,
        caps,
        energies,
        mgl,
        inertia,
        base_pitch,
        cfg.kickup,
    )
    return torch.jit.script(module)
