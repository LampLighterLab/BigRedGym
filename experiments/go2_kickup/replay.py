"""Play a kick-up plan on the full 3D Go2 in MuJoCo, through the deploy code.

The commands come from go2_deploy.go2stand.kickup.PlannedKickup -- the same
object the robot runs -- held for one control period (40 Hz) each, tracked by
the motor PD law the Go2 runs (kp, kd, dq and tau feedforward) at the
policy's gains. Before the kick the robot stands in the plan's start pose on
PD with the plan's static torque, as the deploy stance phase holds it.
Afterwards the end pose is held, so the log also shows what happens with
nobody balancing.

The question it answers is where the hand-over lands: which curriculum stage
of the balance policy contains the state at the tick PlannedKickup.done
fires, under the same sim-to-real errors the policy trains with.

    .venv/bin/python -m experiments.go2_kickup.replay \
        go2_deploy/go2stand/kickup_plan.npz --policy_stage 5
"""

import argparse
from dataclasses import dataclass

import mujoco
import numpy as np

from go2_deploy.go2stand.kickup import PlannedKickup, planned_kickup
from gym.envs.go2.go2stand_config import Go2StandCfg

from experiments.go2_kickup.model import build_mujoco, urdf_limits
from experiments.go2_kickup.validate import mujoco_state

LEGS = ("FL", "FR", "RL", "RR")
KP, KD = 60.0, 3.0
CTRL_DT = 1.0 / Go2StandCfg.control.ctrl_frequency  # the deploy loop's period


@dataclass
class Errors:
    """Sim-to-real errors applied during the replay (training's ranges are
    latency 0-20 ms, kp/kd x0.9-1.1, strength x0.9-1.05, friction 0.6-1.1,
    encoder offsets +/-0.02 rad)."""

    kp_scale: float = 1.0  # PD gains scaled together (kp and kd)
    motor_strength: float = 1.0  # all motor torque scaled
    friction: float | None = None  # ground/foot friction, None = model's
    latency_s: float = 0.0  # delay between command and motor
    offsets: np.ndarray | None = None  # encoder bias: measured = true + offset
    cmd_dt: float = CTRL_DT  # commands are held this long (0: every physics step)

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
        effort, speed = urdf_limits()
        names = [f"{leg}_{j}_joint" for leg in LEGS for j in ("hip", "thigh", "calf")]
        ids = [model.joint(n).id for n in names]
        self.qpos = model.jnt_qposadr[ids]
        self.dof = model.jnt_dofadr[ids]
        self.effort = np.array([effort[n] for n in names])
        self.speed = np.array([speed[n] for n in names])


def pitch_of(quat):
    """(pitch about world y, out-of-plane tilt of the body x axis)."""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, quat)
    R = R.reshape(3, 3)
    return np.arctan2(R[0, 2], R[2, 2]), np.arcsin(np.clip(R[1, 0], -1, 1))


def replay(kickup: PlannedKickup, q0, errors=Errors(), settle_s=0.5, hold_s=1.0):
    """q0: the plan's start configuration (7 planar coordinates)."""
    model = build_mujoco()
    if errors.friction is not None:
        model.geom_friction[:, 0] = errors.friction
    data = mujoco.MjData(model)
    J = Joints(model)
    dt = model.opt.timestep

    qpos, _, _ = mujoco_state(model, np.asarray(q0), np.zeros(7))
    data.qpos[:] = qpos
    data.qpos[2] += 0.002  # drop onto the feet rather than start in contact
    mujoco.mj_forward(model, data)

    kp, kd = KP * errors.kp_scale, KD * errors.kp_scale
    offsets = np.zeros(12) if errors.offsets is None else np.asarray(errors.offsets)
    hold = max(1, int(round(errors.cmd_dt / dt)))
    delay = int(round(errors.latency_s / dt))
    stance = tuple(v.numpy() for v in kickup.stance_command())
    queue = []
    keys = ("t", "pitch", "rate", "twist", "z", "torque", "rear_z", "front_slip")
    log = {k: [] for k in keys}
    feet = {leg: model.body(f"{leg}_foot").id for leg in LEGS}
    front_start, handover = None, None

    steps = int((settle_s + kickup.duration + hold_s) / dt)
    for n in range(steps):
        t = n * dt - settle_s
        pitch, twist = pitch_of(data.qpos[3:7])
        rate = data.qvel[4]  # body y: the pitch rate while roll and yaw are small
        if n % hold == 0:  # a control tick
            if t < 0.0:
                cmd = stance
            else:
                if t < dt / 2:
                    kickup.start(data.qpos[J.qpos] + offsets)
                c = kickup.command(t)
                cmd = (c.q.numpy(), c.dq.numpy(), c.tau.numpy())
                if handover is None and kickup.done(t, pitch, rate):
                    handover = dict(
                        t=t,
                        pitch=pitch,
                        rate=rate,
                        stage=kickup.stages.needed(pitch, rate),
                        twist=twist,
                        rear_z=min(data.xpos[feet[leg]][2] for leg in ("RL", "RR")),
                    )
        queue.append(cmd)
        q_des, qd_des, ff = queue.pop(0) if len(queue) > delay else queue[0]
        q = data.qpos[J.qpos] + offsets
        qd = data.qvel[J.dof]
        tau = kp * (q_des - q) + kd * (qd_des - qd) + ff
        tau = np.clip(tau * errors.motor_strength, -J.effort, J.effort)
        tau[(np.abs(qd) >= J.speed) & (tau * qd > 0)] = 0.0  # motor at its speed limit
        data.qfrc_applied[:] = 0.0
        data.qfrc_applied[J.dof] = tau
        mujoco.mj_step(model, data)

        if t >= 0 and front_start is None:
            front_start = np.array([data.xpos[feet[leg]][:2] for leg in ("FL", "FR")])
        if n % 4 == 0:
            fs = np.array([data.xpos[feet[leg]][:2] for leg in ("FL", "FR")])
            row = dict(
                t=t,
                pitch=pitch,
                rate=rate,
                twist=twist,
                z=data.qpos[2],
                torque=tau.copy(),
                rear_z=min(data.xpos[feet[leg]][2] for leg in ("RL", "RR")),
                front_slip=0.0
                if front_start is None
                else np.linalg.norm(fs - front_start, axis=1).max(),
            )
            for k in keys:
                log[k].append(row[k])
    out = {k: np.asarray(v) for k, v in log.items()}
    out["handover"] = handover
    out["effort"] = J.effort
    return out


def load(path, policy_stage=0):
    from go2_deploy.custom_implementation.go2stand import Go2StandBase

    plan = dict(np.load(path))
    kickup = planned_kickup(Go2StandBase.Controller, policy_stage, path)
    return kickup, plan["q0"], plan


def describe(h):
    if h is None:
        return "no hand-over"
    stage = "none" if h["stage"] is None else h["stage"]
    return (
        f"hand-over t={h['t']:.2f} s, pitch {np.degrees(h['pitch']):5.1f} deg, "
        f"rate {h['rate']:5.2f} rad/s -> stage {stage}, rear feet {h['rear_z']:.2f} m"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("plan")
    parser.add_argument(
        "--policy_stage",
        type=int,
        default=0,
        help="curriculum stage the balance policy reached",
    )
    parser.add_argument(
        "--draws",
        type=int,
        default=20,
        help="random sim-to-real draws after the nominal run",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    kickup, q0, plan = load(args.plan, args.policy_stage)
    print(f"plan: {kickup.duration:.2f} s, lift-off at {kickup.liftoff:.2f} s;", end="")
    print(f" policy stage {args.policy_stage}")
    log = replay(kickup, q0)
    for tt in np.arange(0.0, kickup.duration + 1.0 + 1e-9, 0.25):
        i = np.argmin(np.abs(log["t"] - tt))
        p_plan = np.degrees(
            np.interp(min(tt, kickup.duration), plan["t"], plan["q"][2])
        )
        pitch = np.degrees(log["pitch"][i])
        print(f"  t={tt:4.2f}  pitch {pitch:6.1f} (plan {p_plan:6.1f})", end="")
        print(f"  rear feet {log['rear_z'][i]:.3f} m")
    peak = (np.abs(log["torque"]) / log["effort"]).max(axis=0)
    print("nominal: " + describe(log["handover"]))
    print(
        "  peak |torque| / limit, FL FR RL RR x hip thigh calf:",
        np.array2string(peak.reshape(4, 3), precision=2).replace("\n", ""),
    )

    rng = np.random.default_rng(args.seed)
    stages = []
    for i in range(args.draws):
        h = replay(kickup, q0, Errors.draw(rng), hold_s=0.4)["handover"]
        print(f"  draw {i:2d}: " + describe(h))
        stages.append(99 if h is None or h["stage"] is None else h["stage"])
    if stages:
        s = np.array(stages)
        within = {n: int((s <= n).sum()) for n in (args.policy_stage, 5, 8, 10)}
        print(
            f"{args.draws} draws: hand-over stage median {np.median(s):.1f}, ", end=""
        )
        print(
            f"max {s.max()}; within stage "
            + ", ".join(f"<= {n}: {c}" for n, c in within.items())
        )


if __name__ == "__main__":
    main()
