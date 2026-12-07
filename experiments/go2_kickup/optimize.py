"""Kick-up by trajectory optimization: four-leg stance -> go2stand handstand,
front feet planted throughout.

Two contact phases, durations free:

    1. STANCE  all four feet planted: crouch, shift, push with the rear legs
    2. SWING   front feet only: rear legs leave the ground and the trunk
               rotates up over the front feet into the handstand

The front feet never leave the ground, so there is no flight phase and no
landing impact, the two things that made the released hop's landing spread
over 40 degrees under a 10% motor-strength error. They roll without slipping
(planar.py), carry at least min_front_load of body weight -- the strict
gate's per-foot 5% -- and stay inside a friction cone narrower than the
lowest training friction.

Direct transcription, trapezoidal collocation, inverse-dynamics form (the
accelerations are decision variables and M(q) qdd + bias = B tau + J^T lam
is a constraint), exact derivatives from CasADi, solved by IPOPT.

    .venv/bin/python -m experiments.go2_kickup.optimize

writes gym/envs/go2/go2stand_kickup_plan.json, the plan the exported policy
plays on B (gym/envs/go2/go2stand_kickup.py; about 6 s; IPOPT is
deterministic, so a rerun gives the identical plan). Check it on the full 3D
robot, through the course deploy's own loop, with
experiments/go2_kickup/closed_loop.py --untrained.
"""

import argparse
import json
import math
from dataclasses import dataclass, field

import casadi as ca
import numpy as np

from experiments.go2_kickup.model import load
from experiments.go2_kickup.planar import GRAVITY, NQ
from gym.envs.go2.go2_config import Go2Cfg
from gym.envs.go2.go2stand_config import Go2StandCfg


@dataclass
class Settings:
    n_stance: int = 40  # collocation intervals, phase 1
    n_swing: int = 50  # collocation intervals, phase 2
    stance_time: tuple = (0.4, 2.0)  # seconds, bounds
    swing_time: tuple = (0.3, 2.0)
    # Margins left for feedback and model error -- the plan must not need
    # what the robot only has on a good day.
    torque_fraction: float = 0.8  # of the URDF effort limit
    speed_fraction: float = 0.7  # of the URDF speed limit (= deploy slew)
    joint_margin: float = 0.05  # rad off every joint stop
    friction: float = 0.5  # planning mu; training draws 0.6-1.1
    min_front_load: float = 0.10  # pair share of body weight (5% per foot)
    knee_clearance: float = 0.035  # m, knee joint above the ground
    body_clearance: float = 0.02  # m, trunk corners and head
    rear_clearance: float = 0.03  # m, rear feet once airborne
    # Terminal box around go2stand's trained handstand.
    final_joint_box: float = 0.15  # rad
    final_pitch_box: float = math.radians(3.0)
    # Objective weights.
    w_torque: float = 1.0
    w_torque_rate: float = 1e-3
    w_accel: float = 1e-5
    w_final_pose: float = 10.0
    w_time: float = 0.1
    ipopt: dict = field(
        default_factory=lambda: {
            "max_iter": 3000,
            "tol": 1e-6,
            "mu_strategy": "adaptive",
            "acceptable_tol": 1e-4,
            "acceptable_iter": 20,
        }
    )


def boundary_poses(planar):
    """(stance q0, handstand joints, handstand pitch) from the configs."""
    d = Go2Cfg.init_state.default_joint_angles
    stance = np.array([d["thigh"], d["calf"], d["thigh"], d["calf"]])
    q0 = planar.pose_on_all_feet(stance)
    ja = Go2StandCfg.init_state.default_joint_angles
    joints = np.array(
        [
            ja["FL_thigh_joint"],
            ja["FL_calf_joint"],
            ja["RL_thigh_joint"],
            ja["RL_calf_joint"],
        ]
    )
    rot = Go2StandCfg.init_state.rot  # xyzw, a pure pitch
    pitch = 2.0 * math.atan2(rot[1], rot[3])
    return q0, joints, pitch


def solve(s: Settings = Settings(), verbose=True, warm=None):
    """``warm``: a previous result (same node counts) to start from."""
    model, P, pl = load()
    q0, hs_joints, hs_pitch = boundary_poses(pl)
    W = P.total_mass * GRAVITY
    tau_max = (
        s.torque_fraction * 2.0 * np.array([*P.effort["front"], *P.effort["rear"]])
    )  # a pair is two motors
    qd_max = s.speed_fraction * np.array([*P.speed["front"], *P.speed["rear"]])
    lo, hi = P.lower + s.joint_margin, P.upper - s.joint_margin
    front0 = np.array(pl.point["front_contact"](q0)).ravel()
    rear0 = np.array(pl.point["rear_contact"](q0)).ravel()

    N1, N2 = s.n_stance, s.n_swing
    N = N1 + N2  # intervals; nodes 0..N, node N1 is lift-off
    opti = ca.Opti()
    Q = opti.variable(NQ, N + 1)
    QD = opti.variable(NQ, N + 1)
    A = opti.variable(NQ, N + 1)  # accelerations, scaled by A_SCALE
    U = opti.variable(4, N + 1)  # pair torques / tau_max
    LF = opti.variable(2, N + 1)  # front pair contact force / W
    LR = opti.variable(2, N1 + 1)  # rear pair contact force / W
    T1 = opti.variable()
    T2 = opti.variable()
    A_SCALE = 50.0
    h1, h2 = T1 / N1, T2 / N2
    B = np.vstack([np.zeros((3, 4)), np.eye(4)])

    cost = 0
    for k in range(N + 1):
        q, qd, qdd = Q[:, k], QD[:, k], A_SCALE * A[:, k]
        tau = tau_max * U[:, k]
        lam_f = W * LF[:, k]
        gen = B @ tau + pl.jac["front_contact"](q).T @ lam_f
        if k <= N1:
            gen += pl.jac["rear_contact"](q).T @ (W * LR[:, k])
        opti.subject_to(pl.M(q) @ qdd + pl.bias(q, qd) == gen)

        # Front feet: planted, loaded, inside the friction cone.
        # Position only: with trapezoidal collocation a velocity-level copy
        # of the same constraint is nearly redundant, and the near-dependent
        # rows stall IPOPT in restoration (measured: 3000 iterations, no
        # convergence).
        opti.subject_to(pl.point["front_contact"](q) == front0)
        opti.subject_to(LF[1, k] >= s.min_front_load)
        opti.subject_to(
            opti.bounded(-s.friction * LF[1, k], LF[0, k], s.friction * LF[1, k])
        )

        if k < N1:  # rear feet planted
            opti.subject_to(pl.point["rear_contact"](q) == rear0)
            opti.subject_to(LR[1, k] >= 0)
            opti.subject_to(
                opti.bounded(-s.friction * LR[1, k], LR[0, k], s.friction * LR[1, k])
            )
        elif k == N1:  # lift-off: still touching, no longer pushing
            opti.subject_to(pl.point["rear_contact"](q) == rear0)
            opti.subject_to(LR[:, k] == 0)
        else:  # airborne
            lift = P.foot_radius + (s.rear_clearance if k >= N1 + 3 else 0.0)
            opti.subject_to(pl.point["rear_foot"](q)[1] >= lift)

        # Limits, with margin.
        opti.subject_to(opti.bounded(lo, q[3:7], hi))
        opti.subject_to(opti.bounded(-qd_max, qd[3:7], qd_max))
        opti.subject_to(opti.bounded(-1, U[:, k], 1))
        # Nothing but the feet near the ground.
        for knee in ("front_knee", "rear_knee"):
            opti.subject_to(pl.point[knee](q)[1] >= s.knee_clearance)
        for corner in ("nose_low", "tail_low", "nose_high", "tail_high"):
            opti.subject_to(pl.point[corner](q)[1] >= s.body_clearance)
        opti.subject_to(pl.point["head"](q)[1] >= P.head[1] + s.body_clearance)

        h = h1 if k < N1 else h2
        weight = h if 0 < k < N else h / 2
        cost += s.w_torque * weight * ca.sumsqr(U[:, k])
        cost += s.w_accel * weight * ca.sumsqr(qdd[3:7])
        if k < N:
            cost += s.w_torque_rate * ca.sumsqr(U[:, k + 1] - U[:, k]) / h
            opti.subject_to(Q[:, k + 1] - Q[:, k] == h / 2 * (QD[:, k] + QD[:, k + 1]))
            opti.subject_to(
                QD[:, k + 1] - QD[:, k] == h / 2 * A_SCALE * (A[:, k] + A[:, k + 1])
            )

    # Start: the static four-leg stance.
    opti.subject_to(Q[:, 0] == q0)
    opti.subject_to(QD[:, 0] == 0)
    # End: at rest near go2stand's handstand (static => centre of mass over
    # the front feet, found by the optimizer inside the box).
    opti.subject_to(QD[:, N] == 0)
    opti.subject_to(A[:, N] == 0)
    opti.subject_to(
        opti.bounded(
            hs_joints - s.final_joint_box, Q[3:7, N], hs_joints + s.final_joint_box
        )
    )
    opti.subject_to(
        opti.bounded(
            hs_pitch - s.final_pitch_box, Q[2, N], hs_pitch + s.final_pitch_box
        )
    )
    cost += s.w_final_pose * (
        ca.sumsqr(Q[3:7, N] - hs_joints) + (Q[2, N] - hs_pitch) ** 2
    )
    cost += s.w_time * (T1 + T2)
    opti.subject_to(opti.bounded(*s.stance_time, T1))
    opti.subject_to(opti.bounded(*s.swing_time, T2))
    opti.minimize(cost)

    # Initial guess: stay in the stance for phase 1, then rotate straight to
    # the handstand over the planted front feet.
    qT = pl.pose_on_front_feet(hs_joints, hs_pitch)
    for k in range(N + 1):
        if k <= N1:
            guess = q0
        else:
            a = (k - N1) / N2
            a = a * a * (3 - 2 * a)
            guess = pl.pose_on_front_feet(
                (1 - a) * q0[3:7] + a * hs_joints, (1 - a) * q0[2] + a * hs_pitch
            )
        opti.set_initial(Q[:, k], guess)
    opti.set_initial(LF[1, :], 0.5)
    opti.set_initial(LR[1, :], 0.5)
    opti.set_initial(T1, 0.8)
    opti.set_initial(T2, 0.8)
    del qT
    if warm is not None:
        k = int(warm["liftoff_index"])
        opti.set_initial(Q, warm["q"])
        opti.set_initial(QD, warm["qd"])
        opti.set_initial(A, warm["qdd"] / A_SCALE)
        opti.set_initial(U, warm["tau"] / tau_max[:, None])
        opti.set_initial(LF, warm["lam_front"] / W)
        opti.set_initial(LR, warm["lam_rear"][:, : k + 1] / W)
        opti.set_initial(T1, warm["t"][k])
        opti.set_initial(T2, warm["t"][-1] - warm["t"][k])

    opts = {"ipopt." + k: v for k, v in s.ipopt.items()}
    opts["ipopt.print_level"] = 5 if verbose else 0
    opts["print_time"] = verbose
    opti.solver("ipopt", opts)
    try:
        sol = opti.solve()
        status = "solved"
    except RuntimeError:
        sol = opti.debug
        status = "FAILED"
    stats = opti.stats()

    t1, t2 = float(sol.value(T1)), float(sol.value(T2))
    t = np.concatenate(
        [np.linspace(0, t1, N1 + 1), t1 + np.linspace(0, t2, N2 + 1)[1:]]
    )
    lam_r = np.zeros((2, N + 1))
    lam_r[:, : N1 + 1] = W * sol.value(LR)
    return dict(
        status=status,
        ipopt_status=stats.get("return_status"),
        t=t,
        liftoff_index=N1,
        q=sol.value(Q),
        qd=sol.value(QD),
        qdd=A_SCALE * sol.value(A),
        tau=tau_max[:, None] * sol.value(U),  # pair torques
        lam_front=W * sol.value(LF),
        lam_rear=lam_r,
        tau_max=tau_max,
        qd_max=qd_max,
        q0=q0,
        hs_joints=hs_joints,
        hs_pitch=hs_pitch,
    )


def report(r):
    t, q, qd, tau = r["t"], r["q"], r["qd"], r["tau"]
    k = r["liftoff_index"]
    torque = np.round(np.abs(tau).max(1) / r["tau_max"], 2)
    speed = np.round(np.abs(qd[3:7]).max(1) / r["qd_max"], 2)
    fx, fz = r["lam_front"]
    load = fz.min() / (fz.mean() or 1)
    friction = np.max(np.abs(fx) / fz)
    pitch, target = math.degrees(q[2, -1]), math.degrees(r["hs_pitch"])
    off = np.round(q[3:7, -1] - r["hs_joints"], 3)
    print(f"\n{r['status']} ({r['ipopt_status']}): ", end="")
    print(f"stance {t[k]:.2f} s, swing {t[-1] - t[k]:.2f} s")
    print(f"  peak |torque| / limit per pair joint: {torque}")
    print(f"  peak |speed| / limit:                 {speed}")
    print(
        f"  min front load {load:.2f} x mean; max |friction ratio| front {friction:.2f}"
    )
    print(
        f"  final pitch {pitch:.2f} deg (target {target:.2f}), joints off target {off}"
    )


def static_hold_torque(plan, kp=300.0, kd=8.0, settle_s=2.0):
    """Per-motor torques (canonical joint order) that hold the plan's start
    pose on four feet, measured on the 3D MuJoCo robot.

    The plan's own first torques are not a static hold -- it accelerates
    from t = 0 -- so the crouch before the kick holds the start pose with
    these instead. A stiff PD (0.02 rad error) holds the pose and the torque
    it settles to is read off; a static torque does not depend on the gain,
    so the policy converts it to a target offset for whatever kp it runs.
    """
    import mujoco

    from experiments.go2_kickup.deploy_sim import Joints
    from experiments.go2_kickup.model import build_mujoco
    from experiments.go2_kickup.validate import mujoco_state

    model = build_mujoco()
    joints = Joints(model)
    data = mujoco.MjData(model)
    q_start = np.asarray(plan["q0"], dtype=float)
    q0 = np.zeros(12)
    for leg in range(4):  # FL FR RL RR; planar joints 3, 4 front and 5, 6 rear
        front = leg < 2
        q0[3 * leg + 1] = q_start[3 if front else 5]
        q0[3 * leg + 2] = q_start[4 if front else 6]
    qpos, _, _ = mujoco_state(model, q_start, np.zeros(7))
    data.qpos[:] = qpos
    data.qpos[2] += 0.002
    mujoco.mj_forward(model, data)
    torques = []
    steps = int(settle_s / model.opt.timestep)
    for k in range(steps):
        q, qd = data.qpos[joints.qpos], data.qvel[joints.dof]
        tau = kp * (q0 - q) - kd * qd
        data.qfrc_applied[:] = 0.0
        data.qfrc_applied[joints.dof] = tau
        mujoco.mj_step(model, data)
        if k >= steps // 2:
            torques.append(tau)
    return np.mean(torques, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="gym/envs/go2/go2stand_kickup_plan.json")
    parser.add_argument("--warm", default=None, help="previous result to start from")
    args = parser.parse_args()
    warm = None
    if args.warm:
        with open(args.warm) as f:
            warm = {k: np.asarray(v) for k, v in json.load(f).items()}
    r = solve(warm=warm)
    report(r)
    r["tau_static"] = static_hold_torque(r)
    # Saved either way: a failed iterate is still a warm start. JSON, so the
    # training run's source snapshot (*.py, *.json) carries the plan along.
    path = (
        args.out
        if r["status"] == "solved"
        else args.out.replace(".json", "_failed.json")
    )

    def plain(v):
        v = np.asarray(v)
        return v.item() if v.shape == () else v.tolist()

    with open(path, "w") as f:
        json.dump({k: plain(v) for k, v in r.items()}, f)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
