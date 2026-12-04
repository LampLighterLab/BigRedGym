"""Sagittal-plane Go2 for kick-up trajectory optimization.

The kick-up is left/right symmetric, so each leg PAIR moves as one leg and
the robot reduces to seven coordinates:

    q = [x, z, pitch, front_thigh, front_calf, rear_thigh, rear_calf]

x, z: the base origin in the world; pitch: rotation about +y (MuJoCo's sign:
positive tips the nose DOWN); the joint angles are MuJoCo's, shared by both
legs of a pair. Hip abduction is held at zero.

Every mass, centre of mass, inertia, rotor armature and joint offset is read
from the compiled MuJoCo model the simulator uses (extract_params), never
typed in, so the plan and the simulator cannot disagree about the robot.
validate.py checks kinematics and dynamics against MuJoCo itself.

Feet are 22 mm spheres that ROLL. A planted foot is the holonomic constraint
"the sphere's lowest point does not slide":

    centre_x - r * phi_calf = const,   centre_z = r

with phi_calf the calf's absolute angle; the constraint force acts at that
lowest point, which is what MuJoCo's no-slip contact does too.
"""

from dataclasses import dataclass

import casadi as ca
import mujoco
import numpy as np

GRAVITY = 9.81
PAIRS = ("front", "rear")
LEGS = {"front": ("FL", "FR"), "rear": ("RL", "RR")}
NQ = 7
JOINT_SLICE = slice(3, 7)
# q index of each joint, and its MuJoCo joint name for the LEFT leg.
JOINTS = {
    3: ("front", "thigh"),
    4: ("front", "calf"),
    5: ("rear", "thigh"),
    6: ("rear", "calf"),
}


@dataclass
class Link:
    mass: float
    com: np.ndarray  # (x, z) in the link frame, from the link's joint anchor
    inertia: float  # about the centre of mass, y axis


@dataclass
class Params:
    trunk: Link
    thigh: dict  # pair -> Link
    calf: dict  # pair -> Link (calf + lower calf + foot)
    hip_anchor: dict  # pair -> (x, z) of the thigh joint in the base frame
    knee: np.ndarray  # (x, z) of the knee in the thigh frame
    foot: np.ndarray  # (x, z) of the foot sphere centre in the calf frame
    foot_radius: float
    armature: dict  # pair -> (thigh, calf), summed over the pair
    damping: dict  # pair -> (thigh, calf), summed over the pair
    effort: dict  # pair -> (thigh, calf) per-joint torque limit (one motor)
    speed: dict  # pair -> (thigh, calf) per-joint speed limit
    lower: np.ndarray  # joint lower limits, q[3:7] order
    upper: np.ndarray
    trunk_box: np.ndarray  # half-extents (x, z) of the base collision box
    head: tuple  # ((x, z) centre in the base frame, radius) of the head sphere
    total_mass: float


def _group(model, root_name):
    """Bodies rigidly carried by ``root_name``: it and every descendant that
    is attached without a joint of its own."""
    root = model.body(root_name).id
    out = [root]
    for b in range(model.nbody):
        if b == root or model.body_jntnum[b] > 0:
            continue
        p = b
        while p not in (0, root) and model.body_jntnum[p] == 0:
            p = model.body_parentid[p]
        if p == root:
            out.append(b)
    return out


def _lump(model, data, bodies, anchor):
    """Mass, centre of mass (x, z) relative to ``anchor`` and Iyy about the
    centre of mass, at the zero configuration (all frames world-aligned)."""
    mass = sum(model.body_mass[b] for b in bodies)
    com = sum(model.body_mass[b] * data.xipos[b] for b in bodies) / mass
    iyy = 0.0
    for b in bodies:
        R = data.ximat[b].reshape(3, 3)
        I_world = R @ np.diag(model.body_inertia[b]) @ R.T
        d = data.xipos[b] - com
        iyy += I_world[1, 1] + model.body_mass[b] * (d[0] ** 2 + d[2] ** 2)
    return mass, (com - anchor)[[0, 2]], iyy


def extract_params(model, effort, speed):
    """Lump the MuJoCo model into the planar links, left+right per pair.

    ``effort`` / ``speed``: per-joint limits keyed by MuJoCo joint name (the
    URDF values the simulator enforces; MuJoCo drops them on import)."""
    data = mujoco.MjData(model)
    data.qpos[:] = 0
    data.qpos[3] = 1.0  # identity quaternion; every joint at zero
    mujoco.mj_forward(model, data)

    thighs = {p: [f"{leg}_thigh" for leg in LEGS[p]] for p in PAIRS}
    calves = {p: [f"{leg}_calf" for leg in LEGS[p]] for p in PAIRS}
    carried = set()
    for p in PAIRS:
        for name in thighs[p] + calves[p]:
            carried.update(_group(model, name))
    trunk_bodies = [b for b in range(1, model.nbody) if b not in carried and b != 0]
    trunk = Link(*_lump(model, data, trunk_bodies, data.xpos[1]))

    thigh, calf, hip_anchor, armature, damping, eff, spd = {}, {}, {}, {}, {}, {}, {}
    for p in PAIRS:
        left = LEGS[p][0]
        anchor = data.xpos[model.body(f"{left}_thigh").id]
        knee_w = data.xpos[model.body(f"{left}_calf").id]
        bodies_t = sum((_group(model, n) for n in thighs[p]), [])
        bodies_c = sum((_group(model, n) for n in calves[p]), [])
        m_t, c_t, i_t = _lump(model, data, bodies_t, anchor)
        m_c, c_c, i_c = _lump(model, data, bodies_c, knee_w)
        thigh[p] = Link(m_t, c_t, i_t)
        calf[p] = Link(m_c, c_c, i_c)
        hip_anchor[p] = (anchor - data.xpos[1])[[0, 2]]

        def dof(leg, j):
            return model.jnt_dofadr[model.joint(f"{leg}_{j}_joint").id]

        armature[p] = tuple(
            sum(model.dof_armature[dof(leg, j)] for leg in LEGS[p])
            for j in ("thigh", "calf")
        )
        damping[p] = tuple(
            sum(model.dof_damping[dof(leg, j)] for leg in LEGS[p])
            for j in ("thigh", "calf")
        )
        eff[p] = (effort[f"{left}_thigh_joint"], effort[f"{left}_calf_joint"])
        spd[p] = (speed[f"{left}_thigh_joint"], speed[f"{left}_calf_joint"])

    left = "FL"
    knee = (
        data.xpos[model.body(f"{left}_calf").id]
        - data.xpos[model.body(f"{left}_thigh").id]
    )[[0, 2]]
    foot_body = model.body(f"{left}_foot").id
    foot_geom = int(np.flatnonzero(model.geom_bodyid == foot_body)[0])
    foot = (data.geom_xpos[foot_geom] - data.xpos[model.body(f"{left}_calf").id])[
        [0, 2]
    ]
    radius = float(model.geom_size[foot_geom][0])

    lower, upper = [], []
    for i in range(3, 7):
        p, j = JOINTS[i]
        rng = model.jnt_range[model.joint(f"{LEGS[p][0]}_{j}_joint").id]
        lower.append(rng[0])
        upper.append(rng[1])

    box = [g for g in range(model.ngeom) if model.geom_bodyid[g] == 1
           and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX][0]  # fmt: skip
    head_g = [g for g in range(model.ngeom)
              if model.body(model.geom_bodyid[g]).name == "Head_lower"][0]  # fmt: skip
    head = (
        (data.geom_xpos[head_g] - data.xpos[1])[[0, 2]],
        float(model.geom_size[head_g][0]),
    )

    return Params(
        trunk=trunk, thigh=thigh, calf=calf, hip_anchor=hip_anchor, knee=knee,
        foot=foot, foot_radius=radius, armature=armature, damping=damping,
        effort=eff, speed=spd, lower=np.array(lower), upper=np.array(upper),
        trunk_box=model.geom_size[box][[0, 2]].copy(), head=head,
        total_mass=float(model.body_subtreemass[1]),
    )  # fmt: skip


def _rot(a, v):
    """Rotate the (x, z) vector v by angle a about +y (MuJoCo's sign)."""
    c, s = ca.cos(a), ca.sin(a)
    return ca.vertcat(c * v[0] + s * v[1], -s * v[0] + c * v[1])


class PlanarGo2:
    """Symbolic kinematics and dynamics. All functions are CasADi Functions
    of q (and qd), so the optimizer gets exact derivatives."""

    def __init__(self, params: Params):
        self.p = P = params
        q = ca.SX.sym("q", NQ)
        qd = ca.SX.sym("qd", NQ)
        base, pitch = q[0:2], q[2]
        idx = {"front": (3, 4), "rear": (5, 6)}

        points, links = {}, []  # links: (mass, com_world, angle, inertia)
        links.append(
            (P.trunk.mass, base + _rot(pitch, P.trunk.com), pitch, P.trunk.inertia)
        )
        for p in PAIRS:
            it, ic = idx[p]
            hip = base + _rot(pitch, P.hip_anchor[p])
            a_t = pitch + q[it]
            knee = hip + _rot(a_t, P.knee)
            a_c = a_t + q[ic]
            centre = knee + _rot(a_c, P.foot)
            links.append(
                (
                    P.thigh[p].mass,
                    hip + _rot(a_t, P.thigh[p].com),
                    a_t,
                    P.thigh[p].inertia,
                )
            )
            links.append(
                (
                    P.calf[p].mass,
                    knee + _rot(a_c, P.calf[p].com),
                    a_c,
                    P.calf[p].inertia,
                )
            )
            points[f"{p}_hip"] = hip
            points[f"{p}_knee"] = knee
            points[f"{p}_foot"] = centre
            # Rolling constraint coordinates: (centre_x - r*phi, centre_z).
            points[f"{p}_contact"] = ca.vertcat(
                centre[0] - P.foot_radius * a_c, centre[1]
            )
        hx, hz = P.trunk_box
        corners = {
            "nose_low": (hx, -hz),
            "tail_low": (-hx, -hz),
            "nose_high": (hx, hz),
            "tail_high": (-hx, hz),
        }
        for name, corner in corners.items():
            points[name] = base + _rot(pitch, ca.DM(corner))
        points["head"] = base + _rot(pitch, ca.DM(P.head[0]))

        mass = sum(m for m, *_ in links)
        com = sum(m * c for m, c, *_ in links) / mass
        T, V = 0, 0
        for m, c, a, inertia in links:
            v = ca.jtimes(c, q, qd)
            w = ca.jtimes(a, q, qd)
            T += 0.5 * m * ca.dot(v, v) + 0.5 * inertia * w**2
            V += m * GRAVITY * c[1]
        arm = ca.vertcat(0, 0, 0, *P.armature["front"], *P.armature["rear"])
        damp = ca.vertcat(0, 0, 0, *P.damping["front"], *P.damping["rear"])
        T += 0.5 * ca.dot(arm * qd, qd)

        M = ca.hessian(T, qd)[0]
        dT_dqd = ca.gradient(T, qd)
        bias = (
            ca.jtimes(dT_dqd, q, qd) - ca.gradient(T, q) + ca.gradient(V, q) + damp * qd
        )

        self.mass = mass
        self.M = ca.Function("M", [q], [M])
        self.bias = ca.Function("bias", [q, qd], [bias])
        self.com = ca.Function("com", [q], [com])
        self.com_vel = ca.Function("com_vel", [q, qd], [ca.jtimes(com, q, qd)])
        self.point = {k: ca.Function(k, [q], [v]) for k, v in points.items()}
        self.jac = {
            k: ca.Function(f"J_{k}", [q], [ca.jacobian(v, q)])
            for k, v in points.items()
        }
        # Angular momentum about the y axis through a world point (x, z):
        # L = sum m (r x v)_y + I w, with (r x v)_y = r_z v_x - r_x v_z.
        pt = ca.SX.sym("pt", 2)
        L = 0
        for m, c, a, inertia in links:
            v = ca.jtimes(c, q, qd)
            r = c - pt
            L += m * (r[1] * v[0] - r[0] * v[1]) + inertia * ca.jtimes(a, q, qd)
        self.momentum = ca.Function("L", [q, qd, pt], [L])

    def pose_on_front_feet(self, joints, pitch, contact_x=0.0):
        """Base (x, z) putting the front foot spheres on the ground at
        ``contact_x`` (rolling coordinate), for given joints and pitch."""
        q = np.zeros(NQ)
        q[2], q[3:7] = pitch, joints
        c = np.array(self.point["front_contact"](q)).ravel()
        q[0] = contact_x - c[0]
        q[1] = self.p.foot_radius - c[1]
        return q

    def pose_on_all_feet(self, joints, contact_x=0.0):
        """Level-ish base resting on all four feet: pitch chosen so both
        pairs touch the ground, front contact at ``contact_x``."""
        f = lambda th: (  # noqa: E731
            np.array(
                self.point["rear_foot"](self.pose_on_front_feet(joints, th, contact_x))
            )[1, 0]
            - self.p.foot_radius
        )
        lo, hi = -0.5, 0.5
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if f(lo) * f(mid) <= 0:
                hi = mid
            else:
                lo = mid
        return self.pose_on_front_feet(joints, 0.5 * (lo + hi), contact_x)
