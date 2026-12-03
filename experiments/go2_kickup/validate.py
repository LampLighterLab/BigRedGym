"""Check the planar model against MuJoCo, the simulator the policy trains in.

At random left/right-symmetric configurations with hip abduction at zero:
foot, knee and centre-of-mass positions, and the full dynamics -- the mass
matrix and the bias forces (Coriolis + gravity + joint damping) projected
onto the seven planar coordinates. Exact agreement (to float precision) means
the optimizer plans on the same robot the simulator runs.

    .venv/bin/python -m experiments.go2_kickup.validate
"""

import numpy as np
import mujoco

from experiments.go2_kickup.model import load


def mujoco_state(model, q, qd):
    """Planar (q, qd) -> MuJoCo qpos, qvel, and the 18x7 velocity map S."""
    qpos = np.zeros(model.nq)
    qpos[0], qpos[2] = q[0], q[1]
    qpos[3:7] = [np.cos(q[2] / 2), 0.0, np.sin(q[2] / 2), 0.0]
    S = np.zeros((model.nv, 7))
    S[0, 0] = S[2, 1] = 1.0  # free joint linear velocity: world frame
    S[4, 2] = 1.0  # free joint angular velocity: body frame, y
    for leg, (it, ic) in (
        ("FL", (3, 4)),
        ("FR", (3, 4)),
        ("RL", (5, 6)),
        ("RR", (5, 6)),
    ):
        for joint, i in (("thigh", it), ("calf", ic)):
            jid = model.joint(f"{leg}_{joint}_joint").id
            qpos[model.jnt_qposadr[jid]] = q[i]
            S[model.jnt_dofadr[jid], i] = 1.0
    return qpos, S @ qd, S


def main(samples=50, seed=0):
    model, params, planar = load()
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    errs = {k: 0.0 for k in ("foot", "knee", "com", "M", "bias")}
    for _ in range(samples):
        q = np.zeros(7)
        q[:3] = rng.uniform([-0.2, 0.2, -1.6], [0.2, 0.6, 1.6])
        q[3:7] = rng.uniform(params.lower + 0.1, params.upper - 0.1)
        qd = rng.normal(0.0, 2.0, 7)
        qpos, qvel, S = mujoco_state(model, q, qd)
        data.qpos[:], data.qvel[:] = qpos, qvel
        mujoco.mj_forward(model, data)

        for pair, leg in (("front", "FL"), ("rear", "RL")):
            g = int(
                np.flatnonzero(model.geom_bodyid == model.body(f"{leg}_foot").id)[0]
            )
            foot = np.array(planar.point[f"{pair}_foot"](q)).ravel()
            errs["foot"] = max(
                errs["foot"], np.abs(foot - data.geom_xpos[g][[0, 2]]).max()
            )
            knee = np.array(planar.point[f"{pair}_knee"](q)).ravel()
            k = data.xpos[model.body(f"{leg}_calf").id][[0, 2]]
            errs["knee"] = max(errs["knee"], np.abs(knee - k).max())
        com = np.array(planar.com(q)).ravel()
        errs["com"] = max(errs["com"], np.abs(com - data.subtree_com[1][[0, 2]]).max())

        M_full = np.zeros((model.nv, model.nv))
        mujoco.mj_fullM(model, data, M_full)
        M_ref = S.T @ M_full @ S
        M_pl = np.array(planar.M(q))
        errs["M"] = max(errs["M"], np.abs(M_pl - M_ref).max() / np.abs(M_ref).max())
        bias_ref = S.T @ (data.qfrc_bias - data.qfrc_passive)
        bias_pl = np.array(planar.bias(q, qd)).ravel()
        errs["bias"] = max(
            errs["bias"], np.abs(bias_pl - bias_ref).max() / np.abs(bias_ref).max()
        )

    print(f"{samples} random symmetric configurations, worst disagreement with MuJoCo:")
    e = errs
    print(f"  foot centre {e['foot']:.2e} m, knee {e['knee']:.2e} m, ", end="")
    print(f"COM {e['com']:.2e} m")
    print(f"  mass matrix {e['M']:.2e}, bias forces {e['bias']:.2e} (relative)")
    ok = (
        max(errs["foot"], errs["knee"], errs["com"]) < 1e-9
        and max(errs["M"], errs["bias"]) < 1e-9
    )
    print("  PASS" if ok else "  FAIL")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
