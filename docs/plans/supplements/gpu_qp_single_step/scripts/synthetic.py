"""Analytic validation of the local coordinates, row construction and QP.

No robot is involved: every reference is closed form.  This separates "did the
QP and the row get the signs/units right" from "does the learned Q behave".
"""

import json

import jax
import jax.numpy as jnp
import numpy as np

import q2cbf as C
import single_qp as S

out = {}

# --- 1. local coordinate round trip --------------------------------------
key = jax.random.PRNGKey(0)
qpos0 = jnp.array(
    [0.1, -0.2, 0.45, 0.9238795, 0.0, 0.3826834, 0.0] + [0.0, 0.96, -1.36] * 4,
    jnp.float64,
)
q0 = qpos0[3:7]
q0 = q0 / jnp.linalg.norm(q0)
qpos0 = qpos0.at[3:7].set(q0)
xi = 1e-3 * jax.random.normal(key, (18,), jnp.float64)
back = C.local_step(qpos0, C.retract(qpos0, xi))
out["retract_roundtrip_max_abs"] = float(jnp.max(jnp.abs(back - xi)))

# the retraction must be body-frame (right multiplication), so a pure body-x
# rotation about the body frame keeps the quaternion's scalar part fixed and
# rotates the body axes, while a world-x rotation would not.
rot_body = C.quat_mul(q0, C.quat_from_rotvec(jnp.array([0.02, 0.0, 0.0])))
rot_world = C.quat_mul(C.quat_from_rotvec(jnp.array([0.02, 0.0, 0.0])), q0)
out["body_vs_world_rotation_distinguish"] = {
    "d_retract_body": float(
        jnp.max(
            jnp.abs(
                C.local_step(
                    jnp.concatenate([qpos0[:3], q0, qpos0[7:]]),
                    jnp.concatenate([qpos0[:3], rot_body, qpos0[7:]]),
                )[3:6]
                - jnp.array([0.02, 0.0, 0.0])
            )
        )
    ),
    "d_if_world": float(
        jnp.max(
            jnp.abs(
                C.local_step(
                    jnp.concatenate([qpos0[:3], q0, qpos0[7:]]),
                    jnp.concatenate([qpos0[:3], rot_world, qpos0[7:]]),
                )[3:6]
                - jnp.array([0.02, 0.0, 0.0])
            )
        )
    ),
}

# --- 2. gradient of a synthetic barrier in local coordinates -------------
WEIGHTS = jnp.asarray(np.linspace(-0.5, 0.7, 37), jnp.float64)


def h_toy(x):
    xi = jnp.concatenate(
        [
            C.local_step(qpos0, x.qpos),
            x.qvel - jnp.asarray(np.linspace(0.1, 0.9, 18), jnp.float64),
            jnp.reshape(x.phi - 0.3, (1,)),
        ]
    )
    return WEIGHTS @ xi


x0 = S.X(
    qpos=qpos0,
    qvel=jnp.asarray(np.linspace(0.1, 0.9, 18), jnp.float64),
    phi=jnp.array(0.3),
    freq=jnp.array(1.5),
    u_prev=jnp.zeros(12, jnp.float64),
    cmd=jnp.array([1.0, 0.0, 0.0]),
)
grad_toy = jax.jacfwd(lambda xi: h_toy(S.retract_x(x0, xi)))(jnp.zeros(S.N_TAN))
out["toy_gradient_max_abs"] = float(jnp.max(jnp.abs(grad_toy - WEIGHTS)))
# finite-difference check along a random direction
v = jax.random.normal(jax.random.PRNGKey(1), (37,), jnp.float64)
fd = (h_toy(S.retract_x(x0, 1e-6 * v)) - h_toy(S.retract_x(x0, -1e-6 * v))) / 2e-6
out["toy_gradient_directional_vs_fd"] = float(jnp.abs(fd - grad_toy @ v))


# --- 3. row construction against a synthetic affine model ----------------
class FakeModel:
    """v(x, u) = v0 + B (u - a0) with a known B."""

    def __init__(self, v0, B):
        self.v0, self.B = v0, B

    def v(self, x, u):
        return self.v0 + self.B @ (u - self.a0)

    a0 = jnp.zeros(12, jnp.float64)


def h_linear(x):
    return jnp.array(0.25)


class FakeBarrier:
    def __init__(self, g):
        self.g = g

    def h(self, x):
        return jnp.array(0.25)

    def grad(self, x):
        return self.g


v0 = jnp.asarray(np.linspace(-0.4, 0.4, 37), jnp.float64)
B = jnp.asarray(np.random.default_rng(0).normal(size=(37, 12)), jnp.float64)
g = jnp.asarray(np.random.default_rng(1).normal(size=37), jnp.float64)
a0 = jnp.asarray(np.random.default_rng(2).normal(size=12), jnp.float64)
fm = FakeModel(v0, B)
fm.a0 = a0
r, rate0, h, grad = S.cbf_row(fm, FakeBarrier(g), x0, a0)
out["row_vs_analytic"] = float(jnp.max(jnp.abs(r - g @ B)))
out["rate0_vs_analytic"] = float(jnp.max(jnp.abs(rate0 - g @ v0)))


# --- 4. QP against closed forms ------------------------------------------
def closed_form_halfspace(r, lo, hi, a_nom, lower_bound):
    """min 0.5||a-a_nom||^2 s.t. r'a >= lower_bound, lo <= a <= hi (unclamped)."""
    lam = jnp.maximum((lower_bound - r @ a_nom) / (r @ r), 0.0)
    return jnp.clip(a_nom + lam * r, lo, hi)


st = S.QPSettings(
    W=jnp.eye(12, dtype=jnp.float64),
    lo=-2.0 * jnp.ones(12),
    hi=2.0 * jnp.ones(12),
    trust=None,
)
cases = {}
a_nom = jnp.asarray(np.random.default_rng(3).uniform(-1, 1, 12), jnp.float64)
rr = jnp.asarray(np.random.default_rng(4).normal(size=12), jnp.float64)

for name, s in [
    ("inactive", -1.0),
    ("active", 0.5),
    ("active_strong", 5.0),
]:
    row = rr
    a_star, conv, iters = S.solve_cbf_qp(row, s, a_nom, st)
    ref = closed_form_halfspace(row, st.lo, st.hi, a_nom, row @ a_nom + s)
    cases[name] = {
        "solver": np.asarray(a_star).tolist(),
        "reference": np.asarray(ref).tolist(),
        "abs_err": float(jnp.max(jnp.abs(a_star - ref))),
        "converged": int(conv),
        "iters": int(iters),
        "lin_res": float(row @ (a_star - a_nom) - s),
    }
    cases[name]["lin_res_from_solution"] = cases[name].pop("lin_res")

# box + halfspace where the bound binds: reference is scipy SLSQP (offline).
from scipy.optimize import minimize  # noqa: E402

r_box = jnp.ones(12, jnp.float64)
s_box = 3.0  # sum(a) >= sum(a_nom) + 3 is answerable only with several joints at 2
res = minimize(
    lambda z: 0.5 * float(np.sum((z - np.asarray(a_nom)) ** 2)),
    np.asarray(a_nom),
    jac=lambda z: z - np.asarray(a_nom),
    bounds=[(-2.0, 2.0)] * 12,
    constraints=[
        {
            "type": "ineq",
            "fun": lambda z: float(
                np.asarray(r_box) @ z - (np.asarray(r_box) @ np.asarray(a_nom) + s_box)
            ),
            "jac": lambda z: np.asarray(r_box),
        }
    ],
    method="SLSQP",
    options={"ftol": 1e-12, "maxiter": 500},
)
a_star, conv, iters = S.solve_cbf_qp(r_box, s_box, a_nom, st)
cases["box_active"] = {
    "abs_err_vs_slsqp": float(jnp.max(jnp.abs(a_star - jnp.asarray(res.x)))),
    "at_bound_count": int(np.sum(np.abs(np.asarray(a_star)) > 1.999)),
    "converged": int(conv),
    "iters": int(iters),
    "slsqp_ok": bool(res.success),
}

# trust region around a0 active
st_t = S.QPSettings(
    W=jnp.eye(12, dtype=jnp.float64),
    lo=-2.0 * jnp.ones(12),
    hi=2.0 * jnp.ones(12),
    trust=0.05,
)
a_star, conv, iters = S.solve_cbf_qp(rr, 100.0, a_nom, st_t)
cases["trust_would_violate"] = {
    "max_dev": float(jnp.max(jnp.abs(a_star - a_nom))),
    "converged": int(conv),
    "note": "infeasible with a 0.05 trust region: solver must not be trusted",
    "finite": bool(jnp.all(jnp.isfinite(a_star))),
}

# genuinely infeasible: contradictory rows are not expressible through the
# controller API, so use a zero row with a positive required value
a_star, conv, iters = S.solve_cbf_qp(jnp.zeros(12, jnp.float64), 1.0, a_nom, st)
cases["infeasible_zero_row"] = {
    "finite": bool(jnp.all(jnp.isfinite(a_star))),
    "converged": int(conv),
    "iters": int(iters),
    "a": np.asarray(a_star).tolist(),
}
out["qp_cases"] = cases

# --- 5. acceptance predicate ---------------------------------------------
r_ok = jnp.asarray(np.random.default_rng(5).normal(size=12), jnp.float64)
good = a_nom + 0.1 * r_ok
nan = jnp.full(12, jnp.nan)
out_hi = a_nom.at[3].set(2.5)
ap = {}
for name, cand in [("good", good), ("nan", nan), ("out_of_box", out_hi)]:
    finite, in_box, lin_res, lin_ok, acc = S.acceptance(
        cand, a_nom, r_ok, 0.01, -0.001, 10.0, st
    )
    ap[name] = {
        "finite": bool(finite),
        "in_box": bool(in_box),
        "lin_ok": bool(lin_ok),
        "accept": bool(acc),
    }
# a candidate that violates the row must be rejected even if it is finite
bad_row = a_nom - 0.5 * r_ok
finite, in_box, lin_res, lin_ok, acc = S.acceptance(
    bad_row, a_nom, r_ok, 0.01, -0.001, 10.0, st
)
ap["violates_row"] = {
    "finite": bool(finite),
    "in_box": bool(in_box),
    "lin_ok": bool(lin_ok),
    "accept": bool(acc),
}
out["acceptance"] = ap

# --- 6. controller build -------------------------------------------------
ctl = S.SingleQPController.build(
    "artifacts/model_env0_diag_nocylbox.mjb",
    C.load_weights("artifacts", "artifacts/q/manifest.json"),
    0.002,
    -1.0,
    10.0,
    st,
)
out["controller_build"] = "ok"
print("wrote results/synthetic.json")
json.dump(out, open("results/synthetic.json", "w"), indent=2)
