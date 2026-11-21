"""Single-QP continuous-time CBF controller on a small-step MJX predictor.

Layers, kept separate so the model / barrier / solver can be replaced:

  PredictionModel  -- small-step physics advance and its local action
                      linearisation (one JVP per action component).
  Barrier          -- h(x) = Q(obs(x), pi(obs(x))) - c and its gradient in
                      qpos/qvel/phase local coordinates.
  LinearCBF        -- one locally action-affine CBF row built from those two.
  QPBackend        -- released GPU QP solver (QPax) behind a small interface.
  SingleQPController -- the only object that linearises, solves once, accepts or
                      falls back, and reports diagnostics.

Exactly one linearisation and one QP solve happen per decision.  Nothing in
this file iterates.
"""

import dataclasses
from typing import NamedTuple

import jax
import jax.numpy as jnp
import qpax

import q2cbf as C

N_TAN = 37  # d qpos (18) + d qvel (18) + d phase (1)


class X(NamedTuple):
    """Augmented state the barrier sees.

    ``u_prev`` is the policy-unit action assigned at the previous control
    boundary; it is part of the observation but not of the continuous flow.
    """

    qpos: jnp.ndarray
    qvel: jnp.ndarray
    phi: jnp.ndarray
    freq: jnp.ndarray
    u_prev: jnp.ndarray
    cmd: jnp.ndarray


def retract_x(x, xi):
    return X(
        qpos=C.retract(x.qpos, xi[:18]),
        qvel=x.qvel + xi[18:36],
        phi=x.phi + xi[36],
        freq=x.freq,
        u_prev=x.u_prev,
        cmd=x.cmd,
    )


def obs_of(x, art):
    return C.obs_from(x.qpos, x.qvel, x.u_prev, x.cmd, x.phi, x.freq, art)


# --------------------------------------------------------------------------
# barrier
# --------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Barrier:
    art: dict
    c: float

    def h(self, x):
        o = obs_of(x, self.art)
        return C.q_value(self.art, o, C.policy(self.art, o)) - self.c

    def h_from_obs(self, o):
        return C.q_value(self.art, o, C.policy(self.art, o)) - self.c

    def grad(self, x):
        """d h / d (qpos tangent, qvel, phase) at x, shape (37,)."""
        return jax.jacfwd(lambda xi: self.h(retract_x(x, xi)))(jnp.zeros(N_TAN))


# --------------------------------------------------------------------------
# prediction model: one small step and its action derivative
# --------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class PredictionModel:
    mjx_model: object
    art: dict
    delta: float

    @classmethod
    def build(cls, model_path, art, delta):
        mjx_model, _ = C.build_model(model_path, delta)
        return cls(mjx_model, art, delta)

    def step(self, qpos, qvel, u):
        return C.make_step(self.mjx_model, self.art)(qpos, qvel, u)

    def v(self, x, u):
        """Local-coordinate state derivative over the small step, R^37."""
        q1, v1 = self.step(x.qpos, x.qvel, u)
        return jnp.concatenate(
            [
                C.local_step(x.qpos, q1) / self.delta,
                (v1 - x.qvel) / self.delta,
                jnp.reshape(C.phase_rate(x.freq), (1,)),
            ]
        )


def cbf_row(model, barrier, x, a0):
    """Locally action-affine CBF row r' (a - a0) >= -kappa h - grad' v0.

    Returns ``(r, s, h, v0_rate)`` with the constraint written as
    ``r' a >= r' a0 + s``.
    """
    grad = barrier.grad(x)
    v0 = model.v(x, a0)
    r = jax.jacfwd(lambda u: grad @ model.v(x, u))(a0)
    return r, grad @ v0, barrier.h(x), grad


# --------------------------------------------------------------------------
# solver
# --------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class QPSettings:
    W: jnp.ndarray
    lo: jnp.ndarray
    hi: jnp.ndarray
    trust: float | None
    solver_tol: float = 1e-6
    max_iter: int = 30


def solve_cbf_qp(row, s, a_nom, st):
    """min 0.5 (a-a_nom)'W(a-a_nom)  s.t.  r'a >= r'a0 + s, box, trust."""
    n = a_nom.shape[0]
    r, b0 = row, s
    lo = jnp.broadcast_to(jnp.asarray(st.lo, a_nom.dtype), (n,))
    hi = jnp.broadcast_to(jnp.asarray(st.hi, a_nom.dtype), (n,))
    cols = [
        jnp.reshape(-r, (1, n)),
        jnp.eye(n, dtype=a_nom.dtype),
        -jnp.eye(n, dtype=a_nom.dtype),
    ]
    rhs = [jnp.reshape(-(r @ a_nom + b0), (1,)), hi, -lo]
    if st.trust is not None:
        cols += [jnp.eye(n, dtype=a_nom.dtype), -jnp.eye(n, dtype=a_nom.dtype)]
        rhs += [a_nom + st.trust, -(a_nom - st.trust)]
    A = jnp.concatenate(cols, axis=0)
    b = jnp.concatenate(rhs, axis=0)
    # QPax convention: A x = b are equalities, G x <= h are inequalities.
    A_eq = jnp.zeros((0, n), dtype=a_nom.dtype)
    b_eq = jnp.zeros((0,), dtype=a_nom.dtype)
    a, slack, z, y, converged, iters = qpax.solve_qp(
        st.W,
        -st.W @ a_nom,
        A_eq,
        b_eq,
        A,
        b,
        solver_tol=st.solver_tol,
        max_iter=st.max_iter,
    )
    return a, converged, iters


def acceptance(a_star, a_nom, r, h, rate0, kappa, st):
    """Accept only finite, in-box, linear-row-satisfying proposals.

    No nonlinear postcheck: the controller checks the matrices it actually
    solved, never the (unavailable without another model call) true rate.
    """
    finite = jnp.all(jnp.isfinite(a_star))
    in_box = jnp.all(a_star >= st.lo - 1e-9) & jnp.all(a_star <= st.hi + 1e-9)
    lin_res = r @ (a_star - a_nom) + kappa * h + rate0
    lin_ok = lin_res >= -1e-7
    return finite, in_box, lin_res, lin_ok, finite & in_box & lin_ok


# --------------------------------------------------------------------------
# controller
# --------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class SingleQPController:
    """One linearisation + at most one QP solve per decision."""

    model: PredictionModel
    barrier: Barrier
    qp: QPSettings
    kappa: float

    @classmethod
    def build(cls, model_path, art, delta, threshold_c, kappa, qp, *, jit=True):
        m = PredictionModel.build(model_path, art, delta)
        ctl = cls(m, Barrier(art, threshold_c), qp, kappa)
        return ctl if not jit else ctl.compile()

    # ---- the decision ----------------------------------------------------
    def nominal(self, x):
        return C.policy(self.barrier.art, obs_of(x, self.barrier.art))

    def h(self, x):
        return self.barrier.h(x)

    def decide(self, x, a_nom):
        r, rate0, h, grad = cbf_row(self.model, self.barrier, x, a_nom)
        s = -self.kappa * h - rate0
        a_star, conv, iters = solve_cbf_qp(r, s, a_nom, self.qp)
        finite, in_box, lin_res, lin_ok, accept = acceptance(
            a_star, a_nom, r, h, rate0, self.kappa, self.qp
        )
        a_out = jnp.where(accept, a_star, a_nom)
        return a_out, {
            "a_star": a_star,
            "h": h,
            "grad_norm": jnp.linalg.norm(grad),
            "rate0": rate0,
            "r": r,
            "row_norm": jnp.linalg.norm(r),
            "s": s,
            "lin_res": lin_res,
            "converged": conv,
            "iters": iters,
            "accepted": accept,
            "finite": finite,
            "in_box": in_box,
            "action_change": jnp.max(jnp.abs(a_out - a_nom)),
        }

    def compile(self):
        decide = jax.jit(self.decide)
        decide_x = jax.jit(lambda x: self.decide(x, self.nominal(x)))
        return _Jitted(decide, decide_x, self)


class _Jitted:
    """Jitted facade that keeps the dataclass payload accessible."""

    def __init__(self, decide, decide_x, inner):
        self._decide = decide
        self._decide_x = decide_x
        self.inner = inner
        self.model = inner.model
        self.barrier = inner.barrier
        self.qp = inner.qp
        self.kappa = inner.kappa

    def decide(self, x, a_nom):
        return self._decide(x, a_nom)

    def decide_x(self, x):
        """Full decision from the state alone: nominal policy included."""
        return self._decide_x(x)

    def nominal(self, x):
        o = obs_of(x, self.barrier.art)
        return C.policy(self.barrier.art, o)

    def h(self, x):
        return self.barrier.h(x)


def step_full(model_full, art, x, u):
    """One full evaluation control interval at the evaluation timestep.

    Returns the successor augmented state: ``u`` is written into the
    previous-target channel (the discrete boundary event) and the phase wraps.
    """
    q1, v1 = C.make_step(model_full, art)(x.qpos, x.qvel, u)
    return X(
        qpos=q1,
        qvel=v1,
        phi=C.wrap_phase(x.phi + 2.0 * jnp.pi * C.CTRL_DT * x.freq),
        freq=x.freq,
        u_prev=u,
        cmd=x.cmd,
    )
