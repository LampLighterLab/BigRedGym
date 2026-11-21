"""Unconstrained soft-penalty action optimization on a Q-derived objective.

Formulation (fixed by the investigation brief, not a CBF convention):

    a0       = pi(s)                       policy deterministic mean
    s_next   = F(s, a)                     one FULL original control interval
    b(s, a)  = Q(s, a) - theta
    h(s)     = Q(s, pi(s)) - theta
    c(s, a)  = h(s_next) - (1 - beta) * b(s, a)
             = Q(s_next) - (1 - beta) * Q(s, a) - beta * theta
    P_tau(z) = tau * log(1 + exp(-z / tau))
    L(a)     = 0.5 * ||a - a0||^2 + m_b * P_tau(b) + m_c * P_tau(c)

There are no action bounds, clipping, projection or trust region here.  The
task's own torque clipping stays inside the physics step.  Gradients of L are
taken with forward-mode AD through the whole composite objective (primal policy,
Q, one MJX full step, successor policy and successor Q).

Everything is JAX float64.
"""

import json
from typing import NamedTuple

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

import q2cbf as C  # noqa: E402

N_ACT = C.N_ACT
CTRL_DT = C.CTRL_DT


# --------------------------------------------------------------------------
# augmented state and the full-interval successor map
# --------------------------------------------------------------------------
class X(NamedTuple):
    """Augmented state: physics plus the fields the successor obs needs."""

    qpos: jnp.ndarray
    qvel: jnp.ndarray
    phi: jnp.ndarray
    freq: jnp.ndarray
    u_prev: jnp.ndarray
    cmd: jnp.ndarray


def obs_of(x, art, u_prev=None):
    u = x.u_prev if u_prev is None else u_prev
    return C.obs_from(x.qpos, x.qvel, u, x.cmd, x.phi, x.freq, art)


def advance_phase(x):
    """One control interval of the task's own phase bookkeeping."""
    return C.wrap_phase(x.phi + 2.0 * jnp.pi * CTRL_DT * x.freq)


def successor(model, art, x, u):
    """F: one complete original control interval (decimation == 1, dt == 0.02).

    The physics advance carries the PD torque built from ``u`` (with the real
    torque clip), the phase advances once, and ``u`` is written into the
    previous-target channel that the successor observation reads.  The write is
    a boundary event: ``u`` enters the successor observation directly rather
    than through a differentiated copy of the buffer.
    """
    q1, v1 = C.make_step(model, art)(x.qpos, x.qvel, u)
    return X(
        qpos=q1,
        qvel=v1,
        phi=advance_phase(x),
        freq=x.freq,
        u_prev=u,
        cmd=x.cmd,
    )


def torque(art, x, u):
    """The task's PD torque before clipping, and the clip residual."""
    target = u * art["scale"]["dof_pos_target"]
    raw = art["p_gains"] * (target + art["default_dof"] - x.qpos[7:]) - art[
        "d_gains"
    ] * x.qvel[6:]
    return raw


def saturating_fraction(art, x, u):
    raw = torque(art, x, u)
    lim = art["tau_lim"]
    return jnp.mean((jnp.abs(raw) >= lim * (1.0 - 1e-9)).astype(jnp.float64))


# --------------------------------------------------------------------------
# objective
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# optional, explicitly declared trust region on the correction
# --------------------------------------------------------------------------
def trust_penalty(delta, sigma, spec):
    """Penalty on the normalised correction ``delta / sigma``.

    ``s = mean_i (delta_i / sigma_i)^2`` is the squared RMS deviation in units
    of the policy's own log-std (``actor_std``, a fixed per-joint vector in
    action units).  ``r`` is the radius in those units, so ``r = 1`` means "the
    correction is, on average, one policy sigma".

    ``form = "hinge"``: ``lam * max(0, s/r^2 - 1)^2`` (zero inside, quadratic
    outside).  ``form = "log"``: an extended-value logarithmic barrier,
    ``-lam * log(1 - s/r^2)`` inside, continued with a C1 quadratic beyond
    ``0.95 r^2`` so that a large step cannot jump the wall into a flat region.

    This term is *not* part of the study's primary objective; it is the
    declared variant described in the report.
    """
    if spec is None:
        return jnp.asarray(0.0)
    form, r, lam = spec
    t = jnp.sum((delta / sigma) ** 2) / delta.shape[0] / (r * r)
    if form == "hinge":
        return lam * jnp.square(jnp.maximum(0.0, t - 1.0))
    if form == "log":
        t0 = 0.95
        v0 = -jnp.log(1.0 - t0)
        d0 = 1.0 / (1.0 - t0)
        inside = -jnp.log(jnp.maximum(1.0 - t, 1e-12))
        outside = v0 + d0 * (t - t0) + (d0 / 0.05) * jnp.square(t - t0)
        return lam * jnp.where(t < t0, inside, outside)
    raise ValueError(f"unknown trust form {form!r}")


def softplus_penalty(z, tau):
    """P_tau(z) = tau * log(1 + exp(-z/tau)), numerically stable."""
    return tau * jax.nn.softplus(-z / tau)


class Objective:
    """L(a) for one fixed state, plus its residual components."""

    def __init__(self, art, model, theta, beta, m_b, m_c, tau, trust=None):
        self.art = art
        self.model = model
        self.theta = jnp.asarray(theta, jnp.float64)
        self.beta = jnp.asarray(beta, jnp.float64)
        self.m_b = jnp.asarray(m_b, jnp.float64)
        self.m_c = jnp.asarray(m_c, jnp.float64)
        self.tau = jnp.asarray(tau, jnp.float64)
        self.trust = trust
        self.sigma = jnp.asarray(art["actor_std"], jnp.float64)

    # --- pieces -----------------------------------------------------------
    def q(self, x, a):
        # Q(s, a) at the *current* state: the observation is the one the task
        # presents at decision time, so its previous-target channel is
        # x.u_prev, not a.  (The successor observation is built with u_prev = a
        # in successor_obs, because that is what the *next* observation holds.)
        return C.q_value(self.art, obs_of(x, self.art), a)

    def b(self, x, a):
        return self.q(x, a) - self.theta

    def successor_obs(self, x, a):
        q1, v1 = C.make_step(self.model, self.art)(x.qpos, x.qvel, a)
        return C.obs_from(q1, v1, a, x.cmd, advance_phase(x), x.freq, self.art)

    def h(self, obs):
        """h(s) = Q(s, pi(s)) - theta."""
        return C.q_value(self.art, obs, C.policy(self.art, obs)) - self.theta

    def h_next(self, x, a):
        return self.h(self.successor_obs(x, a))

    def c(self, x, a):
        return self.h_next(x, a) - (1.0 - self.beta) * self.b(x, a)

    def terms(self, x, a):
        obs_s = self.successor_obs(x, a)
        q = self.q(x, a)
        b = q - self.theta
        h1 = self.h(obs_s)
        c = h1 - (1.0 - self.beta) * b
        return {
            "q": q,
            "b": b,
            "h_next": h1,
            "c": c,
            "pb": softplus_penalty(b, self.tau),
            "pc": softplus_penalty(c, self.tau),
        }

    def loss_from(self, x, a, a0, b, c):
        return (
            0.5 * jnp.sum((a - a0) ** 2)
            + self.m_b * softplus_penalty(b, self.tau)
            + self.m_c * softplus_penalty(c, self.tau)
            + trust_penalty(a - a0, self.sigma, self.trust)
        )

    def loss(self, x, a, a0):
        t = self.terms(x, a)
        return self.loss_from(x, a, a0, t["b"], t["c"])


# --------------------------------------------------------------------------
# forward-mode value and gradient
# --------------------------------------------------------------------------
def value_and_jacfwd(f, a, n=N_ACT):
    """Primal value plus the full Jacobian from ONE linearisation.

    ``jax.linearize`` builds the forward-mode (JVP) approximation; the n basis
    tangents are batched with ``vmap``.  No reverse-mode pass touches the
    physics solver.
    """
    value, tangent_fun = jax.linearize(f, a)
    basis = jnp.eye(n, dtype=a.dtype)
    return value, jax.vmap(tangent_fun)(basis)


# --------------------------------------------------------------------------
# solver
# --------------------------------------------------------------------------
def make_tx(kind, lr):
    """Released Optax optimiser.  Only these two names are part of the study."""
    if kind == "adam":
        return optax.adam(lr)
    if kind == "sgd":
        # explicitly no momentum
        return optax.sgd(lr, momentum=None)
    raise ValueError(f"unsupported optimizer {kind!r}")


class Controller:
    """Fixed-budget unconstrained optimiser on L, one decision at a time.

    Optimiser state is re-initialised at every decision (no warm start).
    ``diagnostics`` selects whether the nominal-side components are evaluated
    inside the decision; latency runs use ``"final"`` so the measured boundary
    only pays for what the controller needs.
    """

    def __init__(self, art, model, cfg, kind="adam", lr=0.1, updates=1,
                 diagnostics="final"):
        self.art = art
        self.model = model
        self.obj = Objective(
            art,
            model,
            theta=cfg["theta"],
            beta=cfg["beta"],
            m_b=cfg["m_b"],
            m_c=cfg["m_c"],
            tau=cfg["tau"],
            trust=cfg.get("trust"),
        )
        self.cfg = dict(cfg, kind=kind, lr=lr, updates=updates)
        self.tx = make_tx(kind, lr)
        self.updates = int(updates)
        self.diagnostics = diagnostics
        self._decide_jit = jax.jit(self._decide)

    # --- one decision -----------------------------------------------------
    def _decide(self, x):
        obj, art = self.obj, self.art
        a0 = C.policy(art, obs_of(x, art))

        def body(carry, _):
            a, opt_state = carry
            value, grad = value_and_jacfwd(lambda aa: obj.loss(x, aa, a0), a)
            updates, opt_state = self.tx.update(grad, opt_state, a)
            a_new = optax.apply_updates(a, updates)
            return (a_new, opt_state), (value, jnp.linalg.norm(grad))

        opt_state = self.tx.init(a0)
        (a_opt, _), (losses, gnorm) = jax.lax.scan(
            body, (a0, opt_state), None, length=self.updates
        )
        t1 = obj.terms(x, a_opt)
        finite = (
            jnp.all(jnp.isfinite(a_opt))
            & jnp.isfinite(t1["q"])
            & jnp.isfinite(t1["b"])
            & jnp.isfinite(t1["c"])
        )
        # Numerical-failure fallback only: the nominal action.  This is not a
        # safety guarantee and is reported as a fallback, never as success.
        a_out = jnp.where(finite, a_opt, a0)
        loss1 = obj.loss_from(x, a_out, a0, t1["b"], t1["c"])
        diag = {
            "a0_max": jnp.max(jnp.abs(a0)),
            "a_max": jnp.max(jnp.abs(a_out)),
            "action_change": jnp.max(jnp.abs(a_out - a0)),
            # signed per-joint offset, so a closed-loop run can separate a
            # systematic bias (what moves the plant's equilibrium) from Adam's
            # per-step chatter (which averages out); reported as a 12-vector
            "a_off": a_out - a0,
            "trust_rms": jnp.sqrt(
                jnp.mean(((a_out - a0) / obj.sigma) ** 2)
            ),
            "trust_max": jnp.max(jnp.abs((a_out - a0) / obj.sigma)),
            "loss0": losses[0] if self.updates > 0 else loss1,
            "loss": loss1,
            "b": t1["b"],
            "c": t1["c"],
            "h_next": t1["h_next"],
            "q": t1["q"],
            "pb": t1["pb"],
            "pc": t1["pc"],
            "grad_norm": gnorm[-1] if self.updates > 0 else jnp.zeros(()),
            "grad_norm0": gnorm[0] if self.updates > 0 else jnp.zeros(()),
            "losses": losses,
            "fallback": ~finite,
            "sat_frac0": saturating_fraction(art, x, a0),
            "sat_frac": saturating_fraction(art, x, a_out),
        }
        if self.diagnostics == "full":
            t0 = obj.terms(x, a0)
            diag["b0"] = t0["b"]
            diag["c0"] = t0["c"]
            diag["h0"] = t0["h_next"]
            diag["q0"] = t0["q"]
        return a_out, diag

    def decide(self, x):
        return self._decide_jit(x)

    decide_x = decide

    def describe(self):
        return dict(self.cfg)


def build(model_path, art, cfg, **kw):
    model, _ = C.build_model(model_path, CTRL_DT)
    return Controller(art, model, cfg, **kw)
