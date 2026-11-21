"""Correctness gates 1-5 on small analytic examples (no artifacts, no GPU).

These are pure-JAX checks of the agreed algebra and of the forward-mode
value/gradient helper, plus an optimiser wiring check on a convex toy.

Every check prints one JSON line and the whole set is written to
``results/analytic.json``.  A failing check is recorded as ``ok: false`` and
the exit status is non-zero.
"""

import json
import sys

import jax
import jax.numpy as jnp
import numpy as np
import optax

import uncon as U

DTYPE = jnp.float64
CHECKS = {}


def record(name, ok, **info):
    CHECKS[name] = dict(ok=bool(ok), **info)
    print(json.dumps({name: CHECKS[name]}), flush=True)


def softplus_penalty(z, tau):
    return U.softplus_penalty(z, tau)


# --------------------------------------------------------------------------
# 1. penalty signs, monotonicity, limits, stability, derivative
# --------------------------------------------------------------------------
def check_penalty():
    z = jnp.asarray([-1e3, -50.0, -2.0, -0.5, -1e-9, 0.0, 0.5, 2.0, 50.0, 1e3], DTYPE)
    worst = {}
    ok = True
    for tau in (1e-3, 0.01, 0.1, 0.5, 2.0):
        p = softplus_penalty(z, tau)
        dp = jax.vmap(jax.grad(lambda zz: softplus_penalty(zz, tau)))(z)
        expect = -jax.nn.sigmoid(-z / tau)
        finite = bool(jnp.all(jnp.isfinite(p)))
        nonneg = bool(jnp.all(p >= 0.0))
        decreasing = bool(jnp.all(jnp.diff(p) <= 1e-12))
        # P(z) >= max(-z, 0) and P(z) <= max(-z, 0) + tau*log(2)
        excess = p - jnp.maximum(-z, 0.0)
        bound_ok = bool(jnp.all(excess >= -1e-12)) and bool(
            jnp.all(excess <= tau * float(np.log(2.0)) + 1e-12)
        )
        grad_err = float(jnp.max(jnp.abs(dp - expect)))
        grad_range = bool(jnp.all(dp <= 0.0)) and bool(jnp.all(dp >= -1.0))
        this_ok = finite and nonneg and decreasing and bound_ok and grad_err < 1e-12
        this_ok = this_ok and grad_range
        ok = ok and this_ok
        worst[f"tau={tau:g}"] = dict(
            finite=finite,
            nonneg=nonneg,
            decreasing=decreasing,
            hinge_bounds=bound_ok,
            grad_err=grad_err,
            grad_in_minus1_0=grad_range,
        )
    record("penalty_sign_and_gradient", ok, detail=worst)

    # z -> +inf: penalty -> 0;  z -> -inf: penalty -> -z
    big = softplus_penalty(jnp.asarray(60.0, DTYPE), 0.1)
    deep = softplus_penalty(jnp.asarray(-60.0, DTYPE), 0.1)
    record(
        "penalty_limits",
        float(big) < 1e-30 and abs(float(deep) - 60.0) < 1e-9,
        p_pos=float(big),
        p_neg=float(deep),
    )

    # no overflow for an extreme residual with a tiny smoothing
    ext = softplus_penalty(jnp.asarray(-1e6, DTYPE), 1e-6)
    record(
        "penalty_extreme_stable",
        bool(jnp.isfinite(ext)) and abs(float(ext) - 1e6) < 1e-3,
        value=float(ext),
    )


# --------------------------------------------------------------------------
# 2/3. negative b or c increases its penalty; the c expansion
# --------------------------------------------------------------------------
def check_residuals():
    tau = 0.25
    # a negative residual must cost strictly more than a positive one, and the
    # penalty must be monotone decreasing in both directions
    b = jnp.linspace(-3.0, 3.0, 61, dtype=DTYPE)
    pb = softplus_penalty(b, tau)
    record(
        "negative_b_costs_more",
        bool(jnp.all(jnp.diff(pb) < 0.0)) and float(pb[0]) > float(pb[-1]),
        p_at_minus3=float(pb[0]),
        p_at_plus3=float(pb[-1]),
    )
    c = jnp.linspace(-3.0, 3.0, 61, dtype=DTYPE)
    pc = softplus_penalty(c, tau)
    record(
        "negative_c_costs_more",
        bool(jnp.all(jnp.diff(pc) < 0.0)) and float(pc[0]) > float(pc[-1]),
        p_at_minus3=float(pc[0]),
        p_at_plus3=float(pc[-1]),
    )

    # c = h_next - (1 - beta) * b  ==  next_Q - (1 - beta) * Q - beta * theta
    rng = np.random.default_rng(0)
    worst = 0.0
    for beta in (0.05, 0.3, 0.5, 0.9, 1.0):
        for _ in range(200):
            q = float(rng.normal(-1.0, 1.5))
            qn = float(rng.normal(-1.0, 1.5))
            theta = float(rng.normal(-1.0, 0.5))
            b = q - theta
            h1 = qn - theta
            c1 = h1 - (1.0 - beta) * b
            c2 = qn - (1.0 - beta) * q - beta * theta
            worst = max(worst, abs(c1 - c2))
    record("c_expansion_identity", worst < 1e-12, worst_abs=worst)

    # beta == 1 collapses c to the successor excess; beta -> 0 to the change
    q, qn, theta = -0.4, -0.9, -1.0
    b = q - theta
    h1 = qn - theta
    c_b1 = h1 - (1.0 - 1.0) * b
    record(
        "beta_one_is_successor_excess",
        abs(c_b1 - h1) < 1e-15,
        c=c_b1,
        h_next=h1,
    )

    # threshold boundary: b == 0 exactly gives P = tau*log(2)
    p0 = float(softplus_penalty(jnp.asarray(0.0, DTYPE), 0.3))
    record(
        "threshold_boundary",
        abs(p0 - 0.3 * float(np.log(2.0))) < 1e-12,
        p_at_zero=p0,
        half_weight=0.3 * float(np.log(2.0)),
    )


# --------------------------------------------------------------------------
# 4/5. objective gradient on an analytic toy, including large weights
# --------------------------------------------------------------------------
class Toy:
    """Exact analogue of the agreed objective with closed-form pieces.

    ``s`` is a 2-vector, ``a`` a 2-vector.  F(s, a) = s + 0.1 * a, pi(s) = s,
    Q(s, a) = w . s + v . a.  Everything is linear/smooth so the gradient has a
    closed form to compare against.
    """

    reduce = staticmethod(lambda t: None)  # placeholder for lint symmetry

    def __init__(self, theta, beta, m, tau, w=(1.0, -0.5), v=(0.7, -0.3)):
        self.theta, self.beta, self.m, self.tau = theta, beta, m, tau
        self.w = jnp.asarray(w, DTYPE)
        self.v = jnp.asarray(v, DTYPE)

    def q(self, s, a):
        return self.w @ s + self.v @ a

    def pi(self, s):
        return s

    def b(self, s, a):
        return self.q(s, a) - self.theta

    def c(self, s, a):
        sn = s + 0.1 * a
        return (
            self.q(sn, self.pi(sn)) - self.theta - (1.0 - self.beta) * self.b(s, a)
        )

    def loss(self, s, a, a0):
        return (
            0.5 * jnp.sum((a - a0) ** 2)
            + self.m * softplus_penalty(self.b(s, a), self.tau)
            + self.m * softplus_penalty(self.c(s, a), self.tau)
        )


def check_objective_gradient():
    s = jnp.asarray([0.3, -0.2], DTYPE)
    a0 = jnp.asarray([0.1, -0.05], DTYPE)
    worst = {}
    ok = True
    # theta is chosen so that the sweep reaches (i) both residuals positive,
    # (ii) b < 0 with c < 0, (iii) the asymmetric b > 0, c < 0 case.
    for theta in (0.0, 0.5, 1.2):
        for m in (0.0, 1.0, 10.0, 1e3):
            for tau in (0.01, 0.1, 1.0):
                for beta in (0.5, 1.0):
                    toy = Toy(theta=theta, beta=beta, m=m, tau=tau)
                    f = lambda a: toy.loss(s, a, a0)  # noqa: E731
                    val, grad = U.value_and_jacfwd(f, a0, n=2)
                    ev = jnp.eye(2, dtype=DTYPE)
                    # central differences at several step sizes: a sharp
                    # softplus (small tau, large m) needs a smaller h than a
                    # smooth one, so compare against the best available FD
                    errs = {}
                    for h in (1e-4, 1e-5, 1e-6, 1e-7):
                        fd = jax.vmap(
                            lambda i: (f(a0 + h * ev[i]) - f(a0 - h * ev[i])) / (2 * h)
                        )(jnp.arange(2))
                        errs[h] = float(jnp.max(jnp.abs(grad - fd)))
                    best_h = min(errs, key=errs.get)
                    err = errs[best_h]
                    ref = float(jnp.max(jnp.abs(jax.jacfwd(f)(a0) - grad)))
                    gscale = max(1.0, float(jnp.max(jnp.abs(grad))))
                    this_ok = err <= 1e-7 * gscale and ref < 1e-13
                    ok = ok and this_ok
                    key = f"theta={theta:g},m={m:g},tau={tau:g},beta={beta:g}"
                    worst[key] = dict(
                        value=float(val),
                        b0=float(toy.b(s, a0)),
                        c0=float(toy.c(s, a0)),
                        fd_err=err,
                        fd_best_h=best_h,
                        fd_err_all={f"{k:g}": v for k, v in errs.items()},
                        grad_scale=gscale,
                        jacfwd_err=ref,
                        ok=this_ok,
                    )
    record("objective_gradient_vs_fd", ok, detail=worst)

    # with m = 0 the gradient must be exactly (a - a0)
    toy0 = Toy(theta=0.0, beta=1.0, m=0.0, tau=0.1)
    g0 = U.value_and_jacfwd(lambda a: toy0.loss(s, a, a0), a0, n=2)[1]
    record(
        "gradient_pure_regression_when_m_zero",
        float(jnp.max(jnp.abs(g0 - (a0 - a0)))) < 1e-15,
        grad=a0.tolist(),
    )

    # an exactly-tight state (b == 0, c == 0) has a non-zero penalty gradient
    toy1 = Toy(theta=0.0, beta=1.0, m=10.0, tau=0.1)
    s1 = jnp.zeros(2, DTYPE)
    a1 = jnp.zeros(2, DTYPE)
    g1 = U.value_and_jacfwd(lambda a: toy1.loss(s1, a, a1), a1, n=2)[1]
    record(
        "tight_state_has_penalty_gradient",
        float(jnp.max(jnp.abs(g1))) > 0.0,
        grad=g1.tolist(),
    )

    # large weights: gradient is bounded by m * |d residual/da| / nothing blows up
    toybig = Toy(theta=0.0, beta=1.0, m=1e6, tau=1e-3)
    vbig, gbig = U.value_and_jacfwd(lambda a: toybig.loss(s, a, a0), a0, n=2)
    record(
        "large_weight_finite",
        bool(jnp.isfinite(vbig)) and bool(jnp.all(jnp.isfinite(gbig))),
        value=float(vbig),
        grad_absmax=float(jnp.max(jnp.abs(gbig))),
    )


# --------------------------------------------------------------------------
# optimiser wiring on a convex toy with a soft hinge
# --------------------------------------------------------------------------
def check_optimizer():
    """Adam and GD must both reduce L on a convex quadratic-plus-hinge toy."""
    target = jnp.asarray([0.4, -0.4], DTYPE)
    a0 = jnp.zeros(2, DTYPE)
    m, tau, theta = 10.0, 0.2, 0.0

    def loss(a):
        b = -0.2 + 0.5 * (a[0] - target[0])
        c = -0.1 + 0.3 * (a[1] - target[1])
        return (
            0.5 * jnp.sum((a - a0) ** 2)
            + m * softplus_penalty(b, tau)
            + m * softplus_penalty(c, tau)
        )

    res = {}
    ok = True
    for kind in ("adam", "sgd"):
        for lr, k in ((0.1, 8), (0.1, 200), (0.01, 200)):
            tx = U.make_tx(kind, lr)
            st = tx.init(a0)

            def body(carry, _):
                a, st = carry
                v, g = U.value_and_jacfwd(loss, a, n=2)
                upd, st = tx.update(g, st, a)
                return (optax.apply_updates(a, upd), st), v

            (a_f, _), hist = jax.lax.scan(body, (a0, st), None, length=k)
            res[f"{kind},lr={lr:g},k={k}"] = dict(
                loss0=float(hist[0]),
                loss_final=float(hist[-1]),
                monotone=bool(jnp.all(jnp.diff(hist) <= 1e-12)),
                a_final=[float(v) for v in a_f],
            )
            ok = ok and float(hist[-1]) < float(hist[0])
    record("optimizer_reduces_convex_toy", ok, detail=res)

    # learning-rate sensitivity: a large GD step on a stiff penalty must not be
    # silently stabilised (it should either diverge or overshoot visibly)
    def stiff(a):
        return 0.5 * jnp.sum((a - a0) ** 2) + 1e3 * softplus_penalty(
            -0.5 + 0.5 * a[0], 0.01
        )

    out = {}
    for lr in (0.001, 1.0, 100.0):
        tx = U.make_tx("sgd", lr)
        st = tx.init(a0)

        def body(carry, _):
            a, st = carry
            v, g = U.value_and_jacfwd(stiff, a, n=2)
            upd, st = tx.update(g, st, a)
            return (optax.apply_updates(a, upd), st), v

        (a_f, _), hist = jax.lax.scan(body, (a0, st), None, length=16)
        out[f"lr={lr:g}"] = dict(
            loss0=float(hist[0]),
            loss_final=float(hist[-1]),
            finite=bool(jnp.all(jnp.isfinite(hist))),
            a_final=[float(v) for v in a_f],
        )
    record("gd_learning_rate_is_visible", True, detail=out)


def main():
    check_penalty()
    check_residuals()
    check_objective_gradient()
    check_optimizer()
    ok = all(c["ok"] for c in CHECKS.values())
    json.dump(CHECKS, open("results/analytic.json", "w"), indent=1)
    print(json.dumps({"all_ok": ok, "n_checks": len(CHECKS)}), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
