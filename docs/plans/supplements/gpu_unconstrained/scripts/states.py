"""Reproducible probe states for the unconstrained-optimization experiment.

Two sources, both deterministic:

* the recorded 100-step Q2/Warp reference rollout (``artifacts/torch_ref.npz``),
  states ``t0..t99``;
* constructed probes: standing, two torque-saturation levels, and free flight
  (the same state lifted clear of the ground).

Contact counts come from the diagnostic MJX model after one full step, so they
describe the same map the objective differentiates.  MJX pads its contact
arrays, so an "active" contact is a contact point with negative distance.
"""

import jax
import jax.numpy as jnp
import numpy as np

import q2cbf as C
import uncon as U

REF = np.load("artifacts/torch_ref.npz")
N_ROLLOUT = 100


def _f(x):
    return jnp.asarray(x, jnp.float64)


def from_rollout(t, art=None, scale=None):
    """State at rollout index ``t``; previous target is action[t-1] (zeros at 0)."""
    u_prev = (
        _f(REF["action"][t - 1]) if t > 0 else jnp.zeros(12, jnp.float64)
    )
    return U.X(
        qpos=_f(REF["qpos_pre"][t]),
        qvel=_f(REF["qvel_pre"][t]),
        phi=_f(REF["phase"][t, 0]),
        freq=_f(REF["phase"][t, 1]),
        u_prev=u_prev,
        cmd=jnp.array([1.0, 0.0, 0.0], jnp.float64),
    )


def from_ref_probe(name):
    """stand / sat1 / satfull probes recorded by the earlier investigation."""
    ob = REF[f"{name}_obs"]
    phi = float(np.arctan2(ob[45], ob[46]))
    freq = float(ob[47])
    meta = C.load_weights("artifacts", "artifacts/q/manifest.json")
    cmd = np.asarray(ob[6:9]) * np.asarray(meta["scale"]["commands"])
    return U.X(
        qpos=_f(REF[f"{name}_qpos"]),
        qvel=_f(REF[f"{name}_qvel"]),
        phi=jnp.asarray(phi, jnp.float64),
        freq=jnp.asarray(freq, jnp.float64),
        u_prev=_f(ob[33:45]),
        cmd=_f(cmd),
    )


def bank(art):
    """Ordered dict name -> X, plus a category label per state."""
    out, cat = {}, {}
    for t in range(N_ROLLOUT):
        out[f"t{t}"] = from_rollout(t)
        cat[f"t{t}"] = "rollout"
    for name in ("stand", "sat1", "satfull"):
        out[name] = from_ref_probe(name)
        cat[name] = name
    # free flight: the same posture lifted clear of the ground, still falling
    x = from_rollout(10)
    out["flight"] = x._replace(
        qpos=x.qpos.at[2].add(2.0), qvel=x.qvel.at[2].set(0.0)
    )
    cat["flight"] = "flight"
    # in-contact-low: a crouched body, feet still loaded
    x = from_rollout(30)
    out["low"] = x._replace(qpos=x.qpos.at[2].add(-0.06))
    cat["low"] = "low"
    return out, cat


def contact_count(model, art, x, u):
    """Active contact points (negative distance) after one full step."""
    import mujoco.mjx as mjx

    tau = jnp.clip(U.torque(art, x, u), -art["tau_lim"], art["tau_lim"])
    data = mjx.make_data(model).replace(
        qpos=x.qpos,
        qvel=x.qvel,
        qfrc_applied=jnp.zeros(model.nv, jnp.float64).at[6:].set(tau),
    )
    out = mjx.step(model, data)
    return jnp.sum(out.contact.dist < 0.0), out.contact.dist


def summarise_state(art, model, obj, x):
    """Nominal-side descriptors of a probe state."""
    a0 = C.policy(art, U.obs_of(x, art))
    t = obj.terms(x, a0)
    ncon, dist = contact_count(model, art, x, a0)
    return {
        "a0": a0,
        "b0": t["b"],
        "c0": t["c"],
        "h0": t["h_next"],
        "q0": t["q"],
        "sat0": U.saturating_fraction(art, x, a0),
        "ncon": ncon,
        "dist": dist,
    }


def tuning_mask(names):
    """Declared split: rollout states 0-49 tune, the rest evaluates."""
    tune = [n for n in names if n.startswith("t") and int(n[1:]) < 50]
    held = [n for n in names if n not in tune]
    return tune, held
