"""State construction from the recorded Q2 reference rollout."""

import jax.numpy as jnp
import numpy as np

import single_qp as S

REF = np.load("artifacts/torch_ref.npz")
SC = None  # filled by prepare()


def prepare(art):
    global SC
    SC = art["scale"]
    return art


def _f(x):
    return jnp.asarray(x, jnp.float64)


def from_rollout(t, u_prev=None):
    """State at rollout index ``t``; the previous target is action[t-1]*scale."""
    cfg_phi = float(REF["phase"][t, 0])
    freq = float(REF["phase"][t, 1])
    if u_prev is None:
        u_prev = (
            _f(REF["action"][max(t - 1, 0)]) if t > 0 else jnp.zeros(12, jnp.float64)
        )
    return S.X(
        qpos=_f(REF["qpos_pre"][t]),
        qvel=_f(REF["qvel_pre"][t]),
        phi=jnp.array(cfg_phi),
        freq=jnp.array(freq),
        u_prev=u_prev,
        cmd=jnp.array([1.0, 0.0, 0.0]),
    )


def probe(name):
    """stand / sat1 / satfull, with phase and command recovered from the obs."""
    ob = REF[f"{name}_obs"]
    phi = float(np.arctan2(ob[45], ob[46]))
    freq = float(ob[47])
    cmd = np.asarray(ob[6:9]) * np.asarray(SC["commands"])
    return S.X(
        qpos=_f(REF[f"{name}_qpos"]),
        qvel=_f(REF[f"{name}_qvel"]),
        phi=jnp.array(phi),
        freq=jnp.array(freq),
        u_prev=_f(ob[33:45]),
        cmd=_f(cmd),
    )


def q_ref(t):
    return float(REF["q_value"][t])


STATES = [0, 1, 4, 6, 10, 28, 39, 76]
