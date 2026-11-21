"""Core pieces for the single-QP continuous-time CBF investigation.

Everything here is JAX float64.  The policy is the artifact's deterministic mean
(``act_inference``) and the Q is the artifact fitted for that actor.  The
controller works on the *augmented* state

    x = (qpos, qvel, phi, f, u_prev, cmd)

with ``phi`` the gait phase, ``f`` the gait frequency, ``u_prev`` the policy-unit
joint-target action that was assigned at the previous control boundary, and
``cmd`` the velocity command.  Within the barrier's small step the continuous
components ``(qpos, qvel, phi)`` flow and ``(u_prev, cmd)`` are held fixed; the
``u_prev`` write is a discrete boundary event, never differentiated through.
"""

import json

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

N_ACT = 12
OBS_DIM = 48
CTRL_DT = 0.02


# --------------------------------------------------------------------------
# artifacts
# --------------------------------------------------------------------------
def load_weights(path, q_manifest):
    w = np.load(f"{path}/weights.npz")
    meta = json.load(open(f"{path}/torch_ref_meta.json"))
    man = json.load(open(q_manifest))

    def J(k):
        return jnp.asarray(w[k], jnp.float64)

    art = {
        # The policy's log-std head, as a fixed per-joint vector in action
        # units.  It is the exploration scale the policy was trained with and
        # is the only "predicted std" the artifact exposes; it is state
        # independent (shape (12,)), which matters for what a trust region
        # built on it can mean.
        "actor_std": J("actor_std"),
        "actor": [
            J("actor_NN_0_weight").T,
            J("actor_NN_0_bias"),
            J("actor_NN_2_weight").T,
            J("actor_NN_2_bias"),
            J("actor_NN_4_weight").T,
            J("actor_NN_4_bias"),
            J("actor_NN_6_weight").T,
            J("actor_NN_6_bias"),
        ],
        "q": [
            J("q_net_0_weight").T,
            J("q_net_0_bias"),
            J("q_net_2_weight").T,
            J("q_net_2_bias"),
            J("q_net_4_weight").T,
            J("q_net_4_bias"),
        ],
        "obs_mean": jnp.asarray(man["obs_mean"], jnp.float64),
        "obs_std": jnp.asarray(man["obs_std"], jnp.float64),
        "default_dof": jnp.asarray(meta["default_dof_pos"], jnp.float64),
        "p_gains": jnp.asarray(meta["p_gains"], jnp.float64),
        "d_gains": jnp.asarray(meta["d_gains"], jnp.float64),
        "tau_lim": jnp.asarray(meta["torque_limits"], jnp.float64),
        "scale": {
            k: jnp.asarray(v, jnp.float64)
            for k, v in man["policy_spec"]["scales"].items()
        },
        "meta": meta,
        "manifest": man,
    }
    return art


def mlp(layers, x, act):
    n = len(layers) // 2
    for i in range(n):
        x = x @ layers[2 * i] + layers[2 * i + 1]
        if i < n - 1:
            x = act(x)
    return x


def policy(art, obs):
    """Deterministic policy mean in policy units (== torch ``act_inference``)."""
    return mlp(art["actor"], obs, jax.nn.elu)


def q_value(art, obs, action):
    x = (obs - art["obs_mean"]) / art["obs_std"]
    return jnp.squeeze(mlp(art["q"], jnp.concatenate([x, action]), jax.nn.relu))


def quat_rotate_inverse(q, v):
    """Q2 ``quat_rotate_inverse`` for a scalar-last [x, y, z, w] quaternion."""
    q_w = q[3]
    q_vec = q[:3]
    a = v * (2.0 * q_w**2 - 1.0)
    b = jnp.cross(q_vec, v) * q_w * 2.0
    c = q_vec * (q_vec @ v) * 2.0
    return a - b + c


def obs_from(qpos, qvel, u_prev, cmd, phi, freq, art):
    """48-D actor observation in the artifact's scaling.

    ``u_prev`` is the previous action in policy units; the ``dof_pos_target``
    channel is ``u_prev`` times the target scale divided by the same scale.
    MuJoCo stores the free-joint quaternion (w, x, y, z); Q2's
    ``quat_rotate_inverse`` wants (x, y, z, w).
    """
    base_quat = qpos[jnp.array([4, 5, 6, 3])]
    sc = art["scale"]
    return jnp.concatenate(
        [
            qvel[3:6] / sc["base_ang_vel"],
            quat_rotate_inverse(base_quat, jnp.array([0.0, 0.0, -1.0])),
            cmd / sc["commands"],
            (qpos[7:] - art["default_dof"]) / sc["dof_pos_obs"],
            qvel[6:] / sc["dof_vel"],
            (u_prev * sc["dof_pos_target"]) / sc["dof_pos_target"],
            jnp.array([jnp.sin(phi), jnp.cos(phi)]),
            jnp.array([freq]),
        ]
    )


# --------------------------------------------------------------------------
# free-joint local coordinates
# --------------------------------------------------------------------------
def quat_mul(a, b):
    """Hamilton product, (w, x, y, z) ordering (MuJoCo)."""
    w1, x1, y1, z1 = a[0], a[1], a[2], a[3]
    w2, x2, y2, z2 = b[0], b[1], b[2], b[3]
    return jnp.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def quat_from_rotvec(v):
    """Exponential map R^3 -> unit quaternion (w, x, y, z).

    Both branches are written from ``|v|^2`` so the map stays differentiable at
    ``v = 0`` under forward-mode AD (``sqrt`` at zero would give NaN tangents).
    """
    s2 = v @ v
    small = s2 < 1e-12
    th = jnp.sqrt(jnp.where(small, 1.0, s2))
    half_sinc = jnp.where(small, 0.5 * (1.0 - s2 / 24.0), jnp.sin(0.5 * th) / th)
    w = jnp.where(small, 1.0 - s2 / 8.0, jnp.cos(0.5 * th))
    return jnp.concatenate([jnp.reshape(w, (1,)), v * half_sinc])


def quat_to_rotvec(q):
    """Log map for a unit quaternion with non-negative scalar part.

    The small-angle branch is written with a safe denominator so the function
    stays differentiable at the identity (``s = 0``), which forward-mode
    derivatives of state conversions require.
    """
    q = q / jnp.linalg.norm(q)
    q = jnp.where(q[0] < 0.0, -q, q)
    s2 = q[1:] @ q[1:]
    small = s2 < 1e-12
    s = jnp.sqrt(jnp.where(small, 1.0, s2))
    scale = jnp.where(small, 2.0 / q[0], 2.0 * jnp.arctan2(s, q[0]) / s)
    return q[1:] * scale


def local_step(qpos, qpos2):
    """Local coordinate difference q^-1 * q2 for the free joint plus joints.

    The rotational part is expressed in the *body* frame at ``qpos``, matching
    MuJoCo's free-joint angular-velocity convention (right multiplication).
    """
    q = qpos[3:7]
    q2 = qpos2[3:7]
    qinv = jnp.concatenate([q[0:1], -q[1:]]) / (q @ q)
    return jnp.concatenate(
        [
            qpos2[0:3] - qpos[0:3],
            quat_to_rotvec(quat_mul(qinv, q2)),
            qpos2[7:] - qpos[7:],
        ]
    )


def retract(qpos, xi):
    """qpos + local tangent coordinate xi in R^18 (6 free + 12 joint)."""
    q = qpos[3:7]
    qnew = quat_mul(q, quat_from_rotvec(xi[3:6]))
    return jnp.concatenate([qpos[0:3] + xi[0:3], qnew, qpos[7:] + xi[6:18]])


# --------------------------------------------------------------------------
# model and one small step
# --------------------------------------------------------------------------
def build_model(path, timestep):
    """MJX model of the diagnostic collision variant at a chosen timestep."""
    import mujoco
    import mujoco.mjx as mjx

    mjm = mujoco.MjModel.from_binary_path(path)
    mjm.opt.timestep = timestep
    return mjx.put_model(mjm, impl="jax"), mjm


def make_step(model, art):
    """One PD-controlled physics advance of the model's configured timestep."""

    def step(qpos, qvel, u):
        target = u * art["scale"]["dof_pos_target"]
        tau = jnp.clip(
            art["p_gains"] * (target + art["default_dof"] - qpos[7:])
            - art["d_gains"] * qvel[6:],
            -art["tau_lim"],
            art["tau_lim"],
        )
        import mujoco.mjx as mjx

        data = mjx.make_data(model).replace(
            qpos=qpos,
            qvel=qvel,
            qfrc_applied=jnp.zeros(model.nv, jnp.float64).at[6:].set(tau),
        )
        out = mjx.step(model, data)
        return out.qpos, out.qvel

    return step


def phase_rate(freq):
    """Q2: phase += 2*pi*dt*freq/decimation per substep, wrapped to [0, 2pi)."""
    return 2.0 * jnp.pi * freq


def wrap_phase(phi):
    return jnp.mod(phi, 2.0 * jnp.pi)
