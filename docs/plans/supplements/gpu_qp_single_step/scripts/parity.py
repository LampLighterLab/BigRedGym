"""Parity gate: JAX barrier model vs the recorded Q2/Torch reference rollout.

Gates (all on the diagnostic MJX model, float64):
  1. free-joint velocity convention: qvel vs local-coordinate state difference
  2. 48-D observation parity
  3. policy-mean action parity vs recorded actions
  4. Q parity vs recorded Q values (with obs normalisation)
  5. one-step physics parity (qpos/qvel/torque) over the 100-step rollout
  6. end-to-end h(F(x_t, a_t)) vs recorded h(x_{t+1})
  7. probe states (standing / 1.0 rad target / 10 rad target)
"""

import json

import jax
import jax.numpy as jnp
import numpy as np

import q2cbf as C

ART = C.load_weights("artifacts", "artifacts/q/manifest.json")
REF = np.load("artifacts/torch_ref.npz")
MODEL = "artifacts/model_env0_diag_nocylbox.mjb"


def arr(x):
    return jnp.asarray(x, jnp.float64)


out = {}

qpos, qvel = arr(REF["qpos_pre"]), arr(REF["qvel_pre"])
obs_ref, act_ref, q_ref = arr(REF["obs"]), arr(REF["action"]), arr(REF["q_value"])
tgt_ref = arr(REF["target_pre"])
phase, freq = arr(REF["phase"][:, 0]), arr(REF["phase"][:, 1])
cmd = arr(np.tile([1.0, 0.0, 0.0], (len(qpos), 1)))

# --- 0. recorded frame semantics -----------------------------------------
out["target_pre_eq_action_x_scale"] = float(
    np.max(
        np.abs(
            REF["target_pre"]
            - REF["action"]
            * np.asarray(
                C.load_weights("artifacts", "artifacts/q/manifest.json")["scale"][
                    "dof_pos_target"
                ]
            )
        )
    )
)
out["p_gain_spread"] = float(np.max(np.ptp(REF["p_gains"], axis=0)))
out["d_gain_spread"] = float(np.max(np.ptp(REF["d_gains"], axis=0)))

# --- 1. free-joint velocity convention -----------------------------------
dt = C.CTRL_DT
dxi = jax.vmap(C.local_step)(qpos[:-1], qpos[1:]) / dt
dv = (qvel[1:] - qvel[:-1]) / dt
# position: world-frame translation; rotation: body-frame angular velocity
out["qvel_lin_vs_dp_world"] = float(
    np.max(np.abs(dxi[:, 0:3] - 0.5 * (qvel[:-1, 0:3] + qvel[1:, 0:3])))
)
out["qvel_ang_vs_dtheta_body"] = float(
    np.max(np.abs(dxi[:, 3:6] - 0.5 * (qvel[:-1, 3:6] + qvel[1:, 3:6])))
)
# counter-hypothesis: rotation difference in world frame
q0, q1 = qpos[:-1, 3:7], qpos[1:, 3:7]


def world_rotvec(a, b):
    ainv = jnp.concatenate([a[:, 0:1], -a[:, 1:]], axis=1)
    return jax.vmap(lambda x, y: C.quat_to_rotvec(C.quat_mul(x, y)))(b, ainv) / dt


out["qvel_ang_vs_dtheta_world"] = float(
    np.max(
        np.abs(world_rotvec(q0, q1)[:, 0:3] - 0.5 * (qvel[:-1, 3:6] + qvel[1:, 3:6]))
    )
)
out["qvel_ang_vs_dtheta_body_jointrate"] = float(
    np.max(np.abs(dxi[:, 6:] - 0.5 * (qvel[:-1, 6:] + qvel[1:, 6:])))
)

# --- 2. observation parity ------------------------------------------------
obs_jax = jax.vmap(lambda a, b, c, d, e, f, g: C.obs_from(a, b, c, d, e, f, ART))(
    qpos, qvel, tgt_ref / ART["scale"]["dof_pos_target"], cmd, phase, freq, cmd
)
out["obs_max_abs"] = float(np.max(np.abs(obs_jax - obs_ref)))

# --- 3. policy parity -----------------------------------------------------
act_jax = jax.vmap(lambda o: C.policy(ART, o))(obs_ref)
out["policy_vs_recorded_action"] = float(np.max(np.abs(act_jax - act_ref)))
out["policy_vs_recorded_action_note"] = "recorded actions are deterministic means"

# --- 4. Q parity ----------------------------------------------------------
q_jax = jax.vmap(lambda o, a: C.q_value(ART, o, a))(obs_ref, act_ref)
out["q_max_abs"] = float(np.max(np.abs(q_jax - q_ref)))

# --- 5. one-step physics parity ------------------------------------------
step = C.make_step(C.build_model(MODEL, dt)[0], ART)
qpos1, qvel1 = jax.vmap(step)(qpos, qvel, act_ref)
out["step_qpos_max_abs"] = float(np.max(np.abs(qpos1 - arr(REF["qpos_post"]))))
out["step_qvel_max_abs"] = float(np.max(np.abs(qvel1 - arr(REF["qvel_post"]))))

# --- 6. end-to-end barrier parity ----------------------------------------
# successor obs uses a_t in the previous-target channel and the advanced phase.
phi1 = jnp.mod(phase + 2.0 * jnp.pi * dt * freq, 2.0 * jnp.pi)


def h_of(obs):
    return C.q_value(ART, obs, C.policy(ART, obs))


h_next_pred = jax.vmap(h_of)(
    jax.vmap(lambda a, b, c, d, e, f, g: C.obs_from(a, b, c, d, e, f, ART))(
        qpos1, qvel1, act_ref, cmd, phi1, freq, cmd
    )
)
out["h_next_vs_recorded_next_q"] = float(np.max(np.abs(h_next_pred[:-1] - (q_ref[1:]))))
out["h_recorded_range"] = [float(q_ref.min()), float(q_ref.max())]

# --- 7. probe states ------------------------------------------------------
probes = {}
for name in ["stand", "sat1", "satfull"]:
    qp, qv = arr(REF[f"{name}_qpos"]), arr(REF[f"{name}_qvel"])
    ob = arr(REF[f"{name}_obs"])
    # phase / frequency / command are not stored for the probes; recover them
    # from the observation channels themselves (the policy/Q gates below then
    # use the recorded observation and do not depend on this reconstruction).
    phi_p = jnp.arctan2(ob[45], ob[46])
    freq_p = ob[47]
    cmd_p = ob[6:9] * ART["scale"]["commands"]
    ac = arr(REF[f"{name}_action"])
    qq = float(REF[f"{name}_q"])
    up = ob[33:45]
    probes[name] = {
        "obs_max_abs": float(
            np.max(np.abs(C.obs_from(qp, qv, up, cmd_p, phi_p, freq_p, ART) - ob))
        ),
        "policy_max_abs": float(np.max(np.abs(C.policy(ART, ob) - ac))),
        "q_abs": abs(float(C.q_value(ART, ob, ac)) - qq),
        "cmd": np.asarray(cmd_p).tolist(),
        "phase": float(phi_p),
        "freq": float(freq_p),
    }
out["probes"] = probes

print(json.dumps(out, indent=2))
json.dump(out, open("results/parity.json", "w"), indent=2)
