"""Frame and convention diagnostics: action/target alignment, free-joint
velocity frame, and phase/command channels of the probe rows."""

import json

import jax.numpy as jnp
import numpy as np

import q2cbf as C

ART = C.load_weights("artifacts", "artifacts/q/manifest.json")
REF = np.load("artifacts/torch_ref.npz")
out = {}

sc = np.asarray(ART["scale"]["dof_pos_target"])
# target_pre[t] is the target at the *start* of step t, i.e. action[t-1]*scale
out["target_pre_0_abs"] = float(np.max(np.abs(REF["target_pre"][0])))
out["target_pre_shift_vs_action"] = float(
    np.max(np.abs(REF["target_pre"][1:] - REF["action"][:-1] * sc))
)
out["target_pre_same_index_vs_action"] = float(
    np.max(np.abs(REF["target_pre"] - REF["action"] * sc))
)

# free-joint velocity frame: tiny-step state difference vs analytic qvel
model, mjm = C.build_model("artifacts/model_env0_diag_nocylbox.mjb", 1e-4)
step = C.make_step(model, ART)
rows = {}


def frac_contact(t):
    return int(REF["ncon_post"][t])


for t in [0, 1, 3, 10, 28, 99]:
    qpos = jnp.asarray(REF["qpos_pre"][t], jnp.float64)
    qvel = jnp.asarray(REF["qvel_pre"][t], jnp.float64)
    u = jnp.asarray(REF["action"][t], jnp.float64)
    q1, v1 = step(qpos, qvel, u)
    xi = C.local_step(qpos, q1) / 1e-4
    vm = 0.5 * (qvel + v1)
    rows[t] = {
        "ncon_prev_post": frac_contact(max(t - 1, 0)),
        "dp_dt_minus_vlin": float(jnp.max(jnp.abs(xi[0:3] - vm[0:3]))),
        "dtheta_body_dt_minus_vang": float(jnp.max(jnp.abs(xi[3:6] - vm[3:6]))),
        "dq_dt_minus_vjoint": float(jnp.max(jnp.abs(xi[6:] - vm[6:]))),
        "vlin_norm": float(jnp.linalg.norm(vm[0:3])),
        "vang_norm": float(jnp.linalg.norm(vm[3:6])),
    }
out["free_joint_frame"] = rows

# world-frame counter-hypothesis on the rotation
worst = 0.0
for t in [0, 1, 3, 10, 28, 99]:
    qpos = jnp.asarray(REF["qpos_pre"][t], jnp.float64)
    qvel = jnp.asarray(REF["qvel_pre"][t], jnp.float64)
    u = jnp.asarray(REF["action"][t], jnp.float64)
    q1, v1 = step(qpos, qvel, u)
    a, b = qpos[3:7], q1[3:7]
    ainv = jnp.concatenate([a[0:1], -a[1:]]) / (a @ a)
    w = C.quat_to_rotvec(C.quat_mul(b, ainv)) / 1e-4
    vm = 0.5 * (qvel + v1)
    worst = max(worst, float(jnp.max(jnp.abs(w - vm[3:6]))))
out["dtheta_world_dt_minus_vang"] = worst

# probe rows: recover phase/command from the observation channels
sc_cmd = np.asarray(ART["scale"]["commands"])
probe = {}
for name in ["stand", "sat1", "satfull"]:
    ob = REF[f"{name}_obs"]
    probe[name] = {
        "cmd_obs": ob[3:6].tolist(),
        "cmd": (ob[3:6] * sc_cmd).tolist(),
        "phase_obs": ob[36:38].tolist(),
        "freq": float(ob[38]),
        "target_channel_absmax": float(np.max(np.abs(ob[24:36]))),
        "target_pre": REF[f"{name}_target"].tolist(),
        "obs_dof_pos_target_policy_units": ob[24:36].tolist(),
    }
out["probes"] = probe

print(json.dumps(out, indent=2))
json.dump(out, open("results/frames.json", "w"), indent=2)
