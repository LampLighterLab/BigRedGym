"""Artifact parity gates for this experiment.

Reference side: the recorded 100-step rollout of the same policy in the same Go2
task, produced by Torch on the real MuJoCo Warp backend (``torch_ref.npz``).
Test side: the JAX reconstruction used by the objective.

  1. observation reconstruction      obs_from(qpos,qvel,u_prev,...) vs recorded
  2. policy agreement                JAX pi(obs) vs recorded Torch action
  3. Q agreement                     JAX Q(obs, action) vs recorded Torch Q
  4. action units                    recorded action * scale == stored target
  5. one full step                   MJX step vs recorded post-step qpos/qvel
  6. successor observation           obs_from(post step, a[t], phase + 1 step)
  7. end-to-end successor value      Q(s_next, pi(s_next)) vs recorded Q[t+1]
"""

import json

import jax.numpy as jnp
import numpy as np

import q2cbf as C
import uncon as U
import states as ST

ART = C.load_weights("artifacts", "artifacts/q/manifest.json")
MODEL = "artifacts/model_env0_diag_nocylbox.mjb"


def main():
    ref = ST.REF
    n = ref["action"].shape[0]
    step = C.make_step(C.build_model(MODEL, C.CTRL_DT)[0], ART)

    obs_err, pol_err, q_err, succ_err, h_err = [], [], [], [], []
    qpos_err, qvel_err = [], []
    for t in range(n):
        x = ST.from_rollout(t)
        o = U.obs_of(x, ART)
        obs_err.append(float(np.max(np.abs(np.asarray(o) - ref["obs"][t]))))
        a = C.policy(ART, o)
        pol_err.append(float(np.max(np.abs(np.asarray(a) - ref["action"][t]))))
        q_err.append(
            float(abs(float(C.q_value(ART, o, jnp.asarray(ref["action"][t])))
                      - ref["q_value"][t]))
        )
        q1, v1 = step(x.qpos, x.qvel, a)
        qpos_err.append(
            float(np.max(np.abs(np.asarray(q1) - ref["qpos_post"][t])))
        )
        qvel_err.append(
            float(np.max(np.abs(np.asarray(v1) - ref["qvel_post"][t])))
        )
        phi1 = float(np.mod(float(x.phi) + 2 * np.pi * C.CTRL_DT * float(x.freq),
                            2 * np.pi))
        o2 = C.obs_from(
            jnp.asarray(ref["qpos_post"][t]),
            jnp.asarray(ref["qvel_post"][t]),
            jnp.asarray(ref["action"][t]),
            x.cmd,
            jnp.asarray(phi1, jnp.float64),
            x.freq,
            ART,
        )
        if t + 1 < n:
            succ_err.append(
                float(np.max(np.abs(np.asarray(o2) - ref["obs"][t + 1])))
            )
            h_err.append(
                float(abs(float(C.q_value(ART, o2, C.policy(ART, o2)))
                          - ref["q_value"][t + 1]))
            )

    scale = np.asarray(ART["scale"]["dof_pos_target"])
    out = {
        "n_states": n,
        "obs_max_abs": max(obs_err),
        "policy_max_abs": max(pol_err),
        "q_max_abs": max(q_err),
        # the recorded target channel holds the *previous* target: it is 0 at
        # reset and satisfies target_pre[t] == action[t-1] * scale
        "action_unit_shift_max_abs": float(
            np.max(np.abs(ref["action"][:-1] * scale - ref["target_pre"][1:]))
        ),
        "action_unit_same_step_max_abs": float(
            np.max(np.abs(ref["action"] * scale - ref["target_pre"]))
        ),
        "qpos_one_step_max_abs": max(qpos_err),
        "qvel_one_step_max_abs": max(qvel_err),
        "successor_obs_max_abs": max(succ_err),
        "successor_h_max_abs": max(h_err),
        "ncon_post_range": [int(ref["ncon_post"].min()),
                            int(ref["ncon_post"].max())],
        "ncon_changes": int(np.sum(np.diff(ref["ncon_post"]) != 0)),
    }
    json.dump(out, open("results/parity.json", "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
