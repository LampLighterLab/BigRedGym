"""Per-state descriptors of the probe bank: contacts, saturation, residuals.

Saved once and merged into the report tables so that every probe row can be
labelled by contact activity and torque saturation.

Contact activity is the number of contact points with negative distance in the
diagnostic MJX model after one full step from the nominal action.  It is a
model quantity, not a measured force, and the diagnostic model omits the 64
cylinder-box self-collision pairs that MJX cannot build.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np

import q2cbf as C
import states as ST
import uncon as U

MODEL = "artifacts/model_env0_diag_nocylbox.mjb"


def main():
    art = C.load_weights("artifacts", "artifacts/q/manifest.json")
    theta = float(np.quantile(ST.REF["q_value"], 0.5))
    model, _ = C.build_model(MODEL, C.CTRL_DT)
    obj = U.Objective(art, model, theta, 1.0, 10.0, 10.0, 0.1)
    states, cat = ST.bank(art)
    ncon = jax.jit(lambda x, u: ST.contact_count(model, art, x, u)[0])
    minz = jax.jit(lambda x, u: ST.contact_count(model, art, x, u)[1].min())
    out = {"theta": theta, "states": {}}
    for name, x in states.items():
        a0 = C.policy(art, U.obs_of(x, art))
        t = obj.terms(x, a0)
        out["states"][name] = {
            "category": cat[name],
            "ncon": int(ncon(x, a0)),
            "min_contact_dist": float(minz(x, a0)),
            "b0": float(t["b"]),
            "c0": float(t["c"]),
            "h_next": float(t["h_next"]),
            "sat0": float(U.saturating_fraction(art, x, a0)),
            "height": float(x.qpos[2]),
            "vz": float(x.qvel[2]),
            "a0_max": float(jnp.max(jnp.abs(a0))),
        }
    rows = out["states"]
    cat_counts = {}
    for r in rows.values():
        cat_counts[r["category"]] = cat_counts.get(r["category"], 0) + 1
    out["category_counts"] = cat_counts
    out["ncon_counts"] = {
        str(k): sum(1 for r in rows.values() if r["ncon"] == k)
        for k in sorted({r["ncon"] for r in rows.values()})
    }
    out["n_in_set"] = sum(1 for r in rows.values() if r["b0"] >= 0 and r["c0"] >= 0)
    out["n_out_of_set"] = len(rows) - out["n_in_set"]
    out["n_saturated"] = sum(1 for r in rows.values() if r["sat0"] > 0.0)
    print(json.dumps({k: v for k, v in out.items() if k != "states"}, indent=1))
    json.dump(out, open("results/bank_meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
