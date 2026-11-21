"""How large are the corrections that actually help, in units of the policy's
own log-std (``actor_std``)?  Measured for the two headline settings over the
whole 105-state bank; writes results/sigma_dist.json."""
import json

import jax
import jax.numpy as jnp
import numpy as np
import optax

import q2cbf as C
import uncon as U
import states as S

MODEL = "artifacts/model_env0_diag_nocylbox.mjb"
ART = C.load_weights("artifacts", "artifacts/q/manifest.json")
THETA = float(np.median(S.REF["q_value"]))
SIGMA = np.asarray(ART["actor_std"])


def run(kind, m, k, lr=0.3):
    model, _ = C.build_model(MODEL, 0.02)
    obj = U.Objective(ART, model, THETA, 1.0, m, m, 0.1)
    tx = U.make_tx(kind, lr)

    def decide(x):
        a0 = C.policy(ART, U.obs_of(x, ART))

        def body(a, _):
            _, g = U.value_and_jacfwd(lambda aa: obj.loss(x, aa, a0), a)
            st = tx.init(a)
            upd, st = tx.update(g, st, a)
            return optax.apply_updates(a, upd), None

        a_out, _ = jax.lax.scan(body, a0, None, length=k)
        return a0, a_out

    f = jax.jit(decide)
    bank, _cat = S.bank(ART)
    rows = {}
    for name, x in bank.items():
        a0, a1 = f(x)
        d = np.asarray(a1 - a0)
        rows[name] = {
            "rms": float(np.sqrt(np.mean((d / SIGMA) ** 2))),
            "max": float(np.max(np.abs(d / SIGMA))),
            "norm2": float(np.sum(d ** 2)),
            "dabsmax": float(np.max(np.abs(d))),
        }
    return rows


out = {}
for tag, (kind, m, k) in {
    "adam_m100_k4": ("adam", 100.0, 4),
    "adam_m100_k2": ("adam", 100.0, 2),
    "sgd_m10_k4": ("sgd", 10.0, 4),
}.items():
    rows = run(kind, m, k)
    rms = np.array([r["rms"] for r in rows.values()])
    mx = np.array([r["max"] for r in rows.values()])
    out[tag] = {
        "rms_p50": float(np.median(rms)),
        "rms_p90": float(np.quantile(rms, 0.9)),
        "rms_max": float(rms.max()),
        "max_p50": float(np.median(mx)),
        "max_max": float(mx.max()),
        "frac_rms_gt_1": float((rms > 1).mean()),
        "frac_rms_gt_2": float((rms > 2).mean()),
        "frac_max_gt_3": float((mx > 3).mean()),
        "rows": rows,
    }
    print(tag, {k: (round(v, 3) if isinstance(v, float) else None) for k, v in out[tag].items()})

json.dump({"theta": THETA, "sigma": SIGMA.tolist(), "settings": out},
          open("results/sigma_dist.json", "w"), indent=1)
print("WROTE results/sigma_dist.json")
