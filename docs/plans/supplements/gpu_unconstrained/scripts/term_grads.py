"""Both derivative paths are live, and the objective gradient composes them.

For a handful of real states:

  * ``db/da``  (direct critic path, Q(s,a))
  * ``dh/da``  (successor path, Q(s_next, pi(s_next)), which itself contains the
                policy Jacobian at the successor observation)
  * ``dL/da`` from forward mode, compared with the analytic composition
        dL/da = (a - a0) - m_b sigmoid(-b/tau) db/da
                         - m_c sigmoid(-c/tau) (dh/da - (1-beta) db/da)
  * the relative size of the two penalty contributions, to show that neither
    path is dead and that the reported gradient is not dominated by one of them
    by construction.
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
    obj = U.Objective(art, model, theta, beta=1.0, m_b=100.0, m_c=100.0, tau=0.1)
    states, cat = ST.bank(art)

    def b_of(x, a):
        return C.q_value(art, U.obs_of(x, art, a), a) - obj.theta

    def h_of(x, a):
        o = obj.successor_obs(x, a)
        return C.q_value(art, o, C.policy(art, o))

    jb = jax.jit(jax.jacfwd(b_of, argnums=1))
    jh = jax.jit(jax.jacfwd(h_of, argnums=1))
    jL = jax.jit(lambda x, a, a0: U.value_and_jacfwd(
        lambda aa: obj.loss(x, aa, a0), a)[1])

    rows = {}
    for n in ("t0", "t10", "t40", "t77", "stand", "sat1", "satfull", "flight"):
        if n not in states:
            continue
        x = states[n]
        a0 = C.policy(art, U.obs_of(x, art))
        b = float(b_of(x, a0))
        h = float(h_of(x, a0))
        c = h - (1.0 - obj.beta) * b
        db = np.asarray(jb(x, a0))
        dh = np.asarray(jh(x, a0))
        dL = np.asarray(jL(x, a0, a0))
        sb = float(jax.nn.sigmoid(-b / obj.tau))
        sc = float(jax.nn.sigmoid(-c / obj.tau))
        comp = -obj.m_b * sb * db - obj.m_c * sc * (dh - (1 - obj.beta) * db)
        dbn = np.linalg.norm(db, axis=0)
        dhn = np.linalg.norm(dh, axis=0)
        rows[n] = {
            "category": cat[n],
            "b": b,
            "c": c,
            "sigmoid_b": sb,
            "sigmoid_c": sc,
            "db_col_norms": dbn.tolist(),
            "dh_col_norms": dhn.tolist(),
            "db_col_spread": float(dbn.max() / max(dbn.min(), 1e-12)),
            "dh_col_spread": float(dhn.max() / max(dhn.min(), 1e-12)),
            "db_norm": float(np.linalg.norm(db)),
            "dh_norm": float(np.linalg.norm(dh)),
            "penalty_b_norm": float(obj.m_b * sb * np.linalg.norm(db)),
            "penalty_c_norm": float(obj.m_c * sc
                                    * np.linalg.norm(dh - (1 - obj.beta) * db)),
            "dL_norm": float(np.linalg.norm(dL)),
            "composition_max_abs_err": float(np.max(np.abs(dL - comp))),
            "composition_rel_err": float(
                np.linalg.norm(dL - comp) / max(np.linalg.norm(comp), 1e-12)
            ),
            "dL_max_abs": float(np.max(np.abs(dL))),
        }
    out = {"theta": theta, "settings": obj.__dict__ if False else {
        "theta": theta, "beta": obj.beta, "m_b": 100.0, "m_c": 100.0,
                    "tau": obj.tau},
        "rows": rows}
    json.dump(out, open("results/term_grads.json", "w"), indent=1)
    for n, r in rows.items():
        print(
            f"{n:8s} b={r['b']:+.3f} c={r['c']:+.3f} "
            f"|db|={r['db_norm']:.3f} |dh|={r['dh_norm']:.3f} "
            f"|Pb|={r['penalty_b_norm']:.2f} |Pc|={r['penalty_c_norm']:.2f} "
            f"|dL|={r['dL_norm']:.2f} relerr={r['composition_rel_err']:.1e} "
            f"spread_db={r['db_col_spread']:.1f} spread_dh={r['dh_col_spread']:.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
