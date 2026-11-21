"""Collate the measured JSONs into the markdown tables used in REPORT.md."""

# ruff: noqa: E501  (markdown rows are intentionally single lines)

import json


def load(p):
    return json.load(open(p))


print("## parity\n")
p = load("results/parity.json")
for k in [
    "obs_max_abs",
    "policy_vs_recorded_action",
    "q_max_abs",
    "step_qpos_max_abs",
    "step_qvel_max_abs",
    "h_next_vs_recorded_next_q",
]:
    print(f"| {k} | {p[k]:.3g} |")
print(
    "| probes obs/policy/Q |",
    {
        n: (
            f"{v['obs_max_abs']:.2g}",
            f"{v['policy_max_abs']:.2g}",
            f"{v['q_abs']:.2g}",
        )
        for n, v in p["probes"].items()
    },
    "|",
)

print("\n## delta sweep\n")
d = load("results/derivatives.json")
print(
    "| delta | state | rate0 [Q/s] | \\|r\\| | \\|B_pos\\| | \\|B_vel\\| | FD err 1e-4 | FD err 1e-2 | v rel err @0.2 | h err @0.2 |"
)
print("|---|---|---|---|---|---|---|---|---|---|")
for dl in d["delta"]:
    for n, r in d["states"][str(dl)].items():
        print(
            f"| {dl} | {n} | {r['rate0']:+.2f} | {r['row_norm']:.2f} | {r['jac_pos_block']:.3f} | "
            f"{r['jac_vel_block']:.1f} | {r['jac_fd_err']['0.0001']:.2g} | {r['jac_fd_err']['0.01']:.2g} | "
            f"{r['v_rel_err_by_pert']['0.2']:.2g} | {r['h_small_err_by_pert']['0.2']:+.3g} |"
        )

print("\n## breakpoints\n")
b = load("results/breakpoints.json")
for dl in b:
    if dl == "c":
        continue
    for n, r in b[dl].items():
        br = [
            (j, v["break_minus"], v["break_plus"], round(v["max_rate_err_in_range"], 3))
            for j, v in r["per_component"].items()
            if v["break_minus"] is not None or v["break_plus"] is not None
        ]
        print(f"| {dl} | {n} | {r['row_norm']:.2f} | {br} |")

print("\n## probe summaries\n")
print(
    "| file | n_acc | accepted | fallback | outside box | box clip | cbf extra | full exp | nominal | set kept | nominal | acc-but-true-fail |"
)
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for f in [
    "probes_d0.02_box2",
    "probes_d0.002_box2",
    "probes_d0.004",
    "probes_d0.02_box5",
    "probes_d0.02_trust0.25",
    "probes_d0.002_kappa",
]:
    try:
        res = load(f"results/{f}.json")["results"]
    except FileNotFoundError:
        continue
    for k, v in res.items():
        s = v["summary"]
        print(
            f"| {f} k={k} | {s['n_accepted']} | {s['accepted_frac']:.3f} | {s['fallback_count']} | "
            f"{s['nominal_outside_box_frac']:.3f} | {s['mean_box_clip_change']:.3f} | {s['mean_cbf_extra_change']:.3f} | "
            f"{s['full_cond_exp_frac']:.3f} | {s['full_cond_exp_nominal_frac']:.3f} | "
            f"{s['set_membership_kept_frac']:.3f} | {s['set_membership_kept_nominal_frac']:.3f} | "
            f"{s['accepted_local_pass_true_fail']} |"
        )

print("\n## per-state detail (delta=0.02, box +-2, kappa=10)\n")
r = load("results/probes_d0.02_box2.json")["results"]["10.0"]["rows"]
print(
    "| state | h0 | rate0 | \\|r\\| | a move | box clip | cbf extra | lin res | true small rate res | h1 | h1 nom | full exp res | in set after | accepted |"
)
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for n in [
    "t0",
    "t1",
    "t4",
    "t6",
    "t10",
    "t28",
    "t39",
    "t76",
    "stand",
    "sat1",
    "satfull",
]:
    x = r[n]
    print(
        f"| {n} | {x['h0']:+.3f} | {x['rate0']:+.2f} | {x['row_norm']:.2f} | {x['action_change_max']:.3f} | "
        f"{x['box_clip_change']:.3f} | {x['cbf_extra_change']:.3f} | {x['lin_res']:+.2g} | {x['rate_true_residual']:+.3f} | "
        f"{x['h1']:+.3f} | {x['h1_nominal']:+.3f} | {x['full_cond_exp']:+.3f} | {x['in_set_after']} | {x['accepted']} |"
    )

print("\n## latency\n")
for f in ["latency_d0.002", "latency_d0.02"]:
    lat = load(f"results/{f}.json")
    print(
        f,
        {
            k: round(lat[k], 3)
            for k in ["p50_ms", "p95_ms", "max_ms", "mean_ms", "frac_over_50ms"]
        },
        "n",
        lat["n_decisions"],
        "stages",
        {k: round(v, 2) for k, v in lat["stages_p50_ms"].items()},
        "p95 stages",
        {k: round(v, 2) for k, v in lat["stages_p95_ms"].items()},
    )

print("\n## closed loop\n")
print(
    "| file | episode | steps | term | h start | h end | q mean | q min | height mean | intervened | dA mean | dA max | accepted | lat p50 |"
)
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for f in ["closed_loop_d0.02", "closed_loop_d0.002", "closed_loop_d0.02_box5"]:
    d = load(f"results/{f}.json")
    for k, v in d["episodes"].items():
        print(
            f"| {f} | {k} | {v['steps']} | {v['terminated']} | {v['h_start']:+.3f} | {v['h_end']:+.3f} | "
            f"{v['q_mean']:+.3f} | {v['q_min']:+.3f} | {v['height_mean']:.4f} | {v['intervened_frac']:.2f} | "
            f"{v['action_change_mean']:.3f} | {v['action_change_max']:.3f} | {v['accepted_frac']:.2f} | "
            f"{v['latency_p50'] if v['latency_p50'] is None else round(v['latency_p50'], 2)} |"
        )

print("\n## synthetic\n")
s = load("results/synthetic.json")
print(
    {
        k: s[k]
        for k in [
            "retract_roundtrip_max_abs",
            "toy_gradient_max_abs",
            "row_vs_analytic",
            "rate0_vs_analytic",
        ]
    }
)
for k, v in s["qp_cases"].items():
    print(k, {kk: vv for kk, vv in v.items() if kk not in ("solver", "reference", "a")})
print(s["acceptance"])
