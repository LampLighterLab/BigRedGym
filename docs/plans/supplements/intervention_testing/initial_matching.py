"""Study matching: exact configuration/randomization, bounded numeric differences."""

import json
from pathlib import Path


def match_initial_records(a, b, *, allow_legacy=False):
    paths = [Path(r["_directory"]) for r in (a, b)]
    provenance = [json.loads((p / "provenance.json").read_text()) for p in paths]
    arguments = [
        {k: v for k, v in p["arguments"].items() if k not in ("method", "output")}
        for p in provenance
    ]
    if arguments[0] != arguments[1]:
        raise ValueError("unmatched run arguments")
    for field in ("policy_sha256", "policy_binding", "q_binding", "q", "revision"):
        if provenance[0][field] != provenance[1][field]:
            raise ValueError(f"unmatched provenance: {field}")
    saved = [p / "initial-state.pt" for p in paths]
    if not all(p.exists() for p in saved):
        if not allow_legacy:
            raise ValueError("initial arrays absent; explicit legacy approval required")
        return {
            "status": "provenance_match_only",
            "limitation": "Approved seed-17 height pilots lack initial arrays; "
            "the separate initialization probe does not certify those runs.",
        }
    if a["initial_config_sha256"] != b["initial_config_sha256"]:
        raise ValueError("unmatched environment configuration")
    import torch

    left, right = [torch.load(p, map_location="cpu", weights_only=True) for p in saved]
    if left.keys() != right.keys():
        raise ValueError("different initialization inventories")
    tolerances = {
        "integration/qpos": (1e-6, 0.0),
        "integration/qvel": (1e-5, 0.0),
        "integration/qacc_warmstart": (1e-3, 0.0),
        "parameters/body_subtreemass": (1e-4, 1e-5),
        "parameters/body_invweight0": (1e-4, 1e-5),
        "parameters/dof_invweight0": (1e-4, 1e-5),
    }
    differences = {}
    for key, x in left.items():
        y = right[key]
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(f"initial field contract differs: {key}")
        if torch.equal(x, y):
            continue
        if key not in tolerances:
            raise ValueError(f"randomized/task field not exact: {key}")
        atol, rtol = tolerances[key]
        torch.testing.assert_close(x, y, atol=atol, rtol=rtol, equal_nan=False)
        differences[key] = {
            "max_abs": float((x - y).abs().max()),
            "atol": atol,
            "rtol": rtol,
        }
    return {"status": "numerical_match", "differences": differences}
