# Artifact retention and temporary environment cleanup

Historical execution record, folded on 2026-11-27. Status statements below
describe their time of writing. See the
[completed plan](../../artifact_retention_cleanup_plan.md) for final status.

Status: **VERIFIED; AWAITING REVIEW — 2026-11-21**

User approved removing checked old environments, requires relevant experiment
and investigation evidence retained in BRG ignored docs artifacts, and requests
BRG tests afterward. No raw experiment result deletion authorized at this step.
Current product baseline clean, HEAD6e9df95. Separate workspace repo unchanged.

## Exec — 2026-11-21 — phase edit (V1..V3)

- V1: map Q2 temporary inputs/results to supplement owners; preserve snapshots,
  logs, raw transition data, manifests, source/requirements, local wheel and
  shared inputs under ignored artifacts next to reports. Inventory hashes and
  relocation map; preserve original provenance. Do not migrate unrelated projects.
- V2: verify byte hashes/coverage and references; remove only14checked original
  envs plus audit rebuild envs after repeating process checks. Preserve SB3 env
  (rebuild unresolved), active BRG envs, caches, training logs, .git. No claim that
  all /tmp is disposable: unrelated projects and unresolved dependencies remain.
- V3: default portable pytest plus intervention colocated tests, GPU coexistence
  and focused real prediction/export tests. Record results and disk before/after.
  No commit without approval. Stop on unresolved dependency or active usage.

### Verification result — V1 retention

Command: inventory-driven hardlink retention and SHA256 re-read of all payloads;
`git check-ignore --stdin`; updated nominal/friction verifiers against BRG
retained paths, plus `pytest .../test_retained_paths.py -q` and scoped Ruff.
Expectation: relevant mapped Q2 evidence safely retained, no tracked payloads,
old input references resolved inside product, missing retained inputs fail.
Actual:6299files (~12.79GiB apparent payload) retained under owning supplements;
all hashes pass and all ignored. Shared policy616/contactQ/source snapshot
dependencies resolve in BRG. Both full result reconstructions pass;2resolver
tests pass, scoped Ruff and whitespace pass. No raw result removal.
Log/inventory: ignored `intervention_testing/artifacts/retention-20261121/` and
`artifacts/cleanup-review-20261121/`. Original provenance preserved.
Result: PASS for inventoried Q2 paths, not blanket clearance of unrelated /tmp.

### Verification result — V2 environment removal

Command: hash/identity-gated `remove_checked_envs.py` in cleanup review.
Expectation: remove only14approved originals and13audit rebuild environments,
preserve current envs/SB3/data/cache/Git, measure actual disk gain.
Actual:27listed paths removed; no visible process candidate hits.625process
permission denials mean not all system processes could be inspected, as disclosed
before approval. All6299retained hashes pass immediately before removal.
Free bytes before1932197036032,after1967290028032:35092992000bytes(32.68GiB)
gain; includes concurrent filesystem activity. No missing dependencies observed
in retained-input checks. `/tmp/opencode` now14,831,824,896allocated bytes
(13.81GiB when independently measured; overlaps hardlinked retained artifacts).
Log: retained `artifacts/cleanup-review-20261121/removal-result.json`.
Result: PASS. Temporary source aliases for payloads remain, now redundant;
unrelated projects and unrebuildable SB3 are not approved for blanket deletion.

### Verification result — V3 post-removal BRG tests

Commands (product root, prefix `uv run --project environments/simulation --frozen`):

- `python -m pytest -q`:343passed,104deselected,12.66s.
- `python -m pytest learning/intervention tests/unit_tests/test_intervention_evaluation.py -q`:
  33passed,1deselected,4.53s.
- `XLA_PYTHON_CLIENT_PREALLOCATE=false ... python environments/simulation/check_gpu.py`:
  PASS same-process Torch/JAX/Warp/MJX/Optax/MPPI imports and GPU numerical handoff
  on RTX5090 with current simulation interpreter. Not a transfer/latency profile.
- `XLA_PYTHON_CLIENT_PREALLOCATE=false ... python -m pytest
  tests/unit_tests/test_intervention_prediction.py
  tests/unit_tests/test_mujoco_prediction_export.py -q -m 'not vsim and not unitree'`:
  9passed,216.73s; real GPU prediction/export tests executed, not skipped.

Expectation: current portable/intervention/runtime GPU paths unaffected by old
environment removal. Actual: all four commands exit0; no failures.
Logs: ignored `intervention_testing/artifacts/cleanup-review-20261121/post-cleanup-tests/`
(`portable.log`, `intervention.log`, `gpu-coexistence.log`, `prediction-gpu.log`).
Resolver2tests and both retained-result reconstructions passed separately (V1).
Result: PASS within these gates; not new policy-quality, hardware or VSim evidence.
No commit, further removals or archival performed without user confirmation.

### Verification result — approved temporary alias removal

User subsequently authorized removing temporary hardlink aliases, explicitly
excluding other projects. Compared each source/destination inode before unlink:
6298manifest-listed `/tmp/opencode` names removed;937empty parent directories
removed. The policy source under product logs was deliberately preserved.
All6298BRG destinations still exist; no visible open-file hits,623process
permission denials. No arbitrary recursive directory deletion or SB3 removal.
`/tmp/opencode` now about1.1GiB, mainly SB3 and unmapped/unrelated scratch.
Actual free-space change about3.75MiB: payload blocks remain held by BRG.

Commands: updated nominal/friction verifiers with historical `/tmp` input names,
then resolver pytest. Expectation: use only retained BRG evidence with temporary
aliases absent. Actual: both full verifiers PASS;2resolver tests PASS.
Log: retained `artifacts/retention-20261121/tmp-alias-removal.json` plus
`post-cleanup-tests/{nominal,friction}-after-alias-removal.log`.
Result: PASS. Other projects, current envs, SB3, caches, training logs/Git untouched.
