# Merge main deployment updates into the jump branch

Status: Edit — verification passed; merge commit approved — 2026-12-02

## Approved scope

Merge local `main` (`0314392`) into `bh574/final/dev/jump` (`6f70489`),
preserving jump work and incoming deployment behavior. User approved local main
after fresh upstream fetch confirmed it contains upstream/main (`50b6c61`).
Origin fetch failed with SSH public-key authentication; origin freshness is
not established. No hardware commands, training, push or automatic commit.

## Baseline

Product tree clean; current branch has one unpushed commit relative to its
configured offline_RL upstream. Main/current divergence is 3 incoming versus
16 branch-only commits. CORL is aligned at
`02c9aa6ffbbf75229b9272d677b23684efd39da3`. Separate `.opencode` dirt is outside
this integration and must remain untouched.

## Execution and verification

1. Merge `main` with `--no-commit --no-ff`; inspect/resolve conflicts without
   discarding either task or deployment contracts.
2. Review shared saved-config changes, deployment export/loading and tests.
3. V1: focused deployment, saved-config and jump tests; regression fixes only.
4. V2: complete default unit and colocated suites; real jump Warp smoke;
   package build; full lint and scoped style checks. Distinguish inherited
   lint errors and optional hardware/SDK skips from integration regressions.
5. Record actual results and concise journal entry. Ask before merge commit;
   stage only integration changes. Do not archive without task completion approval.

## Exec — 2026-12-02 — phase edit (V1, V2)

User approved local-main source and noncommitting merge plus verification.
No phase change or hardware deployment is implied.

### Merge result

`git merge --no-commit --no-ff main` merged all 28 incoming paths without
conflicts. MERGE_HEAD remains local main; no merge commit created. Incoming
code includes deployment bundles/export/wireless launcher and the additive
`original_task_from_run` snapshot API. Existing config-only loader behavior
retains its default manifest requirements.

### Verification result — V1

Command (product root, OMP/MKL1): `uv run --frozen python -m pytest
tests/unit_tests/test_deploy_optional_sdk.py tests/unit_tests/test_go2_deploy_obs.py
tests/unit_tests/test_original_cfg.py tests/unit_tests/test_go2jump*.py -q`.
Expectation: offline deployment observations/imports and jump/snapshot contracts
remain compatible. Actual: **1495 passed, 1 deselected — PASS**.
Log: `/tmp/opencode/jump-exec-20261128/main-merge-focused.log`.
This does not establish physical robot safety or SDK/onboard functionality.

### Verification result — V2

Commands from product root with frozen uv and OMP/MKL1:
`python -m pytest -q`: **1826 passed, 105 deselected**;
`python -m pytest gym learning -q`: **52 passed, 9 skipped, 1 deselected**;
`python -m pytest tests/unit_tests/test_go2jump_warp.py -q -m warp`:
**1 passed**. `uv build --wheel`: PASS.
Logs: `/tmp/opencode/jump-exec-20261128/main-merge-{unit,colocated,warp,build}.log`.
Full `ruff check . --output-format json` exits1: the same64 known errors in
untouched GPU study supplement scripts, no deployment/jump errors.
Log: `main-merge-ruff.json` in that evidence directory. Global lint is not clean.
No hardware/SDK/network deployment or new training was performed.

### Review and user decision

No direct regression found in existing jump config-only loading; incoming
snapshot-task loader is additive. Review flagged a deployment export limitation:
equal observation width does not establish matching observation order, scales
or posture between saved training and current CustomConfig. This was a source
review finding, not a demonstrated hardware failure. User explicitly declined
deployment code changes; preserve incoming code exactly and record this risk.
`git diff main -- go2_deploy scripts/export_go2_policy.py
scripts/deploy_go2_remote.py gym/utils/original_cfg.py` is empty.

User subsequently approved the merge commit. Commit only28 incoming paths plus
this integration plan and journal entry; no push, archive or hardware action.
Origin SSH authentication remains unavailable; source is local main0314392,
which includes freshly fetched upstream/main50b6c61, not a freshly fetched origin.
