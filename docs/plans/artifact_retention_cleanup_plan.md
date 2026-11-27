# Artifact retention and temporary environment cleanup

Status: **COMPLETED AND ARCHIVED — 2026-11-27**

User accepted completion and authorized the BRG commit. Archived in place per
workspace rules; full evidence remains in the supplement.

## Outcome — 2026-11-21

- Retained 6,299 files (~12.79 GiB apparent payload) under ignored `artifacts/`
  directories beside the owning reports. Preserved raw results, replay inputs,
  snapshots, provenance, summaries, verification, installation inventories and
  local wheels; all retained-file hashes verified before removal.
- Added a product-relative relocation inventory and explicit historical-input
  resolution for recent study runners/verifiers. Missing retained inputs fail
  rather than silently falling back to temporary aliases.
- Removed 14 checked old Q2 environments and 13 audit rebuild environments;
  measured free-space increase **32.68 GiB**, including concurrent disk activity.
- Removed 6,298 verified temporary aliases and 937 empty directories after user
  approval. BRG payloads remained intact; temporary aliases shared hardlinks,
  so this second removal freed only ~3.75 MiB of metadata.
- No other project's artifacts, current BRG environments, training logs, caches
  or Git objects removed. SB3 remains protected because offline recreation of
  its CPU Torch dependency failed. Unmapped scratch is not certified disposable.

## Verification

Post-removal checks in the frozen simulation environment:

| Gate | Result |
|---|---|
| Portable pytest | 343 passed, 104 deselected |
| Intervention suite | 33 passed, 1 deselected |
| Real GPU prediction/export | 9 passed |
| GPU coexistence and numerical handoff | PASS on RTX 5090 |
| Relocation regression tests | 2 passed |
| Nominal/friction result reconstruction after alias removal | Both PASS |

Twelve distinct environments rebuilt offline with exact versions and successful
core imports; two more were byte-identical duplicates. Those checks did not
rerun historical experiments. Process checks found no visible candidate usage,
but some processes denied inspection; no system-wide visibility is claimed.

Exact commands, expectations, results and log paths are preserved in the
[execution history](supplements/intervention_testing/artifact_cleanup_history.md).
Raw logs/inventories remain ignored under the retention directories described
in the [artifact guide](supplements/intervention_testing/ARTIFACTS.md).

## Final handoff — 2026-11-27

Fold plan, preserve execution evidence, add journal line and commit only BRG
source/documentation changes. Artifacts stay untracked; no further deletion,
history rewrite, push or todo creation is included.
