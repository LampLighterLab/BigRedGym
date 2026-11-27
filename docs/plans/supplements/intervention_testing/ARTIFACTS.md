# Retained local artifacts — 2026-11-21

Artifacts are ignored, not committed. Source scripts/reports remain versioned.
Experiment payloads now live under each owning supplement's `artifacts/`:
`intervention_testing`, `replay_relabel_q`, `full_gpu_mppi`, `gpu_qp`,
`gpu_qp_single_step`, `gpu_unconstrained`, and `mjx-jax`.

The ignored `artifacts/retention-20261121/path-map.json` maps original temporary
roots to product-relative destinations. `sha256-manifest.json` inventories
retained files, sizes and hashes. Payloads include original raw transition logs,
initial states, provenance, summaries, verification, datasets, local wheels,
source snapshots and profiler traces. No raw measurement deletion was performed.

Copies were created with same-filesystem hardlinks and verified by hashes;
removing a temporary source name does not remove the BRG payload. Treat raw
artifacts as immutable: in-place modification affects remaining hardlinked
temporary aliases too. Artifact snapshots of source are historical, not the
current executable scripts. Original provenance and historical reports retain
their old paths; use the relocation inventory rather than editing raw evidence.

## Recent studies

`retained_paths.py` resolves historical inputs through the inventory, preferring
BRG even if the old temporary path still exists. Nominal/friction/weight runners
and all three contact-result verifiers use it. Missing inventoried files fail
explicitly. The path map is product-relative so a complete artifact tree can
be relocated with the checkout.

From the product root, verify without reading source temporary copies:

```bash
uv run --project environments/simulation --frozen python \
  docs/plans/supplements/intervention_testing/verify_nominal_cbf.py \
  docs/plans/supplements/intervention_testing/artifacts/nominal-cbf-seed23-20261121-r2
uv run --project environments/simulation --frozen python \
  docs/plans/supplements/intervention_testing/verify_friction_cbf.py \
  docs/plans/supplements/intervention_testing/artifacts/friction-cbf-seed37-20261121
```

For reruns use the versioned script with the original arguments; input arguments
of the updated runners accept old paths and resolve retained data. Set output
to a new ignored artifact directory. Shared current inputs:

- Policy: `artifacts/shared/policy616/model_616.pt`.
- Q: `artifacts/contact_q_smoke/contact_q/data/100pct/`.
- Seed23 reference: `artifacts/contact-four-way-seed23-20261120/`.

These paths are relative to this supplement. Training logs/checkpoints already
under product `logs/` were not removed. Other historical studies can depend on
additional checkpoints in those logs; do not delete them based on this cleanup.

## Historical investigation environments

Pinned installed-package inventories, pyvenv metadata, direct source references,
integrity/rebuild results and generated requirements are retained in
`artifacts/cleanup-review-20261121/`. Original installation records are retained
beside each investigation payload. A small external local MPPI wheel is retained
under `artifacts/pmpi-check/`. To rebuild use the matching Python minor version,
the saved pinned requirements, and replace their historical wheel path with
that retained wheel. `uv pip sync --offline --python <new-env>/bin/python
<requirements>` passed for12distinct environments. Two further envs were
byte-identical duplicates. Core imports passed, not complete historical runs.
Existing uv cache is a recovery dependency; it is not approved for removal.

SB3's CPU Torch wheel could not rebuild offline: `/tmp/opencode/sb3venv` remains
protected. Current product and simulation `.venv` remain protected too.

## Scope limits

Do not interpret this retention as approval to clear all `/tmp`. Unrelated
OpenCode/terminal projects, ambiguous scratch files, SB3 and other users' files
are not certified disposable. Only mapped Q2 payloads have retained copies;
remaining source aliases can be considered for later removal after checking
usage and coverage. The cleanup approval covers old environments, not arbitrary
source aliases or training data. GPU reproduction is not bitwise replay.

Update: the user subsequently approved removal of inventoried temporary aliases.
6298source names and937empty directories were removed after inode checks; all
retained BRG payloads remain. Both recent result verifiers pass with the old
temporary aliases absent. Unmapped scratch and other projects remain untouched.
