# Proposal v13 simulation summary

Joint passes require sync and safety. DR cell intervals are 95% Wilson intervals.
Cutoffs are descriptive for the checkpoints evaluated. The proposal requires three independent training seeds.
Bootstrap intervals are conditional on these checkpoints and observed draws.
Same-seed batches of different sizes are counted once in each aggregate.
The timing difference is signed C minus B′+adv.

| Arm | Nominal core v1 | Nominal core v2 | DR core v1 | DR core v2 | DR core cells ≥60/36 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 21/36 | 30/36 | 70/198 | 84/198 | 0/36 |
| B0 | 0/72 | 0/72 | 0/180 | 0/180 | 0/36 |
| B0+adv | 9/72 | 11/72 | 17/180 | 25/180 | 0/36 |
| B′ | 21/36 | 29/36 | 126/198 | 167/198 | 0/36 |
| B′+adv | 23/36 | 29/36 | 1447/2178 | 1808/2178 | 36/36 |
| C | 23/36 | 30/36 | 1441/2178 | 1876/2178 | 36/36 |

## H1 at 4 cm

| Regime | Hz | Matched n | C pass | B′+adv pass | Timing difference (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| dr | 0.4 | 60 | 60 | 60 | -6.6 |
| dr | 0.5 | 60 | 60 | 60 | -2.2 |
| dr | 0.625 | 60 | 60 | 60 | +1.6 |
| dr | 0.75 | 63 | 63 | 63 | +3.3 |
| dr | 0.875 | 63 | 63 | 63 | +4.2 |
| dr | 1 | 63 | 63 | 63 | +4.4 |
| dr | 1.25 | 63 | 63 | 63 | +4.7 |
| dr | 1.5 | 63 | 63 | 63 | +3.9 |
| dr | 1.75 | 60 | 58 | 60 | +3.9 |
| dr | 2 | 63 | 63 | 63 | +3.5 |
| dr | 2.25 | 60 | 23 | 13 | +0.2 |
| dr | 2.5 | 60 | 0 | 0 | -5.4 |
| nominal | 0.4 | 1 | 1 | 1 | -4.1 |
| nominal | 0.5 | 1 | 1 | 1 | +2.5 |
| nominal | 0.625 | 1 | 1 | 1 | +4.7 |
| nominal | 0.75 | 1 | 1 | 1 | +4.7 |
| nominal | 0.875 | 1 | 1 | 1 | +4.4 |
| nominal | 1 | 1 | 1 | 1 | +4.3 |
| nominal | 1.25 | 1 | 1 | 1 | +3.9 |
| nominal | 1.5 | 1 | 1 | 1 | +3.1 |
| nominal | 1.75 | 1 | 1 | 1 | +2.7 |
| nominal | 2 | 1 | 1 | 1 | +1.8 |
| nominal | 2.25 | 1 | 0 | 0 | -0.2 |
| nominal | 2.5 | 1 | 0 | 0 | -4.8 |

## H2 cutoffs

| Grid | Arm | Regime | Amplitude (cm) | Cells | n/cell | Cutoff (Hz) | Next fail | κ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| core | A | nominal | 2 | 12/12 | 1–1 | 2 | 2.25 | 0.322 |
| core | A | nominal | 4 | 12/12 | 1–1 | 2.25 | 2.5 | 0.815 |
| core | A | nominal | 6 | 12/12 | 1–1 | 1.75 | 2 | 0.739 |
| core | A | dr | 2 | 12/12 | 5–5 | — | 0.4 | — |
| core | A | dr | 4 | 12/12 | 5–8 | — | 0.4 | — |
| core | A | dr | 6 | 12/12 | 5–5 | — | 0.4 | — |
| core | B0 | nominal | 2 | 12/12 | 2–2 | — | 0.4 | — |
| core | B0 | nominal | 4 | 12/12 | 2–2 | — | 0.4 | — |
| core | B0 | nominal | 6 | 12/12 | 2–2 | — | 0.4 | — |
| core | B0 | dr | 2 | 12/12 | 5–5 | — | 0.4 | — |
| core | B0 | dr | 4 | 12/12 | 5–5 | — | 0.4 | — |
| core | B0 | dr | 6 | 12/12 | 5–5 | — | 0.4 | — |
| core | B0+adv | nominal | 2 | 12/12 | 2–2 | 0.5 | 0.625 | 0.0201 |
| core | B0+adv | nominal | 4 | 12/12 | 2–2 | 0.4 | 0.5 | 0.0258 |
| core | B0+adv | nominal | 6 | 12/12 | 2–2 | — | 0.4 | — |
| core | B0+adv | dr | 2 | 12/12 | 5–5 | — | 0.4 | — |
| core | B0+adv | dr | 4 | 12/12 | 5–5 | — | 0.4 | — |
| core | B0+adv | dr | 6 | 12/12 | 5–5 | — | 0.4 | — |
| core | B′ | nominal | 2 | 12/12 | 1–1 | 2 | 2.25 | 0.322 |
| core | B′ | nominal | 4 | 12/12 | 1–1 | 2 | 2.25 | 0.644 |
| core | B′ | nominal | 6 | 12/12 | 1–1 | 1.75 | 2 | 0.739 |
| core | B′ | dr | 2 | 12/12 | 5–5 | 2 | 2.25 | 0.322 |
| core | B′ | dr | 4 | 12/12 | 5–8 | 2 | 2.25 | 0.644 |
| core | B′ | dr | 6 | 12/12 | 5–5 | 1.75 | 2 | 0.739 |
| core | B′+adv | nominal | 2 | 12/12 | 1–1 | 2 | 2.25 | 0.322 |
| core | B′+adv | nominal | 4 | 12/12 | 1–1 | 2 | 2.25 | 0.644 |
| core | B′+adv | nominal | 6 | 12/12 | 1–1 | 1.75 | 2 | 0.739 |
| core | B′+adv | dr | 2 | 12/12 | 60–60 | 2 | 2.25 | 0.322 |
| core | B′+adv | dr | 4 | 12/12 | 60–63 | 2 | 2.25 | 0.644 |
| core | B′+adv | dr | 6 | 12/12 | 60–60 | 1.5 | 1.75 | 0.543 |
| core | C | nominal | 2 | 12/12 | 1–1 | 2.25 | 2.5 | 0.407 |
| core | C | nominal | 4 | 12/12 | 1–1 | 2 | 2.25 | 0.644 |
| core | C | nominal | 6 | 12/12 | 1–1 | 1.75 | 2 | 0.739 |
| core | C | dr | 2 | 12/12 | 60–60 | 2.25 | 2.5 | 0.407 |
| core | C | dr | 4 | 12/12 | 60–63 | 2 | 2.25 | 0.644 |
| core | C | dr | 6 | 12/12 | 60–60 | 1.5 | 1.75 | 0.543 |
| extended | A | nominal | 2 | 35/35 | 1–1 | 2.2 | 2.25 | 0.39 |
| extended | A | nominal | 4 | 12/12 | 1–1 | 2.25 | 2.5 | 0.815 |
| extended | A | nominal | 6 | 12/12 | 1–1 | 1.75 | 2 | 0.739 |
| extended | A | dr | 2 | 35/35 | 5–5 | — | 0.4 | — |
| extended | A | dr | 4 | 12/12 | 5–8 | — | 0.4 | — |
| extended | A | dr | 6 | 12/12 | 5–5 | — | 0.4 | — |
| extended | B0 | nominal | 2 | 35/35 | 2–2 | — | 0.4 | — |
| extended | B0 | nominal | 4 | 12/12 | 2–2 | — | 0.4 | — |
| extended | B0 | nominal | 6 | 12/12 | 2–2 | — | 0.4 | — |
| extended | B0 | dr | 2 | 35/35 | 5–5 | — | 0.4 | — |
| extended | B0 | dr | 4 | 12/12 | 5–5 | — | 0.4 | — |
| extended | B0 | dr | 6 | 12/12 | 5–5 | — | 0.4 | — |
| extended | B0+adv | nominal | 2 | 35/35 | 2–2 | 0.5 | 0.625 | 0.0201 |
| extended | B0+adv | nominal | 4 | 12/12 | 2–2 | 0.4 | 0.5 | 0.0258 |
| extended | B0+adv | nominal | 6 | 12/12 | 2–2 | — | 0.4 | — |
| extended | B0+adv | dr | 2 | 35/35 | 5–5 | — | 0.4 | — |
| extended | B0+adv | dr | 4 | 12/12 | 5–5 | — | 0.4 | — |
| extended | B0+adv | dr | 6 | 12/12 | 5–5 | — | 0.4 | — |
| extended | B′ | nominal | 2 | 35/35 | 1–1 | 2.05 | 2.1 | 0.338 |
| extended | B′ | nominal | 4 | 12/12 | 1–1 | 2 | 2.25 | 0.644 |
| extended | B′ | nominal | 6 | 12/12 | 1–1 | 1.75 | 2 | 0.739 |
| extended | B′ | dr | 2 | 35/35 | 5–5 | 2 | 2.05 | 0.322 |
| extended | B′ | dr | 4 | 12/12 | 5–8 | 2 | 2.25 | 0.644 |
| extended | B′ | dr | 6 | 12/12 | 5–5 | 1.75 | 2 | 0.739 |
| extended | B′+adv | nominal | 2 | 35/35 | 1–1 | 2.05 | 2.1 | 0.338 |
| extended | B′+adv | nominal | 4 | 12/12 | 1–1 | 2 | 2.25 | 0.644 |
| extended | B′+adv | nominal | 6 | 12/12 | 1–1 | 1.75 | 2 | 0.739 |
| extended | B′+adv | dr | 2 | 35/35 | 5–60 | 2.1 | 2.15 | 0.355 |
| extended | B′+adv | dr | 4 | 12/12 | 60–63 | 2 | 2.25 | 0.644 |
| extended | B′+adv | dr | 6 | 12/12 | 60–60 | 1.5 | 1.75 | 0.543 |
| extended | C | nominal | 2 | 35/35 | 1–1 | 2.45 | 2.5 | 0.483 |
| extended | C | nominal | 4 | 12/12 | 1–1 | 2 | 2.25 | 0.644 |
| extended | C | nominal | 6 | 12/12 | 1–1 | 1.75 | 2 | 0.739 |
| extended | C | dr | 2 | 35/35 | 5–60 | 2.4 | 2.45 | 0.464 |
| extended | C | dr | 4 | 12/12 | 60–63 | 2 | 2.25 | 0.644 |
| extended | C | dr | 6 | 12/12 | 60–60 | 1.5 | 1.75 | 0.543 |

| Grid | Arm | Regime | Log–log slope | Grid sensitivity | Min n/cell |
| --- | --- | --- | ---: | ---: | ---: |
| core | A | nominal | -0.09 | -0.20 to +0.03 | 1 |
| core | B′ | dr | -0.11 | -0.22 to +0.02 | 5 |
| core | B′ | nominal | -0.11 | -0.22 to +0.02 | 1 |
| core | B′+adv | dr | -0.23 | -0.35 to -0.09 | 60 |
| core | B′+adv | nominal | -0.11 | -0.22 to +0.02 | 1 |
| core | C | dr | -0.35 | -0.45 to -0.20 | 60 |
| core | C | nominal | -0.22 | -0.32 to -0.10 | 1 |
| extended | A | nominal | -0.18 | -0.20 to -0.06 | 1 |
| extended | B′ | dr | -0.11 | -0.13 to +0.02 | 5 |
| extended | B′ | nominal | -0.13 | -0.16 to -0.01 | 1 |
| extended | B′+adv | dr | -0.28 | -0.30 to -0.14 | 5 |
| extended | B′+adv | nominal | -0.13 | -0.16 to -0.01 | 1 |
| extended | C | dr | -0.41 | -0.43 to -0.27 | 5 |
| extended | C | nominal | -0.30 | -0.32 to -0.18 | 1 |

## Perturbations

| Arm | Event | Conditions | n | Safe | Re-lock or settle | Both |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| A | down | DR, causal | 6 | 6 | 5 | 5 |
| A | down | nominal, causal | 1 | 1 | 1 | 1 |
| A | push | DR, causal | 8 | 6 | 8 | 6 |
| A | stop | DR, causal | 6 | 6 | 2 | 2 |
| A | up | DR, causal | 6 | 6 | 6 | 6 |
| A | up | nominal, causal | 1 | 1 | 1 | 1 |
| B0+adv | down | DR, causal | 6 | 2 | 6 | 2 |
| B0+adv | down | nominal, causal | 1 | 1 | 1 | 1 |
| B0+adv | down | DR, announced | 6 | 2 | 6 | 2 |
| B0+adv | down | nominal, announced | 1 | 1 | 1 | 1 |
| B0+adv | push | DR, causal | 8 | 3 | 8 | 3 |
| B0+adv | stop | DR, causal | 6 | 3 | 6 | 3 |
| B0+adv | up | DR, causal | 6 | 0 | 6 | 0 |
| B0+adv | up | nominal, causal | 1 | 0 | 1 | 0 |
| B0+adv | up | DR, announced | 6 | 0 | 6 | 0 |
| B0+adv | up | nominal, announced | 1 | 0 | 1 | 0 |
| B0 | down | DR, causal | 6 | 3 | 0 | 0 |
| B0 | down | nominal, causal | 1 | 1 | 0 | 0 |
| B0 | push | DR, causal | 8 | 2 | 0 | 0 |
| B0 | stop | DR, causal | 6 | 3 | 6 | 3 |
| B0 | up | DR, causal | 6 | 0 | 0 | 0 |
| B0 | up | nominal, causal | 1 | 0 | 0 | 0 |
| B′+adv | down | DR, causal | 6 | 6 | 6 | 6 |
| B′+adv | down | nominal, causal | 1 | 1 | 1 | 1 |
| B′+adv | down | DR, announced | 6 | 6 | 6 | 6 |
| B′+adv | down | nominal, announced | 1 | 1 | 1 | 1 |
| B′+adv | push | DR, causal | 8 | 8 | 8 | 8 |
| B′+adv | stop | DR, causal | 6 | 6 | 6 | 6 |
| B′+adv | up | DR, causal | 6 | 6 | 6 | 6 |
| B′+adv | up | nominal, causal | 1 | 1 | 1 | 1 |
| B′+adv | up | DR, announced | 6 | 6 | 6 | 6 |
| B′+adv | up | nominal, announced | 1 | 1 | 1 | 1 |
| B′ | down | DR, causal | 6 | 6 | 6 | 6 |
| B′ | down | nominal, causal | 1 | 1 | 1 | 1 |
| B′ | push | DR, causal | 8 | 8 | 8 | 8 |
| B′ | stop | DR, causal | 6 | 6 | 6 | 6 |
| B′ | up | DR, causal | 6 | 6 | 6 | 6 |
| B′ | up | nominal, causal | 1 | 1 | 1 | 1 |
| C | down | DR, causal | 6 | 6 | 6 | 6 |
| C | down | nominal, causal | 1 | 1 | 1 | 1 |
| C | push | DR, causal | 8 | 8 | 8 | 8 |
| C | stop | DR, causal | 6 | 6 | 6 | 6 |
| C | up | DR, causal | 6 | 6 | 6 | 6 |
| C | up | nominal, causal | 1 | 1 | 1 | 1 |
