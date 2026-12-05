# Left-hind loading during Go2Rhythm squats

In the 0.875 Hz, 4 cm comparison, the frozen Go2Height policy repeatedly
unloaded both hind feet. Adding 131 ms of command advance preserved this
behavior. The newer stance policies B′, B′+adv and C kept all four feet above
5 N throughout the scored portion of the same nominal comparison. B′ and
B′+adv carried more load on the left hind than on any other foot. C
distributed the load more evenly in this comparison.

![Vertical GRF time histories for four controllers at 0.875 Hz and 4 cm](video_cell_grf.png)

## Representative video condition

The values use the v2 steady scoring window, nominal dynamics, seed 123,
and B0 gait start phase 0. Each force share is a foot's summed positive
vertical force divided by the four-foot total over that window. A loaded
sample has world vertical force strictly above 5 N. Time and forces were
sampled at 50 Hz. RL denotes the robot's left hind foot.

| Controller | Front left share | Front right share | Left hind share | Right hind share | Left hind loaded | Longest left hind unload | All four loaded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 24.0% | 24.0% | 26.0% | 26.0% | 100% | 0 s | 100% |
| B0 | 29.5% | 28.4% | 20.5% | 21.6% | 70.0% | 0.26 s | 26.4% |
| B0+adv | 29.4% | 28.5% | 20.5% | 21.6% | 68.9% | 0.26 s | 27.2% |
| B′ | 26.8% | 21.9% | 30.7% | 20.7% | 100% | 0 s | 100% |
| B′+adv | 26.8% | 21.9% | 30.7% | 20.7% | 100% | 0 s | 100% |
| C | 27.1% | 26.0% | 24.7% | 22.2% | 100% | 0 s | 100% |

For B0 and B0+adv the left hind averaged 32.4 and 32.5 N, respectively.
The right hind was above 5 N for 58.8% and 59.3% of the window. The
retained 2 Hz gait clock is consistent with the alternating load pattern
in both versions of the legacy controller.

Repeating the 0.875 Hz, 4 cm case with both nominal B0 gait start phases
gave left-hind loaded fractions of 69.5–70.0% for B0 and 67.5–68.9%
for B0+adv. Across five randomized trials per legacy controller at that
condition, the left-hind loaded fraction was 56.5–74.3% for B0 and
55.7–74.0% for B0+adv. Both unloaded the left hind for up to 0.30 s.

## New stance checkpoints

At 0.875 Hz and 1.0 Hz at 4 cm, all four feet exceeded 5 N at every
scored sample across the five randomized draws per frequency for each
of B′, B′+adv and C. The same held at 0.75, 1.0 and 1.25 Hz at 3 cm
across the ten randomized draws per frequency for each stance policy.

At 4 cm and 2.25 Hz, all 60 randomized trials per primary policy
passed synchronization. The four-foot load dropped below 0.30 body
weights in 37 C trials and 47 B′+adv trials.

| 4 cm condition | Controller | Left hind above 5 N at every scored sample | Longest left-hind unload |
| --- | --- | ---: | ---: |
| 2.25 Hz, randomized | C | 60/60 | 0 s |
| 2.25 Hz, randomized | B′+adv | 59/60 | 0.02 s |
| 2.5 Hz, randomized | C | 53/60 | 0.04 s |
| 2.5 Hz, randomized | B′+adv | 1/60 | 0.12 s |

At 2.25 Hz, 37 C and 46 B′+adv trials crossed the total-load floor
while the left hind stayed above 5 N. All trials for both controllers
crossed the floor at 2.5 Hz. The 4 cm C panel also had a 1.75 Hz
outlier with a 0.14 s left-hind unloading interval and a separate
terminated trial. These results describe simulation at the current
checkpoints, each from one training seed.

## Method and evidence

Historical traces stored normalized total vertical force and the count of
feet above 5 N. Named foot forces required rerunning selected batches with the
same checkpoints, references, evaluation seeds and realized dynamics. The
new archives carry the world XYZ contact force in Newtons for each named
foot and the trial-specific body weight. Each analysis validates the sum
and loaded-foot count against the evaluator's aggregate channels. The
replay checks compare the new and original height, force, contact counts
and other recorded channels.

The follow-up replays 44 batches containing 1,219 rollouts. Total vertical
load matched the old traces exactly except for the nominal 2.25 Hz IK/PD
video trace, where the maximum difference was 0.0000032 body weights.
Loaded-foot counts and termination flags matched throughout.

The [cell table](grf_cells.csv) keeps the larger batch when two batch
sizes share a seed and cell. The full trial table preserves both batches.
The 5 N cutoff describes individual foot loading. The v2 safety gate uses
the minimum four-foot vertical force with a floor of 0.30 body weights.

The [private results release](https://github.com/HuaijinPeter/BigRedGym/releases/tag/go2rhythm-results-v13)
contains the full trial table, raw traces, replay checks, and the instrumented
0.875 Hz video. The four-policy video displays each foot's vertical force as
the height trace and metronome play.

The earlier feasibility probe's standalone `out.json` was absent from this
checkout. Its published [feasibility report](../../../rhythm_synchronized_motion_feasibility.md)
retains the tables and probe code.
