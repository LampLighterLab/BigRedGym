# Assignment 6 resubmission copy

## Draft PR title

MAE 5110 rhythm-synchronized Go2 squatting

## Published Draft PR body

Professor Heim approved our change from walk-to-crouch transitions to
rhythm-synchronized squatting in place. We are Zoey Mo (zm73) and Huaijin Hu
(hh833). Our original walk-to-crouch submission is
[LampLighterLab/BigRedGym#23](https://github.com/LampLighterLab/BigRedGym/pull/23).

We test whether phase and tempo conditioning increase the highest synchronized
squat frequency compared with a calibrated time-advanced height command. We
also measure how that ceiling changes at 2, 4 and 6 cm amplitude. The core
simulation assessment scores height gain, squat-bottom timing relative to
beats, phase lock and physical limits under matched dynamics draws. Our
hardware assessment starts with a supervised suspended test and measures
timing, height gain, tilt, motor temperature, contact and interventions.

For the available stance-v6 checkpoints, C and B′+adv both reached a 2.0 Hz
cutoff at 4 cm in randomized simulation, with 2.25 Hz failing for both. At
2 cm in the extended grid the descriptive cutoffs were 2.40 Hz for C and
2.10 Hz for B′+adv. Each policy used one training seed. Both passed 60/60
joint synchronization and safety trials per readiness cell at 0.75, 1.0 and
1.25 Hz and at 2 and 3 cm. Those screens use simulation. Jetson, DDS and
physical Go2 validation remain pending.

- [Proposal v13 PDF](https://github.com/HuaijinPeter/BigRedGym/blob/dev/docs/rhythm_squatting_proposal_v13.pdf)
- [Simulation findings](https://github.com/HuaijinPeter/BigRedGym/blob/dev/docs/results/go2rhythm/proposal-v13/summary.md)
- [Hardware deployment and checkpoint instructions](https://github.com/HuaijinPeter/BigRedGym/blob/dev/docs/go2rhythm-hardware.md)
- [Phase-conditioned simulation recording](https://github.com/HuaijinPeter/BigRedGym/releases/download/go2rhythm-stance_v6/go2rhythm_stance_v6_C_metronome_sim.mp4)

## Team repository and contribution history

The public [HuaijinPeter/BigRedGym team repository](https://github.com/HuaijinPeter/BigRedGym) holds our original development work. This draft uses a single snapshot from Zoey’s course fork so GitHub can target the upstream course repository. The team repo preserves the [full rhythm project commit history](https://github.com/HuaijinPeter/BigRedGym/commits/dev/), including [Huaijin’s PPO and music-following work](https://github.com/HuaijinPeter/BigRedGym/commits/feature/rhythm-squat/) and [Zoey’s baseline and evaluation work](https://github.com/HuaijinPeter/BigRedGym/commits/feature/ikpd-baseline/).

## Published comment on original PR #23

Professor Heim approved our switch from walk-to-crouch transitions to rhythm-synchronized squatting on a standing Go2. Please use [the revised Assignment 6 draft](https://github.com/LampLighterLab/BigRedGym/pull/40) for the current proposal, simulation results, and deployment notes.

## EdStem update

**Rhythm-synchronized squatting on a standing Go2**

Zoey Mo (zm73) and Huaijin Hu (hh833)

Professor Heim approved our change from walk-to-crouch transitions. We now
compare a phase-conditioned PPO controller, a reactive PPO height tracker
with calibrated command advance, and an IK/PD simulation baseline. We
measure the highest reliable squat frequency at each amplitude using
height gain, timing error relative to the beat, phase lock and safety.

At 4 cm, the available C and B′+adv checkpoints both pass the randomized
simulation cutoff through 2.0 Hz. At 2 cm, the extended simulation grid
gives descriptive cutoffs of 2.40 Hz for C and 2.10 Hz for B′+adv. The
readiness grid at 0.75, 1.0 and 1.25 Hz and amplitudes of 2 and 3 cm passed
60/60 joint synchronization and safety trials per cell for both PPO
controllers. We have one training seed per policy. The fixed-tempo
deployment is prepared for staff review. We are requesting feedback on
the deployment match and approval for a supervised suspended trial.

[Proposal v13](https://github.com/HuaijinPeter/BigRedGym/blob/dev/docs/rhythm_squatting_proposal_v13.pdf) ·
[Simulation assessment and readiness evidence](https://github.com/HuaijinPeter/BigRedGym/blob/dev/docs/results/go2rhythm/proposal-v13/summary.md) ·
[Assignment 6 Draft PR](https://github.com/LampLighterLab/BigRedGym/pull/40)

Attach the [simulation screen recording](https://github.com/HuaijinPeter/BigRedGym/releases/download/go2rhythm-stance_v6/go2rhythm_stance_v6_C_metronome_sim.mp4)
and paste the [v13 proposal text](rhythm_squatting_proposal_v13.md) into the
EdStem post. Mark hardware measurements pending and ask course staff to review.
