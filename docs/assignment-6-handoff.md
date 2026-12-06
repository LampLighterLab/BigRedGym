# Assignment 6 and hardware testing handoff

**Team** Zoey Mo (zm73, GitHub `CMDHL`) and Huaijin Hu (hh833, GitHub
`HuaijinPeter`). Professor Heim approved the switch from walk-to-crouch
transitions to beat-synchronized squatting on a standing Go2.

## Submission and contribution history

- [Assignment 6 Draft PR #40](https://github.com/LampLighterLab/BigRedGym/pull/40)
  is open against `LampLighterLab/BigRedGym:main`. Its head is
  `CMDHL:assignment-6-rhythm-squat` because the public team repository is
  standalone. The submission branch uses the original team commits and
  ships policy C. Both policies were originally part of #40.
- [Original PR #23](https://github.com/LampLighterLab/BigRedGym/pull/23) was
  the walk-to-crouch draft. The
  [comment on #23](https://github.com/LampLighterLab/BigRedGym/pull/23#issuecomment-7387515694)
  and the
  [comment on #40](https://github.com/LampLighterLab/BigRedGym/pull/40#issuecomment-7387516491)
  document the approved topic change and link to each other’s PRs.
- The public [team repository](https://github.com/HuaijinPeter/BigRedGym)
  holds the [full project history](https://github.com/HuaijinPeter/BigRedGym/commits/dev/),
  including [Huaijin’s PPO and music-following commits](https://github.com/HuaijinPeter/BigRedGym/commits/feature/rhythm-squat/)
  and [Zoey’s IK/PD baseline and evaluation commits](https://github.com/HuaijinPeter/BigRedGym/commits/feature/ikpd-baseline/).
- [Team main](https://github.com/HuaijinPeter/BigRedGym/tree/main) is the
  default branch for the rhythm-squat project.
  [Team dev](https://github.com/HuaijinPeter/BigRedGym/tree/dev) is the branch
  linked in the course materials and hardware booking notes. The earlier
  walk-to-crouch snapshot is on
  [archive/walk-to-crouch](https://github.com/HuaijinPeter/BigRedGym/tree/archive/walk-to-crouch)
  at `5dca96b`.

## Deliverables and hardware readiness

- [Proposal v13 PDF](rhythm_squatting_proposal_v13.pdf) and
  [proposal source](rhythm_squatting_proposal_v13.md).
- [Simulation assessment](results/go2rhythm/README.md) and
  [stance-v6 release](https://github.com/HuaijinPeter/BigRedGym/releases/tag/go2rhythm-stance_v6)
  with the checkpoints and simulation recording.
- [Group deployment script](../go2_deploy/custom_implementation/zm73_hh833.py)
  and [hardware notes](go2rhythm-hardware.md). Both released checkpoints
  exported to TorchScript and matched MuJoCo observations, actor outputs,
  and joint targets at 50 Hz in the offline validation.
- [EdStem submission copy](assignment-6-rhythm-draft.md) with the verified
  Draft PR URL and recording link.

C and B′+adv passed 60/60 joint synchronization and safety trials per
simulation readiness cell at 0.75, 1.0 and 1.25 Hz and at 2 and 3 cm, with
one training seed per policy. This session focuses on H4 after the staff-led
initial checks. Start with C and repeat with B′+adv under the same music
conditions. See the [H4 runbook](go2rhythm-hardware.md#h4-in-upson-522) and
[music-v6 results](results/go2rhythm/music-v6/summary.md).

## Remaining course steps

1. Post or update the [EdStem project discussion](https://edstem.org/us/courses/103446/discussion)
   with the proposal, simulation recording, readiness findings, and
   [Draft PR #40](https://github.com/LampLighterLab/BigRedGym/pull/40).
   These materials are required by
   [Assignment 6](https://github.com/LampLighterLab/MAE5110CodeAssignments/blob/main/assignments/assignment_6.md).
2. Notify course staff for the hardware dry run. Book at least 72 hours
   ahead and supply both names and NetIDs, the
   [dev branch URL](https://github.com/HuaijinPeter/BigRedGym/tree/dev),
   and the [checkpoint and implementation notes](go2rhythm-hardware.md).
   The group-named script uses the
   [current CustomConfig template](https://github.com/LampLighterLab/BigRedGym/blob/go2-wireless-deployment/go2_deploy/custom_implementation/go2trot_base.py).

## Publication review

The pre-publication scan found no credential signatures in the branch and
tag history, release archives, and Actions logs reviewed. Older commits
and three checkpoint archives contain local machine paths. Zoey prepared
local ZIP replacements with those paths removed and checkpoint bytes
preserved. Huaijin can review the replacements for the existing releases.
