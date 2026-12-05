# Go2Rhythm simulation results

- [Proposal v13 analysis](proposal-v13/summary.md) and its [summary tables](proposal-v13/)
- [Per-foot GRF follow-up](grf-followup/summary.md)
- [Music following with the v6 policies](music-v6/summary.md), including the hardware command path in simulation
- [Earlier v6 metronome recording metrics](previous-v6/)
- [Evaluation handoff](../../ikpd-baseline-handoff.md)
- [Private results release](https://github.com/HuaijinPeter/BigRedGym/releases/tag/go2rhythm-results-v13)

## Shared archive

Extract the `logs/` entries in the release ZIPs from the repository root to
recreate the recorded paths. Each ZIP includes a `SHA256SUMS.txt` manifest
for its files.

| Asset | Contents |
| --- | --- |
| `v13-analysis.zip` | Full per-trial and per-cell CSVs and the five analysis figures. The report and compact CSVs are in [proposal-v13](proposal-v13/). |
| `v13-nominal.zip` | Nominal traces, paired v1/v2 JSON scores, B0 calibration, and the pose traces used in fixed-tempo videos. |
| `v13-randomized-C.zip`, `v13-randomized-reactive-advanced.zip`, `v13-randomized-comparators.zip` | Randomized traces and paired scores. The last ZIP covers A, B0, B0+adv and B′. |
| `v13-perturbations.zip` | Event traces and both sets of reports, including pose traces for two comparisons. |
| `v6-matched-and-ikpd.zip` | Prior v6 matched reports consumed by the v13 analyzer, matched comparison results, and earlier IK/PD diagnostic reports. |
| `v13-comparison-videos.zip` | Five synchronized comparison videos and their source manifests. |
| `grf-followup.zip` | Rollout XYZ forces, weights, v2 scores, replay checks, the full trial table, and the GRF video manifest. The cell table and plot are in [grf-followup](grf-followup/). |
| `fixed_0.875Hz_4cm_per_foot_grf.mp4` | Four-policy comparison with per-foot vertical forces. |

The checkpoints, saved configs, training metrics and released source
evaluations remain available in their original [Go2Height release](https://github.com/HuaijinPeter/BigRedGym/releases/tag/go2height-height_v1)
and [stance v6 release](https://github.com/HuaijinPeter/BigRedGym/releases/tag/go2rhythm-stance_v6).
The latter also hosts the original C metronome and music demos. Go2Trot
data and its checkpoint belong to the separate [Go2Trot release](https://github.com/HuaijinPeter/BigRedGym/releases/tag/go2trot-trot_v1).

## Archive each experiment

1. Write evaluation traces, score JSON, and analysis output under a named
   campaign in `logs/go2rhythm_eval/`. Keep source/config revision, checkpoint
   hash, evaluation seeds and conditions with the evidence. Keep video source
   manifests with the media under `logs/go2rhythm_media/`.
   For runs with per-foot GRF, use
   `python -m scripts.go2rhythm.analyze_grf --data CAMPAIGN --out CAMPAIGN/analysis`
   on the evaluator's fixed-tempo `run_proposal` trace filenames.
2. Put the analysis report and compact CSVs and figures worth reviewing on
   GitHub in `docs/results/go2rhythm/<campaign>/`. The repository enforces
   100 KiB per added or changed file. A PNG in this results directory can be
   tracked directly.
3. Package shareable traces, full-size figures, larger tables and useful
   media as private Release assets. List the paths explicitly, one per line
   relative to the repository root, then run the command below. Review the
   member list for previously released files and scratch output. Verify the
   uploaded sizes and SHA-256 values against the local bundles.
4. Add the branch and Release results to the handoff in the same update.
   Record a repository-relative path and the reason for any research artifact
   retained locally. Push the results index and evidence to the private fork.

```bash
uv run --frozen python -m scripts.go2rhythm.archive_results \
  --file-list artifacts/campaign.files.txt --out artifacts/campaign.zip
```

## Local copies and exclusions

| Location | Reason |
| --- | --- |
| `logs/go2rhythm_eval/proposal_v13/superseded_unmatched/` | An unmatched B0+adv batch was replaced before analysis. |
| `logs/go2rhythm_eval/proposal_v13/verify/` | Rescore copies used to test the CLI. Published scores come from the campaign's canonical pairs. |
| `logs/go2rhythm_eval/stance_v6_release/`, `logs/go2height_eval/Oct16_18-01-11_height_v1/`, and the PPO run folders under `logs/go2height/`, `logs/go2rhythm/` and `logs/go2rhythm_reactive/` | Existing Release downloads and extracted payloads, including checkpoints and training snapshots. |
| `logs/go2rhythm_media/release_C_metronome.mp4` | Local copy of the C metronome video on the stance v6 Release. |
| `logs/go2rhythm_media/go2rhythm_stance_v6_*.mp4`, `logs/go2rhythm_eval/ik-pd/video/stance_squat_ik_pd_baseline_sim.mp4` | Earlier individual takes. The v13 stacks and instrumented side-by-side are the reference versions for this handoff. |
| `logs/go2rhythm_media/proposal_v13/*.png`, `logs/go2rhythm_media/ikpd_verified_frames.png`, `tmp/video_demo/` | Generated frame checks and contact sheets from the recordings. |
| `logs/go2rhythm_eval/**/*.log`, `MUJOCO_LOG.TXT` | Simulator and process console logs. Trial data and scores are in NPZ and JSON. |
| `logs/go2rhythm_eval/grf_followup/replay_inputs.py` | Local batch launcher. The inputs and outcomes are in the replay checks and trace metadata. |
| `artifacts/go2rhythm-results-v13/` | Local staging copies and bundle member lists for the private release. |
