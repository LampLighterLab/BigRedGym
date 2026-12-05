# Go2Rhythm tools

The Unitree Go2 squats in place with all four feet planted, tracking a periodic base-height
reference whose bottoms land on the beats: h_ref(t) = c − A·cos φ(t), with φ = 0 at each beat.
Two PPO policies share the task, reward and critic, and differ only in what the actor sees:

| Policy | Task | Actor observes |
|---|---|---|
| C | `go2rhythm` | proprioception + beat phase (sin φ, cos φ), squat frequency, amplitude, center offset |
| B′ | `go2rhythm_reactive` | proprioception + the current height-target offset only |

B′ runs with a constant time advance, calibrated once (B′+adv). The rule-based IK/PD baseline
(A) uses the same reference. Code: `gym/envs/go2/go2rhythm.py`, `go2rhythm_config.py` and
`scripts/evaluate_go2rhythm.py`.

## Where to find what

| Topic | Document |
|---|---|
| Hypotheses, grids, readiness gates, hardware stages H0–H4 | [proposal v13](../../docs/rhythm_squatting_proposal_v13.md) |
| Evaluation of all arms: v13 campaign, matched comparisons, timing protocols | [evaluation handoff](../../docs/ikpd-baseline-handoff.md), [results index](../../docs/results/go2rhythm/README.md) |
| Music following and the hardware command path in simulation | [music results](../../docs/results/go2rhythm/music-v6/summary.md) |
| Export, deployment, first hardware profile, music demo (H4) | [hardware notes](../../docs/go2rhythm-hardware.md) |
| Branches, ownership, archiving rules | [AGENTS.md](../../AGENTS.md), [results workflow](../../docs/results/go2rhythm/README.md) |

## Policies and checkpoints

Release `go2rhythm-stance_v6` holds both checkpoints with their saved configs. Unzip it at
the repository root and the `logs/` paths line up:

| Policy | Run | Checkpoint |
|---|---|---|
| C v6 | `logs/go2rhythm/Nov23_15-32-46_stance_v6` | `model_1000.pt` |
| B′ v6 | `logs/go2rhythm_reactive/Nov23_15-52-59_stance_v6` | `model_1000.pt`, run with a 13 ms advance |

Both were trained from commit c7667aa: 1000 iterations, 4096 envs, seed 42, 50 Hz control and
PD gains 20/0.5. Changes since stance_v3 that matter for any baseline:

- **Nominal posture.** The feet sit under the thigh joints at the 0.27 m squat center: thigh
  0.9494 rad and calf −1.8988 rad on every leg. The robot spawns standing at 0.275 m.
  - The old Go2Trot posture kept every foot 9 cm behind its thigh joint. The COM then sat
    8.5 cm ahead of the support center.
  - The rear feet unloaded near squat tops, and every earlier policy slid its front feet
    forward to compensate.
- **Rewards.**
  - `base_height_tracking_scale` is 0.03 m.
  - `foot_placement` has a linear tail.
  - `orientation` uses `orientation_scale = 0.12`.
- **Older runs.** `evaluate_go2rhythm.py` loads each run's saved config but the current env
  class, so evaluate an older run at the commit it was trained with.

## Evaluation

`scripts/evaluate_go2rhythm.py` defaults to protocol v1, and `--protocol v2` selects v2.

- **v1.** Bottom times come from an FFT band-pass and an argmin on 20 ms samples. Its timing
  is quantized, and it fails slow tempos on SD.
- **v2.** Each minimum is located after local Hann smoothing, with a parabola fit.
- The [evaluation handoff](../../docs/ikpd-baseline-handoff.md) has the details and the
  matched comparisons.

```bash
# train (C; use --task go2rhythm_reactive for B′)
uv run --frozen scripts/train.py --task go2rhythm --backend mujoco --device cuda:0 \
    --num_envs 4096 --max_iterations 1000 --headless --seed 42 --run_name stance_v6 --disable_wandb
# one fixed-tempo report; add --dr --replicas N for randomized trials
uv run --frozen scripts/evaluate_go2rhythm.py --task go2rhythm --load_run <run> --protocol v2 \
    --freqs 0.5,0.625,0.75,0.875,1.0,1.25,1.5,1.75,2.0,2.25,2.5 --amps 0.02,0.04,0.06
# B′: calibrate the advance on the 4 cm training tempos, then pass it as --advance_s
uv run --frozen scripts/go2rhythm/calibrate_advance.py logs/go2rhythm_reactive_eval/<run>/<report>.json
```

## Tools in this folder

Run them from the repository root. Outputs go to `logs/`, which is gitignored. Videos need
`ffmpeg` on PATH (or `--ffmpeg PATH` / `FFMPEG=...`).

| File | Purpose |
|---|---|
| `run_proposal.py`, `analyze_proposal.py` | Resumable matched batches for the proposal v13 grids, and their analysis (cutoffs, H1 pairs, H2 slopes, readiness). |
| `evaluate_events.py` | Tempo switches, random-phase pushes and return-to-stand in simulation. |
| `analyze_grf.py` | Per-foot loads from fixed-tempo rollout archives. |
| `compare_evals.py`, `calibrate_advance.py` | Side-by-side fixed-tempo reports; B′ advance calibration. |
| `archive_results.py` | Packages an explicit file list for a results release. |
| `render_metronome_demo.py` | Video of PPO or `--controller ik-pd` following a metronome (60 → 90 BPM, ±5 cm), with measured timing and a click track. |
| `render_comparison.py` | Vertically stacked comparison of several controllers. |
| `render_music_demo.py` | Video of a policy squatting to a song from a beat map. `--stream` drives it through the hardware command path over a simulated network. `--causal` emulates a live beat tracker. `--metrics_only` skips the video. |
| `beat_map.py` | Offline beat tracking of an audio file: a constant-tempo grid when the tempo is constant, librosa's tracker otherwise (run with `uv run --no-project --with librosa`). |
| `beat_schedule.py` | Squat schedule from a beat map (pure numpy): which beats are squats, phase, frequency, amplitude ramps and caps. Shared by the demos and the conductor. |
| `stream_song.py` | Conductor for the hardware music demo: plays the clip and streams the squat command to the robot over UDP (see the [hardware notes](../../docs/go2rhythm-hardware.md)). |
| `listener_feasibility.py` | Offline study: can a causal tracker follow the beat from a (simulated) microphone, without knowing the song? Lock time, error and re-lock after a song switch. |
| `make_test_track.py`, `music_robustness.sh` | Synthetic drum track with known beats; beat-jitter × phase-source grid on it. |
| `squat_to_song.sh` | One command from an audio file to a simulated video. |
| `media_common.py` | Shared environment, offscreen rendering and ffmpeg helpers. |

The robot side of the stream is `go2_deploy/utility/phase_stream.py`. On WSL the renderers
force Mesa's software OpenGL, because WSLg's GPU path returned black frames. Elsewhere, set
`MUJOCO_GL`: `egl` on a headless GPU machine, `osmesa` on CPU only.

## Music following

C's inputs are exactly what a beat tracker produces, beat phase and tempo, so following a song
needs no retraining. The pipeline:

1. `beat_map.py` finds the beats offline and subtracts librosa's measured onset delay.
2. `beat_schedule.py` turns them into the policy inputs.
   - Squats fall on every k-th beat, the smallest k ∈ {1, 2, 4} that keeps the squat rate
     ≤ 1.6 Hz.
   - For k > 1 they fall on the beats that carry the drums.
   - Between squat beats the phase advances linearly.
3. Either `render_music_demo.py` simulates the result, or `stream_song.py` sends it to the
   robot.

```bash
uv run --no-project --python 3.11 --with librosa python scripts/go2rhythm/beat_map.py \
    SONG.mp3 --out logs/go2rhythm_media/song_beats.json --start 58 --duration 46
uv run --frozen scripts/go2rhythm/render_music_demo.py --beats logs/go2rhythm_media/song_beats.json \
    --load_run Nov23_15-32-46_stance_v6 --track_label "ARTIST - TITLE"
```

Results, including Jay Chou's 发如雪 and the simulated network path, are in the
[music results](../../docs/results/go2rhythm/music-v6/summary.md).
