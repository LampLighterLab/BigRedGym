#!/usr/bin/env bash
# Music-following robustness grid for one run (metrics only, no video) on the
# synthetic 100 -> 124 BPM test track:
#   phase source {offline beats, causal PLL at 50 / 100 / 200 ms report latency}
#   x beat-timing jitter {0, 10, 20 ms SD}.
#
#   scripts/go2rhythm/music_robustness.sh RUN [TASK] [ADVANCE_S]
#
# On first use it builds the test track, its beat map and the jittered beat maps
# in logs/go2rhythm_media/test_track (needs uv and ffmpeg; FFMPEG overrides).
set -euo pipefail

RUN=$1
TASK=${2:-go2rhythm}
ADV=${3:-0}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
MEDIA="$REPO/logs/go2rhythm_media"
TRACK="$MEDIA/test_track"
BASE="$TRACK/test_track_100to124bpm"
FFMPEG=${FFMPEG:-$(command -v ffmpeg || true)}
[ -n "$FFMPEG" ] || { echo "ffmpeg not found: install it or set FFMPEG" >&2; exit 1; }
cd "$REPO"

if [ ! -f "${BASE}_beats.json" ]; then
  uv run --frozen scripts/go2rhythm/make_test_track.py --out "$TRACK" --ffmpeg "$FFMPEG"
  uv run --no-project --python 3.11 --with librosa python scripts/go2rhythm/beat_map.py \
    "${BASE}.mp3" --out "${BASE}_beats.json" --ffmpeg "$FFMPEG" \
    --truth "${BASE}_truth.json"
fi
for sd in 10 20; do
  if [ ! -f "${BASE}_beats_jitter${sd}ms.json" ]; then
    uv run --frozen python - "${BASE}_beats.json" "$sd" <<'EOF'
import json, random, sys
path, sd = sys.argv[1], int(sys.argv[2])
rng = random.Random(sd)
beat_map = json.load(open(path))
beat_map["beats_s"] = [round(b + rng.gauss(0, sd / 1000), 4) for b in beat_map["beats_s"]]
beat_map["method"] = dict(beat_map["method"], jitter_added_ms_sd=sd, jitter_seed=sd)
out = path.replace("_beats.json", f"_beats_jitter{sd}ms.json")
json.dump(beat_map, open(out, "w"), indent=1)
EOF
  fi
done

OUT="$MEDIA/robustness_${TASK}_${RUN}_adv${ADV}"
mkdir -p "$OUT"
for jit in 0 10 20; do
  beats="${BASE}_beats.json"
  [ "$jit" != 0 ] && beats="${BASE}_beats_jitter${jit}ms.json"
  for mode in offline 50 100 200; do
    extra=()
    [ "$mode" != offline ] && extra=(--causal --latency_ms "$mode")
    uv run --frozen scripts/go2rhythm/render_music_demo.py --beats "$beats" \
      --truth "${BASE}_truth.json" --load_run "$RUN" --task "$TASK" --advance_s "$ADV" \
      --metrics_only "${extra[@]}" --out "$OUT/jit${jit}_${mode}.mp4" > /dev/null 2>&1
  done
done
uv run --frozen python - "$OUT" <<'EOF'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
print(f"{'jitter':>6} {'phase source':>14} | bottom - true beat [ms] mean ± SD | gain | R")
for jit in (0, 10, 20):
    for mode in ("offline", "50", "100", "200"):
        m = json.loads((out / f"jit{jit}_{mode}_metrics.json").read_text())
        src = "offline" if mode == "offline" else f"PLL {mode} ms"
        print(f"{jit:>4}ms {src:>14} | {m['bottom_minus_true_beat_ms_mean']:+7.1f} ± "
              f"{m['bottom_minus_true_beat_ms_sd']:5.1f}              | "
              f"{m['gain_mean']:.2f} | {m['phase_lock_R']:.3f}")
EOF
