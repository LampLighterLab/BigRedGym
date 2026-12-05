#!/usr/bin/env bash
# One command: audio file -> beat map -> simulated Go2 squat video with the song.
#
#   scripts/go2rhythm/squat_to_song.sh SONG.mp3 [START_S] [DURATION_S] [LABEL]
#
# START_S / DURATION_S select a clip (default 0 and 30 s). LABEL is shown in the
# title bar (default: the file name). Outputs go to logs/go2rhythm_media/.
# Environment overrides: RUN (run directory under logs/$TASK; default: the newest
# one with a checkpoint), TASK (go2rhythm or go2rhythm_reactive), ADVANCE_S
# (B' advance, default 0), AMP (squat amplitude in m, default 0.04), FFMPEG.
set -euo pipefail

AUDIO=$(realpath "$1")
START=${2:-0}
DURATION=${3:-30}
LABEL=${4:-$(basename "${AUDIO%.*}")}
NAME=$(basename "${AUDIO%.*}" | tr ' /' '__')
REPO=$(cd "$(dirname "$0")/../.." && pwd)
TASK=${TASK:-go2rhythm}
AMP=${AMP:-0.04}
ADVANCE_S=${ADVANCE_S:-0}
FFMPEG=${FFMPEG:-$(command -v ffmpeg || true)}
[ -n "$FFMPEG" ] || { echo "ffmpeg not found: install it or set FFMPEG" >&2; exit 1; }
if [ -z "${RUN:-}" ]; then
  RUN=$(cd "$REPO/logs/$TASK" && ls -1t | while read -r d; do
    ls "$d"/model_*.pt > /dev/null 2>&1 && { echo "$d"; break; }; done)
fi
OUT="$REPO/logs/go2rhythm_media"
mkdir -p "$OUT"
cd "$REPO"

echo "audio: $AUDIO  clip: ${START}s + ${DURATION}s  policy: $TASK/$RUN"
uv run --no-project --python 3.11 --with librosa python scripts/go2rhythm/beat_map.py \
  "$AUDIO" --out "$OUT/${NAME}_beats.json" --ffmpeg "$FFMPEG" \
  --start "$START" --duration "$DURATION"
uv run --frozen scripts/go2rhythm/render_music_demo.py \
  --beats "$OUT/${NAME}_beats.json" --load_run "$RUN" --task "$TASK" \
  --advance_s "$ADVANCE_S" --amp "$AMP" --track_label "$LABEL" --ffmpeg "$FFMPEG" \
  --out "$OUT/${NAME}_${TASK}_${RUN}.mp4"
