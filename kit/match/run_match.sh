#!/bin/sh
# Real photo vs game car, from the same camera: runs every step of kit/match in order.
#
#   sh kit/match/run_match.sh <car.glb> <photo> <out dir>
#
# First run (no <out dir>/picks.json yet): writes <out dir>/landmarks.json and stops. Open kit/match/mark.html in a
# browser, load the photo and that landmarks.json, click 8-12 points, save picks.json into <out dir>, run again.
#
# Second run:
#   1. solve_camera.py   camera from the clicked points          -> camera.json, camera_check.jpg
#   2. cutout.py         real car cut out of the photo           -> photo_mask.png, photo_mask_check.jpg
#   3. refine_camera.py  camera nudged to fit the cut-out         -> camera_refined.json
#   4. cutout.py again   with the refined camera                 -> photo_mask.png
#   5. render_match.py   the game car in a plain studio (Blender) -> render.png, render_mask.png
#   6. compare.py        side by side, heat map, scores          -> compare_side.jpg, compare_heat.jpg,
#                                                                   compare_outline.jpg, compare_scores.json
# Look at camera_check.jpg and photo_mask_check.jpg before trusting the scores.
#
# Settings (environment):
#   PYTHON=python3        a Python with numpy, Pillow, opencv-python and scipy
#   BLENDER=<path>        default /Applications/Blender.app/Contents/MacOS/Blender
#   MEM_GB=10             memory cap for Blender (scripts/guard.sh stops it above this)
#   SKIP_RENDER=1         stop after step 4 (no Blender), e.g. to check the camera first
#   BEFORE=<old render>   also show where the new render got closer / further than this one
#   (render_match.py's own settings, e.g. SAMPLES, WIDTH, DEVICE, pass straight through)
# To mark points again, delete picks.json; to keep an earlier cut-out you made by hand, set KEEP_MASK=1.
set -e
[ $# -eq 3 ] || { sed -n '2,30p' "$0"; exit 1; }
CAR=$1; PHOTO=$2; OUT=$3
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python3}
BL=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}
mkdir -p "$OUT"

[ -f "$OUT/landmarks.json" ] || "$PY" "$HERE/landmarks.py" "$CAR" "$OUT/landmarks.json"
if [ ! -f "$OUT/picks.json" ]; then
  echo
  echo "Next: open $HERE/mark.html, load $PHOTO and $OUT/landmarks.json, mark the points,"
  echo "save picks.json into $OUT, then run this again."
  exit 0
fi

"$PY" "$HERE/solve_camera.py" "$OUT/landmarks.json" "$OUT/picks.json" "$OUT/camera.json" --photo "$PHOTO" --car "$CAR"
if [ "${KEEP_MASK:-0}" != 1 ]; then
  "$PY" "$HERE/cutout.py" "$PHOTO" "$CAR" "$OUT/camera.json" "$OUT/photo_mask.png"
fi
"$PY" "$HERE/refine_camera.py" "$CAR" "$OUT/camera.json" "$OUT/photo_mask.png" "$OUT/camera_refined.json" \
  --picks "$OUT/picks.json" --landmarks "$OUT/landmarks.json"
if [ "${KEEP_MASK:-0}" != 1 ]; then
  "$PY" "$HERE/cutout.py" "$PHOTO" "$CAR" "$OUT/camera_refined.json" "$OUT/photo_mask.png"
fi
[ "${SKIP_RENDER:-0}" = 1 ] && { echo "SKIP_RENDER=1: stopping before the Blender render"; exit 0; }

sh "$HERE/../../scripts/guard.sh" "${MEM_GB:-10}" "$OUT/render.log" \
  "$BL" -b -P "$HERE/render_match.py" -- "$CAR" "$OUT/camera_refined.json" "$OUT/render.png"
[ -f "$OUT/render.png" ] || { echo "no render.png: see $OUT/render.log"; exit 1; }

if [ -n "$BEFORE" ]; then
  "$PY" "$HERE/compare.py" "$PHOTO" "$OUT/render.png" "$OUT/photo_mask.png" "$OUT/render_mask.png" "$OUT/compare" \
    --before "$BEFORE"
else
  "$PY" "$HERE/compare.py" "$PHOTO" "$OUT/render.png" "$OUT/photo_mask.png" "$OUT/render_mask.png" "$OUT/compare"
fi
