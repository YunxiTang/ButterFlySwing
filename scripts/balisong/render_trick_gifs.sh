#!/usr/bin/env bash
# Render exported clips (<clips>/<name>/<name>.npz) with Blender and turn them into the GIFs of the README.
#   BLENDER=~/opt/blender/blender scripts/balisong/render_trick_gifs.sh <clips> <out> [name ...]
# Where the clips come from: open, close, open_rev, close_rev, rollover, flip and flip_rev from export_commanded.py,
# hold and catch_open from export_blender.py, chaplin from play_chaplin.py + export_qpos.py.
set -u
clips=$1 out=$2; shift 2
[ $# -gt 0 ] || set -- open close open_rev close_rev rollover flip flip_rev hold catch_open chaplin
mkdir -p "$out"

render() {
  n=$1 speed=0.25 side=-1 margin=0.95
  case $n in flip|flip_rev|hold) speed=0.5;; catch_open) speed=0.35;; chaplin) speed=0.5 side=1;; esac
  mp4=$clips/$n/$n.mp4
  for try in 1 2 3; do  # Blender's EEVEE sometimes crashes when several start at once
    [ -s "$mp4" ] && break
    rm -rf "$clips/$n/${n}_frames"
    ${LIMIT:-} "${BLENDER:-blender}" -t 3 -b -P scripts/balisong/blender_render.py -- --clip_dir "$clips/$n" --clip "$n" --out "$mp4" \
      --width 640 --height 480 --engine eevee --preset studio --speed $speed --fps 20 --side $side --margin $margin --orbit 5 --plain \
      > "$clips/$n/render.log" 2>&1
  done
  # the last frame stays for 0.6 s; dithering and more colours would make the files much larger
  ffmpeg -loglevel error -y -i "$mp4" -filter_complex \
    "tpad=stop_mode=clone:stop_duration=0.6,scale=320:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" \
    "$out/$n.gif" && echo "$n $(stat -c %s "$out/$n.gif") bytes"
}
export -f render; export clips out
printf '%s\n' "$@" | xargs -P "${JOBS:-5}" -I{} bash -c 'render {}'
