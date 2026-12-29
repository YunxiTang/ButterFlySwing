#!/usr/bin/env bash
# Render exported clips (<clips>/<name>/<name>.npz) with Blender and turn them into the GIFs of the README.
#   BLENDER=~/opt/blender/blender scripts/balisong/render_trick_gifs.sh <clips> <out> [name ...]
# Where the clips come from: open, close, open_rev, close_rev, rollover, flip and flip_rev from export_commanded.py,
# hold and catch_open from export_blender.py, chaplin: the start of a clip from export_exit.py, six: a clip from export_six.py.
# thumb_spin: the start of a try of train_chaplin.py --finger thumb, by export_qpos.py. STYLE=dark: the earlier look, a grey studio, instead of the white ground.
set -u
clips=$1 out=$2; shift 2
[ $# -gt 0 ] || set -- open close open_rev close_rev rollover flip flip_rev hold catch_open chaplin thumb_spin six
mkdir -p "$out"

render() {
  n=$1 speed=0.25 side=-1 fps=20 width=320 more=
  case $n in flip|flip_rev|hold) speed=0.5;; catch_open) speed=0.35;; chaplin) speed=0.5 side=1;; thumb_spin) speed=0.5;; chaplin_rev) speed=0.5 side=1;; six) speed=0.4 side=1 fps=15 width=360 more=--captions;; esac
  if [ "${STYLE:-white}" = white ]; then look="--preset white --lens 39.2 --samples 32 --margin 0.88"; else look="--engine eevee --preset studio --margin 0.95 --orbit 5 --plain"; fi
  mp4=$clips/$n/$n.mp4
  for try in 1 2 3; do  # Blender's EEVEE sometimes crashes when several start at once
    [ -s "$mp4" ] && break
    rm -rf "$clips/$n/${n}_frames"
    ${LIMIT:-} "${BLENDER:-blender}" -t 3 -b -P scripts/balisong/blender_render.py -- --clip_dir "$clips/$n" --clip "$n" --out "$mp4" \
      --width $((2 * width)) --height $((width * 3 / 2)) --speed $speed --fps $fps --side $side $look $more \
      > "$clips/$n/render.log" 2>&1
  done
  low="min(min(r(X,Y),g(X,Y)),b(X,Y))"  # the palette tints white and the faint shadows slightly: make them white and grey again
  lift() { echo "'if(gte($low,248),255,if(gte($low,190),(r(X,Y)+g(X,Y)+b(X,Y))/3,$1(X,Y)))'"; }
  white="format=gbrp,geq=r=$(lift r):g=$(lift g):b=$(lift b),format=bgra"
  # the last frame stays for 0.6 s; dithering and more colours would make the files much larger
  ffmpeg -loglevel error -y -i "$mp4" -filter_complex \
    "tpad=stop_mode=clone:stop_duration=0.6,scale=$width:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128,$white[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" \
    "$out/$n.gif" && echo "$n $(stat -c %s "$out/$n.gif") bytes"
}
export -f render; export clips out
printf '%s\n' "$@" | xargs -P "${JOBS:-5}" -I{} bash -c 'render {}'
