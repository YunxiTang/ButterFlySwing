#!/usr/bin/env bash
# Train one large network (6.3 million weights) on the six tricks, with the teachers of the published mixture: three stages from
# the same small network, then the same tests for both policies. Takes 6 to 7.5 hours (estimate) on an RTX PRO 6000.
#
#   CUDA_VISIBLE_DEVICES=0 bash scripts/balisong/train_six_large.sh [out_dir]     (default: runs/six_large)
#
# Run it again after an interruption: finished stages are skipped, an unfinished stage starts over.
# DRY=1 checks the chain in about 5 minutes: two iterations per stage and one list. The large network is then barely trained and
# drops the knife in every run, so its list test reports a failure; only the training stages and the published policy should pass.
# PYTHON selects the interpreter (default: .venv/bin/python).
set -uo pipefail
cd "$(dirname "$0")/../.."
DRY=${DRY:-}; R=${1:-runs/six_large}${DRY:+/dry}; C=checkpoints/balisong; PY=${PYTHON:-.venv/bin/python}
mkdir -p "$R"
export PYTHONPATH=$PWD MUJOCO_GL=egl

stage() {  # name, iterations, seed, options
  local n=$1 it=$2 seed=$3; shift 3
  [ -n "$DRY" ] && it=2
  [ -s "$R/$n.done" ] && return
  if "$PY" -u -m scripts.balisong.distill_six --run_dir "$R/$n" --iters "$it" --seed "$seed" --updates 150 --lr 3e-4 --p_again 0.2 \
    --base_weight 4 --catch_weight 5 --exit_back 0.5 --eval_every 20 --no-tests "$@" > "$R/$n.txt" 2>&1; then
    date > "$R/$n.done"; echo "trained $n $(date +%H:%M)"
  else
    echo "FAILED training $n, see $R/$n.txt"; exit 1
  fi
}

lists() {  # name, checkpoint: the lists of tricks with two chaplins each
  local k
  for k in $K; do
    "$PY" -u -m scripts.balisong.export_exit --out_dir "$R/clips_$1" --clip "mid$k" --seed $((20 + k)) --after_steps 10 \
      --checkpoint "$2" --tricks ${L[$k]} > "$R/list${k}_$1.txt" 2>&1 || echo "FAILED list $k, $1"
  done
  echo "tested $1, share that finishes each list: $(for k in $K; do grep '^after' "$R/list${k}_$1.txt" | tail -1 | grep -o '[0-9.]*$'; done | tr '\n' ' ')"
}

echo "start $(date)"
stage s1 242 5 --init $C/six_large/start.pt --hidden 3072 1536 768 --teacher_share 0.001 \
  --pickup $C/chaplin_pickup/chaplin_pickup.pt --five $C/chaplin_exit/five_after_capped_catch.pt \
  --exit_five $C/chaplin_exit/five_after_capped_catch.pt --catch $C/chaplin_exit/catch_open_capped.pt
G="--teacher_share 0.1 --chaplin_base_weight 4 --pickup $C/chaplin_pickup/chaplin_pickup_gentle.pt --catch $C/chaplin_exit/catch_open_gentle.pt"
F=$C/six_large/five_gentle.pt
stage s2 307 6 --init "$R/s1/latest.pt" $G --five $F --exit_five $F
F=$C/chaplin_exit/five_after_gentle.pt
stage s3 392 7 --init "$R/s2/latest.pt" $G --five $F --exit_five $F

mapfile -t L < $C/six_large/lists.txt
K="0 1 2 3 4 5"; [ -n "$DRY" ] && K=0
lists large "$R/s3/latest.pt" &
lists published $C/six_tricks/six_tricks.pt &
if [ -z "$DRY" ]; then
  "$PY" -u -m scripts.balisong.distill_six --eval "$R/s3/latest.pt" > "$R/eval_large.txt" 2>&1 || echo "FAILED eval"
fi
wait
echo "end $(date)"
