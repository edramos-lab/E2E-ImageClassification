#!/bin/sh
# Revision experiments on the CUDA workstation, in the training container: E2, E4, E1, E5, one after another (E3 needs no training).
# Restartable: run the same command again; finished fits are skipped. One log per experiment in $OUT/logs/.
#
#   nohup sh run_gpu.sh > run_gpu.out 2>&1 &     (W=$HOME/all_locked, OUT=$W/r1_out and ARMS=<this folder>/arms can be overridden)
#
# RUN chooses the experiments. E1 writes other files than E2, E4 and E5, so two calls with the same OUT can run side by side:
#   RUN="e2 e4 e5" sh run_gpu.sh      and      RUN=e1 sh run_gpu.sh
#
# Layout: this file in <dir>/training/ and cellmask.py in <dir>/, as published. In the runs of the article the same files were in <dir>/gpu/ and
# <dir>/scripts/; only these paths were changed here. W holds train.py, prepare_dataset.py, train_locked_v3.py, selection.json, rstar.json, the split
# (split_out/train and split_out/test), cv_out/groups_train.json, and the pretrained weights (hf/). The image derms-r-train:cuda is Python 3.11 with the
# packages of requirements-locked.txt.
# $ARMS must hold field_groups.json, blocks.json (both {"class/filename": group label}) and field_links.csv (columns a,b: two images that
# show overlapping fields).
# E4 keeps its three views in $OUT (view_plain.npy, view_nobar.npy, view_cells.npy and a .json each; about 0.45 GB each).
# $W is mounted read-only and the pretrained weights are read offline from its cache hf/, so nothing but $OUT is written.
set -u
R1=$(cd "$(dirname "$0")/.." && pwd) || exit 1
W=${W:-$HOME/all_locked}
OUT=${OUT:-$W/r1_out}
ARMS=${ARMS:-$R1/training/arms}
MODELS="efficientnet_b0 efficientvit_b0 xception41 convnextv2_tiny swin_tiny_patch4_window7_224 inception_v4 nextvit_base deit3_base_patch16_224"
RUN=${RUN:-e2 e4 e1 e5}
FAILED=0
for E in $RUN; do case $E in e1|e2|e4|e5) ;; *) echo "unknown experiment: $E" >&2; exit 1 ;; esac; done

# The same reference arms, purge and links in every r = 1.0 call: E2 and E4 then train on the same number of images of each class.
LINKS="--links /arms/field_links.csv"
FOUR="image grouped field=/arms/field_groups.json blocks=/arms/blocks.json"
MATCHED="--reference $FOUR --purge blocks $LINKS"

for f in "$W/train.py" "$W/prepare_dataset.py" "$W/train_locked_v3.py" "$W/selection.json" "$W/rstar.json" "$W/cv_out/groups_train.json" \
         "$R1/cellmask.py" "$ARMS/field_groups.json" "$ARMS/blocks.json" "$ARMS/field_links.csv"; do
  [ -f "$f" ] || { echo "missing file: $f" >&2; exit 1; }
done
for d in "$W/split_out/train" "$W/split_out/test" "$W/hf/hub"; do
  [ -d "$d" ] || { echo "missing folder: $d" >&2; exit 1; }
done
mkdir -p "$OUT/logs" || exit 1
if command -v flock >/dev/null 2>&1; then
  exec 9>"$OUT/.run_gpu_$(echo "$RUN" | tr -d ' ').lock"
  flock -n 9 || { echo "run_gpu.sh is already running for $OUT and these experiments" >&2; exit 1; }
fi
for E in $RUN; do
  [ -z "$(docker ps -q --filter "name=^r1_$E\$")" ] || { echo "the container r1_$E is still running: wait for it or stop it" >&2; exit 1; }
done
trap 'exit 130' INT TERM

fail() {  # fail <log> <message>
  FAILED=1; BAD=1
  echo "$(date '+%F %T') FAILED $1: $2" | tee -a "$OUT/logs/failed.txt"
}

job() {   # job <log> <script> [arguments]: one container
  log=$1; shift
  echo "== $(date '+%F %T') $*" | tee -a "$OUT/logs/$log.log"
  script=$1; shift
  docker run --rm --name "r1_$log" --gpus all --ulimit nofile=1048576:1048576 --shm-size 16g -u "$(id -u):$(id -g)" \
    -e HOME=/tmp -e HELPERS=/w:/r1 -e HF_HOME=/w/hf -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
    -v "$W":/w:ro -v "$OUT":/out -v "$R1":/r1:ro -v "$ARMS":/arms:ro -w /w \
    --entrypoint python derms-r-train:cuda "/r1/training/$script" "$@" >> "$OUT/logs/$log.log" 2>&1 || fail "$log" "$script $*"
}

for E in $RUN; do
  BAD=0; rm -f "$OUT/logs/DONE_$E"
  case $E in
  e2) # Only the splitter changes. Two calls, because there is no blocks arm at r = 0.10 (PROTOCOL.md): the number of images of that call is
      # set by its three arms.
    job e2 e2_e4_split_control.py --arms $FOUR $MATCHED --ratios 1.0 --out /out
    job e2 e2_e4_split_control.py --arms image grouped field=/arms/field_groups.json $LINKS --ratios 0.1 --out /out ;;
  e4) # Views of the 224 px image on the blocks folds at r = 1.0: as it is, without the burned-in scale bar, leukocytes only.
    for V in plain nobar cells; do
      job e4 e2_e4_split_control.py --arms blocks=/arms/blocks.json $MATCHED --view "$V" --ratios 1.0 --out /out
    done ;;
  e1) # Nested cross-validation on blocks, purged at every level; the long one.
    job e1 e1_nested_cv.py --groups-map /arms/blocks.json $LINKS --out /out ;;
  e5) # Eight models x seeds 42-44 at r = 1.0, scored on the test images.
    for S in 42 43 44; do
      for M in $MODELS; do
        [ -f "$OUT/e5/$M/seed$S/test_result.json" ] && continue
        job e5 e5_full_data.py --model "$M" --seed "$S" --out /out/e5
      done
    done ;;
  esac
  [ "$BAD" -eq 0 ] && date '+%F %T' > "$OUT/logs/DONE_$E"
done

if [ "$FAILED" -eq 0 ]; then
  echo "finished: $RUN"
  for E in e1 e2 e4 e5; do [ -f "$OUT/logs/DONE_$E" ] || exit 0; done
  echo finished > "$OUT/logs/ALL_DONE"
  echo "all experiments finished"
else
  echo "finished with failures, see $OUT/logs/failed.txt; run again to resume" >&2
  exit 1
fi
