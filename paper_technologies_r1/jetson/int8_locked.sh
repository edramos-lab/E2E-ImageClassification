#!/bin/sh
# J2: INT8 engines of the eight locked models. EfficientViT-B0 has one since 4 December; the other seven are built with trt_g.py (FP16 fallback, 128 calibration images),
# evaluated on the 325 test images, FP16 and INT8 benchmarked in the same session. The power mode is not touched.
# usage: int8_locked.sh CALIB_DIR [ENGINE_DIR]     CALIB_DIR = the calib_<model>.npy files made by prep_calib.py
# Everything is written into the NEW folder ENGINE_DIR/int8_locked (refused if it exists); inputs are only linked.
set -u
[ $# -ge 1 ] || { echo "usage: int8_locked.sh CALIB_DIR [ENGINE_DIR]" >&2; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
CALIB=$(cd "$1" && pwd) || exit 2
DIR=$(cd "${2:-$HOME/int8_eval/locked8_v3}" && pwd) || exit 2
OUT=$DIR/int8_locked
NEW="efficientnet_b0 xception41 convnextv2_tiny swin_tiny_patch4_window7_224 inception_v4 nextvit_base deit_u17"
MODELS="efficientvit_b0 $NEW"
LOG=/dev/null; TP=; FAILS=0

log() { printf '%s %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }
run_name() { if [ "$1" = deit_u17 ]; then echo deit3_base_patch16_224; else echo "$1"; fi; }   # DeiT names, as in the loop

missing=
for f in "$DIR/trt_g.py" "$DIR/test_x.npy" "$DIR/test_y.npy" "$DIR/engine_efficientvit_b0_int8.plan" "$DIR/logits_pt_efficientvit_b0.npy" "$DIR/engine_efficientvit_b0_fp16.plan" "$DIR/out/results_raw.jsonl"; do [ -f "$f" ] || missing="$missing $f"; done
for m in $NEW; do
  r=$(run_name $m)
  for f in "$DIR/$m.onnx" "$DIR/engine_${m}_fp16.plan" "$DIR/logits_pt_$r.npy" "$CALIB/calib_$r.npy"; do
    [ -f "$f" ] || missing="$missing $f"
  done
done
[ -z "$missing" ] || { echo "ERROR: missing files (nothing was written):$missing" >&2; exit 1; }
mkdir "$OUT" || { echo "ERROR: $OUT exists or cannot be created; nothing is overwritten" >&2; exit 1; }
LOG=$OUT/log.txt
# if memory runs out, the kernel should kill this job (and its children) before a container
{ echo 1000 > /proc/$$/oom_score_adj; } 2>/dev/null || :
cd "$OUT" || exit 1
ln -s "$DIR/test_y.npy" test_y.npy
for m in $MODELS; do
  r=$(run_name $m)
  ln -s "$DIR/engine_${m}_fp16.plan" engine_${m}_fp16.plan; ln -s "$DIR/test_x.npy" test_$m.npy; ln -s "$DIR/logits_pt_$r.npy" logits_pt_$m.npy
  [ $m = efficientvit_b0 ] || { ln -s "$DIR/$m.onnx" $m.onnx; ln -s "$CALIB/calib_$r.npy" calib_$m.npy; }
done

tstart() { tegrastats --interval 1000 --logfile "$1" >/dev/null 2>&1 & TP=$!; }
tstop() { kill "$TP" 2>/dev/null; wait "$TP" 2>/dev/null; TP=; }
trap '[ -n "$TP" ] && kill "$TP" 2>/dev/null' EXIT; trap 'exit 130' INT TERM HUP
fresh() { python3 "$HERE/release_cache.py" "$DIR" "$HOME/int8_eval" 2>> "$OUT/cache.log"; }   # memory is shared by CPU and GPU: drop the cached copy of my files
again() {  # again <command>: CUDA start-up can fail for lack of free memory while the file cache is large, and works on another attempt
  n=1; while :; do fresh; "$@" && return 0; [ $n -lt ${ATTEMPTS:-4} ] || return 1; log "attempt $n failed, trying again: $*" >&2; n=$((n + 1)); sleep 20; done
}
bench() {  # bench <model> <precision>: a new power log for each attempt
  n=1; while :; do
    fresh; : > tegrastats_$1_$2.log; tstart tegrastats_$1_$2.log; python3 "$DIR/trt_g.py" bench $1 $2 200 2000 30 >> results.jsonl 2>> err.log; rc=$?; tstop
    [ $rc = 0 ] && return 0; [ $n -lt ${ATTEMPTS:-4} ] || return 1; log "bench $1 $2: attempt $n failed, trying again"; n=$((n + 1)); sleep 20
  done
}
build() {  # build <model>: default settings; if all attempts fail, optimization level 1 (written to the log, because it changes the engine)
  again env $EV timeout 3300 python3 "$DIR/trt_g.py" build $1 int8 > build_$1.json 2>> build_err.log && return 0
  log "$1: the default build failed; building with OPT_LVL=1"; again env $EV OPT_LVL=1 timeout 3300 python3 "$DIR/trt_g.py" build $1 int8 > build_$1.json 2>> build_err.log
}
share() {  # layers that run in INT8, from the build record of trt_g.py
  python3 -c 'import json, sys
r = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")][-1]; n, k = r["precision_mentions"]["Int8"], r["layers"]
print("%s: %d/%d layers in INT8 (%.0f%%)" % (r["model"], n, k, 100 * n / max(k, 1)))' "$1"
}

nvpmodel -q > nvpmodel.txt 2>&1
docker ps --format '{{.Names}}' > containers_running.txt 2>&1
tstart tegrastats_idle.log; sleep 30; tstop
for m in $MODELS; do
  EV=; [ $m = deit_u17 ] && EV=WS_MB=256      # same DeiT workspace as for its FP16 engine
  if [ $m = efficientvit_b0 ]; then
    ln -s "$DIR/engine_${m}_int8.plan" engine_${m}_int8.plan; grep "\"$m\", \"prec\": \"int8\", \"build_s\"" "$DIR/out/results_raw.jsonl" > build_$m.json
  else build $m; fi ||
    { log "FAILED build $m int8 (see $OUT/build_err.log)"; FAILS=$((FAILS + 1)); continue; }
  cat build_$m.json >> results.jsonl
  log "$(share build_$m.json)"
  for p in fp16 int8; do
    again python3 "$DIR/trt_g.py" eval $m $p >> results.jsonl 2>> err.log || { log "FAILED eval $m $p"; FAILS=$((FAILS + 1)); }
    bench $m $p || { log "FAILED bench $m $p"; FAILS=$((FAILS + 1)); }
    sleep 10
  done
done
python3 "$HERE/summarize_power.py" "$OUT" || FAILS=$((FAILS + 1))
log "results in $OUT ($FAILS failures)"
[ $FAILS = 0 ] || exit 1
