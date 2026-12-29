#!/bin/sh
# J1: latency and power of the locked FP16 engines (and INT8 where a plan exists) in several nvpmodel modes,
# then one long EfficientViT-B0 FP16 run in the starting mode. The only setting changed is the power mode; the
# starting mode is restored and verified on exit, error and Ctrl-C. jetson_clocks is never called.
#   power_modes.sh --dry-run MODE...                  print the plan, change nothing, write nothing
#   power_modes.sh --yes-change-power-mode [--dir D] [--tj-max 55] [--tj-wait 600] [--long-min 30] MODE...
# MODE = a name or id from this device's nvpmodel configuration.
# For a mode that needs a reboot, nvpmodel asks "DO YOU WANT TO REBOOT NOW? enter YES/yes": it is given "no" and
# the mode is skipped. After jetson_clocks has been run, modes cannot be changed without a reboot.
# https://docs.nvidia.com/jetson/archives/r36.4/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
DIR=$HOME/int8_eval/locked8_v3; TJMAX=55; TJWAIT=600; LONG=30; YES=0; DRY=0; WANT=
MODELS="efficientvit_b0 efficientnet_b0 xception41 convnextv2_tiny swin_tiny_patch4_window7_224 inception_v4 nextvit_base deit_u17"
LOG=/dev/null; START=; TP=; KEEP=; FAILS=0; TOUCHED=0

log() { printf '%s %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }
die() { log "ERROR: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY=1 ;;
    --yes-change-power-mode) YES=1 ;;
    --dir|--tj-max|--tj-wait|--long-min)
      [ $# -ge 2 ] || die "$1 needs a value"
      case $1 in --dir) DIR=$2 ;; --tj-max) TJMAX=$2 ;; --tj-wait) TJWAIT=$2 ;; --long-min) LONG=$2 ;; esac
      shift ;;
    -*) die "unknown option $1" ;;
    *) WANT="$WANT $1" ;;
  esac
  shift
done
[ -n "$WANT" ] || die "give at least one power mode (name or id)"
[ $DRY = 1 ] || [ $YES = 1 ] || die "refusing to start without --yes-change-power-mode (--dry-run shows the plan)"
DIR=$(cd "$DIR" && pwd) || die "no such folder: $DIR"   # absolute: the benchmarks run from another folder

# modes are read from the device: lines "< POWER_MODEL ID=n NAME=x >"
parse() { grep -v '^[[:space:]]*#' | sed -n 's/.*POWER_MODEL[^=]*ID=\([0-9][0-9]*\)[[:space:]][[:space:]]*NAME=\([A-Za-z0-9_.-]*\).*/\1 \2/p'; }
TABLE=$(parse 2>/dev/null < "${NVPMODEL_CONF:-/etc/nvpmodel.conf}")
[ -n "$TABLE" ] || TABLE=$(nvpmodel -p --verbose 2>&1 | parse)
[ -n "$TABLE" ] || die "no POWER_MODEL entries in nvpmodel.conf or in nvpmodel -p --verbose"
name_of() { echo "$TABLE" | awk -v i="$1" '$1 == i { print $2; exit }'; }
id_of() { echo "$TABLE" | awk -v m="$1" '$1 == m || $2 == m { print $1; exit }'; }
current() { nvpmodel -q 2>/dev/null | grep -E '^[0-9]+$' | tail -n 1; }

IDS=
for m in $WANT; do
  i=$(id_of "$m"); [ -n "$i" ] || die "unknown mode $m; this device has (id name): $(echo $TABLE)"
  case " $IDS " in *" $i "*) ;; *) IDS="$IDS $i" ;; esac
done
START=$(current)
[ -n "$START" ] && [ -n "$(name_of "$START")" ] || die "cannot read the current power mode with nvpmodel -q"

plan() {  # path of the engine of model $1, precision $2 (int8_locked/ is the folder written by int8_locked.sh)
  for f in "$DIR/engine_$1_$2.plan" "$DIR/int8_locked/engine_$1_$2.plan"; do [ -f "$f" ] && { echo "$f"; return 0; }; done
  return 1
}
[ -f "$DIR/trt_g.py" ] && [ -f "$DIR/test_x.npy" ] || die "no trt_g.py or test_x.npy in $DIR"
ENGINES=
for m in $MODELS; do
  plan $m fp16 >/dev/null || die "missing engine_${m}_fp16.plan in $DIR"
  ENGINES="$ENGINES $m:fp16"
  plan $m int8 >/dev/null && ENGINES="$ENGINES $m:int8"
done

if [ $DRY = 1 ]; then
  echo "DRY RUN: nothing is changed or written."
  echo "starting mode (restored at the end): $START $(name_of "$START")"
  for i in $IDS; do echo "measure mode: $i $(name_of "$i")   (sudo nvpmodel -m $i; skipped if it asks for a reboot)"; done
  echo "per mode: 30 s idle, then each engine: 200 warm-up + 2000 timed + 30 s continuous, tegrastats 1 s, 10 s pause"
  echo "before each measurement: wait for tj < $TJMAX C, at most $TJWAIT s"
  echo "engines:$ENGINES"
  echo "then, in the starting mode: $LONG min continuous efficientvit_b0 fp16"
  echo "results: $DIR/power_modes_<date>_<time>/"
  exit 0
fi

set_mode() { echo no | sudo -n nvpmodel -m "$1" 2>&1; }   # "no" answers a reboot question; "yes" is never sent
restore() {
  # after any switch the start mode is set again: an interrupted nvpmodel could leave -q reporting it already
  [ $TOUCHED = 0 ] && [ "$(current)" = "$START" ] || log "sudo nvpmodel -m $START -> $(set_mode "$START")"
  if [ "$(current)" = "$START" ]; then TOUCHED=0; log "power mode verified: starting mode $START $(name_of "$START")"
  else log "ERROR: RESTORE FAILED. Run by hand: sudo nvpmodel -m $START"; return 1; fi
}
switch() {  # to mode $1; returns 1 and says why if it cannot be set without a reboot
  [ "$(current)" = "$1" ] && return 0
  TOUCHED=1; out=$(set_mode "$1"); log "sudo nvpmodel -m $1 -> $out"
  if printf '%s\n' "$out" | grep -qi reboot; then
    log "SKIPPED mode $1 $(name_of "$1"): nvpmodel asks for a reboot"
    log "sudo nvpmodel -m $START -> $(set_mode "$START")"   # drops whatever the refused request may have left
    return 1
  fi
  [ "$(current)" = "$1" ] || { log "SKIPPED mode $1 $(name_of "$1"): not applied"; return 1; }
}
cpus() {  # read-only: CPUs each running container may use (a mode with fewer cores might leave this reduced)
  for c in $(docker ps -q); do
    p=$(docker inspect -f '{{.State.Pid}}' "$c"); echo "$c $(grep Cpus_allowed_list "${PROC:-/proc}/$p/status")"
  done
}
fresh() { python3 "$HERE/release_cache.py" "$DIR" "$HOME/int8_eval" 2>> "$OUT/cache.log"; }   # memory is shared by CPU and GPU: drop the cached copy of my files
tstart() { tegrastats --interval 1000 --logfile "$1" >/dev/null 2>&1 & TP=$!; }
tstop() { kill "$TP" 2>/dev/null; wait "$TP" 2>/dev/null; TP=; }
wait_tj() {  # wait until the junction temperature is below TJMAX, for at most TJWAIT s
  t0=$(date +%s)
  while :; do
    rm -f "$OUT/tj.tmp"; tstart "$OUT/tj.tmp"
    n=0; while [ ! -s "$OUT/tj.tmp" ] && [ $n -lt 10 ]; do sleep 1; n=$((n + 1)); done
    tstop
    t=$(sed -n 's/.* tj@\([0-9.]*\)C.*/\1/p' "$OUT/tj.tmp" 2>/dev/null | tail -n 1)
    [ -n "$t" ] || die "cannot read tj from tegrastats"
    awk -v t="$t" -v m="$TJMAX" 'BEGIN { exit !(t + 0 < m + 0) }' && break
    [ $(($(date +%s) - t0)) -lt "$TJWAIT" ] || { log "WARNING: tj $t C not below $TJMAX C after $TJWAIT s; measuring anyway"; break; }
    sleep 10
  done
  log "tj before measurement: $t C"
}

(cd "$DIR" && PYTHONDONTWRITEBYTECODE=1 python3 -c "import numpy, trt_g") || die "python3 cannot import trt_g (tensorrt, numpy)"
sudo -n nvpmodel -q >/dev/null 2>&1 || sudo -v || die "sudo is needed for nvpmodel -m"
OUT=$DIR/power_modes_$(date +%Y%m%d_%H%M%S)
mkdir "$OUT" && mkdir "$OUT/work" "$OUT/long" || die "cannot create $OUT"
LOG=$OUT/log.txt
for e in $ENGINES; do
  ln -s "$(plan ${e%:*} ${e#*:})" "$OUT/work/engine_${e%:*}_${e#*:}.plan"
  ln -sf "$DIR/test_x.npy" "$OUT/work/test_${e%:*}.npy"
done

cleanup() {
  rc=$?
  trap '' INT TERM HUP     # a second Ctrl-C must not cut the restore short
  [ -n "$TP" ] && kill "$TP" 2>/dev/null
  restore || rc=1
  [ -n "$KEEP" ] && kill "$KEEP" 2>/dev/null
  cpus > "$OUT/container_cpus_after.txt" 2>&1
  cmp -s "$OUT/container_cpus_before.txt" "$OUT/container_cpus_after.txt" ||
    log "WARNING: running containers or their allowed CPUs differ from before: compare $OUT/container_cpus_*.txt"
  log "end, exit status $rc"
  exit "$rc"
}
trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM; trap 'exit 129' HUP
# sudo forgets the password after some minutes: refresh it so the restore never stalls at a prompt.
( while kill -0 $$ 2>/dev/null; do sudo -n -v; sleep 20; done ) </dev/null >/dev/null 2>&1 & KEEP=$!

log "starting mode: $START $(name_of "$START"); engines:$ENGINES"
nvpmodel -q > "$OUT/nvpmodel_start.txt" 2>&1
docker ps --format '{{.Names}}' > "$OUT/containers_running.txt" 2>&1
cpus > "$OUT/container_cpus_before.txt" 2>&1

for id in $IDS; do
  switch "$id" || continue
  d=$OUT/mode_${id}_$(name_of "$id"); mkdir "$d" || die "cannot create $d"
  log "measuring mode $id $(name_of "$id")"
  nvpmodel -q > "$d/nvpmodel.txt" 2>&1
  wait_tj; tstart "$d/tegrastats_idle.log"; sleep 30; tstop
  for e in $ENGINES; do
    m=${e%:*}; p=${e#*:}
    attempt=1   # not n: wait_tj uses n, and the variables of sh are global
    while :; do   # CUDA start-up can fail for lack of free memory; each attempt gets a new power log
      fresh; wait_tj; : > "$d/tegrastats_${m}_$p.log"; tstart "$d/tegrastats_${m}_$p.log"
      (cd "$OUT/work" && python3 "$DIR/trt_g.py" bench $m $p 200 2000 30) >> "$d/results.jsonl" 2>> "$d/err.log"; rc=$?; tstop
      [ $rc = 0 ] && break
      [ $attempt -lt ${ATTEMPTS:-4} ] || { log "FAILED bench $m $p (see $d/err.log)"; FAILS=$((FAILS + 1)); break; }
      log "bench $m $p: attempt $attempt failed, trying again"; attempt=$((attempt + 1)); sleep 20
    done
    sleep 10
  done
done

restore || die "cannot return to the starting mode"
fresh; wait_tj
log "long run: $LONG min, efficientvit_b0 fp16"
tstart "$OUT/long/tegrastats_long.log"
(cd "$OUT/work" && python3 "$HERE/long_bench.py" "$DIR" efficientvit_b0 fp16 "$LONG") > "$OUT/long/windows.jsonl" 2>> "$OUT/long/err.log" ||
  { log "FAILED long run (see $OUT/long/err.log)"; FAILS=$((FAILS + 1)); }
tstop
python3 "$HERE/summarize_power.py" "$OUT" || FAILS=$((FAILS + 1))
log "results in $OUT ($FAILS failures)"
[ $FAILS = 0 ] || exit 1
