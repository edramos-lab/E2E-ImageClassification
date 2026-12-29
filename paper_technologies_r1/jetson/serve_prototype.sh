#!/bin/sh
# J3: the locked EfficientViT-B0 (seed 42) in the serving path of the prototype, measured end to end on one device.
# Two temporary containers of this script (names r1-e2e-*, ports on 127.0.0.1 only, own model folder, own database):
#   r1-e2e-triton  the server image of the prototype; r1-e2e-api  the inference API of the prototype, pointed at it.
# The running services are neither used, stopped, nor reconfigured; their state is compared before and after.
# Backends: "trt" = FP16 engine built with the TensorRT of the server image (engines of the host do not load there),
#           "ort" = the ONNX file with ONNX Runtime, the backend that the prototype uses at present.
# usage: serve_prototype.sh DIR [TEST_DIR]     DIR holds efficientvit_b0.onnx, best.pt, test_predictions.csv
#        serve_prototype.sh --dry-run DIR [TEST_DIR]     checks only
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
DRY=0; [ "${1:-}" = --dry-run ] && { DRY=1; shift; }
[ $# -ge 1 ] || { echo "usage: serve_prototype.sh [--dry-run] DIR [TEST_DIR]" >&2; exit 2; }
DIR=$(cd "$1" && pwd) || exit 2
TEST=$(cd "${2:-$HOME/int8_eval/test}" && pwd) || exit 2
TIMG=${TIMG:-nvcr.io/nvidia/tritonserver:24.12-py3-igpu}; AIMG=${AIMG:-client-inference-api:latest}
B=r1-e2e-build; T=r1-e2e-triton; A=r1-e2e-api; HTTP=18000; METRICS=18002; API=18080; NEED=${NEED:-2000}
LOG=/dev/null; FAILS=0
# Given explicitly: without a command this image starts another program (the federated learning client), not the API.
APICMD="python3 -m uvicorn client.app.inference.api:app --host 0.0.0.0 --port 8080"

log() { printf '%s %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }
die() { log "ERROR: $*" >&2; exit 1; }
available() { awk '/^MemAvailable/ { print int($2 / 1024) }' "${MEMINFO:-/proc/meminfo}"; }
fresh() { python3 "$HERE/release_cache.py" "$DIR" "$HOME/int8_eval" 2>/dev/null || :; }   # drops only the cached copy of my files
others() { docker ps --format '{{.Names}}' | grep -v '^r1-e2e-' | sort | while read -r c; do docker inspect -f '{{.Name}} {{.State.StartedAt}} {{.RestartCount}}' "$c"; done; }

for f in efficientvit_b0.onnx best.pt test_predictions.csv; do [ -f "$DIR/$f" ] || die "missing $DIR/$f"; done
n=$(find "$TEST" -type f -name '*.jpg' | wc -l); [ "$n" -eq 325 ] || die "$TEST has $n JPG images, expected 325"
python3 -c 'import numpy, PIL' || die "the client needs numpy and Pillow"
for i in "$TIMG" "$AIMG"; do docker image inspect "$i" >/dev/null 2>&1 || die "image $i is not on this device (nothing is downloaded)"; done
for p in $HTTP $METRICS $API; do ss -ltn 2>/dev/null | grep -q ":$p[[:space:]]" && die "port $p is in use"; done
pgrep -f '(trt_g|long_bench)\.py' >/dev/null 2>&1 && die "another measurement is running on this device"
docker ps -a --format '{{.Names}}' | grep -q '^r1-e2e-' && die "a container r1-e2e-* exists already"
m=$(available); log "memory available: $m MB (needed: $NEED)"
[ "$m" -ge "$NEED" ] || die "not enough free memory; nothing was started"
[ $DRY = 1 ] && { log "dry run: all checks passed, nothing was started"; exit 0; }

OUT=$DIR/prototype_$(date +%Y%m%d_%H%M%S)
mkdir "$OUT" && mkdir -p "$OUT/models/trt/1" "$OUT/models/ort/1" "$OUT/client" || die "cannot create $OUT"
LOG=$OUT/log.txt
others > "$OUT/services_before.txt" 2>&1
nvpmodel -q > "$OUT/nvpmodel.txt" 2>&1; log "power mode: $(tr '\n' ' ' < "$OUT/nvpmodel.txt")"
for i in "$TIMG" "$AIMG"; do log "image $i: $(docker image inspect -f '{{.Id}}' "$i")"; done
log "image of the API that is in use on this device: $(docker inspect -f '{{.Image}}' client-inference-api-1 2>&1)"
cleanup() {
  rc=$?; trap '' INT TERM HUP
  for c in $A $T; do docker logs "$c" > "$OUT/$c.log" 2>&1; docker stop -t 10 "$c" >/dev/null 2>&1; done
  docker rm -f $B >/dev/null 2>&1
  i=0; while docker ps -a --format '{{.Names}}' | grep -q '^r1-e2e-' && [ $i -lt 10 ]; do sleep 1; i=$((i + 1)); done   # --rm works in the background
  others > "$OUT/services_after.txt" 2>&1
  if cmp -s "$OUT/services_before.txt" "$OUT/services_after.txt"; then log "the other services are unchanged (same start times and restart counts)"
  else log "WARNING: a service differs from before: compare $OUT/services_*.txt"; rc=1; fi
  docker ps -a --format '{{.Names}}' | grep '^r1-e2e-' | while read -r c; do log "WARNING: my container $c is still there"; done
  log "end, exit status $rc"; exit "$rc"
}
trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM; trap 'exit 129' HUP

# ---------- model folders. The ONNX file was exported with batch size 1, so the shapes are complete and there is no batching.
cp "$DIR/efficientvit_b0.onnx" "$OUT/models/ort/1/model.onnx" || die "cannot copy the model"
for k in trt ort; do
  b=tensorrt; [ $k = ort ] && b=onnxruntime
  printf 'name: "%s"\nbackend: "%s"\nmax_batch_size: 0\ninput [ { name: "input" data_type: TYPE_FP32 dims: [ 1, 3, 224, 224 ] } ]\noutput [ { name: "output" data_type: TYPE_FP32 dims: [ 1, 4 ] } ]\ninstance_group [ { count: 1 kind: KIND_GPU } ]\n' $k $b > "$OUT/models/$k/config.pbtxt"
done
log "building the FP16 engine with trtexec of the server image"; fresh
docker create --name $B --runtime nvidia --network none --oom-score-adj 1000 -v "$DIR/efficientvit_b0.onnx:/in/model.onnx:ro" --entrypoint /usr/src/tensorrt/bin/trtexec "$TIMG" \
  --onnx=/in/model.onnx --fp16 --saveEngine=/tmp/model.plan --skipInference >/dev/null || die "cannot create the build container"
docker start -a $B > "$OUT/trtexec.log" 2>&1 || die "trtexec failed (see $OUT/trtexec.log)"
docker cp $B:/tmp/model.plan "$OUT/models/trt/1/model.plan" && docker rm $B >/dev/null || die "cannot take the engine out of the container"
log "engine: $(wc -c < "$OUT/models/trt/1/model.plan") bytes"

# ---------- my server and my copy of the API (they share one network namespace, so the API finds the server on localhost)
fresh
docker run -d --rm --name $T --runtime nvidia --oom-score-adj 1000 --shm-size 256m -p 127.0.0.1:$HTTP:8000 -p 127.0.0.1:$METRICS:8002 -p 127.0.0.1:$API:8080 \
  -v "$OUT/models:/models:ro" "$TIMG" tritonserver --model-repository=/models --model-control-mode=explicit --log-verbose=0 >/dev/null || die "cannot start the server"
# The code of the API was updated inside the container after its image was built, so the version in use is copied from there (this only reads).
docker cp client-inference-api-1:/app/client/app/inference/api.py "$OUT/api.py" >/dev/null || die "cannot read the code of the API"
log "code of the API: $(sha256sum "$OUT/api.py" | cut -c1-16)"
# The API prepares the tensors on the CPU and in the prototype it moves its own copy of the model to the CPU while the server works, so it gets no GPU here.
docker run -d --rm --name $A --runtime nvidia --network container:$T --oom-score-adj 1000 -e CUDA_VISIBLE_DEVICES= -e TRITON_URL=http://127.0.0.1:8000 -e MODEL_NAME=efficientvit_b0 \
  -e MODEL_PATH=/m/none.pt -e INFERENCE_DB_PATH=/tmp/inference_log.db -v "$OUT/api.py:/app/client/app/inference/api.py:ro" \
  -v "$DIR/best.pt:/m/ALL_efficientvit_b0_seed42.pt:ro" "$AIMG" $APICMD >/dev/null || die "cannot start the API"
answers() { i=0; while [ $i -lt "${WAIT:-90}" ]; do curl -fsS -m 5 "$1" >/dev/null 2>&1 && return 0; i=$((i + 1)); sleep 2; done; return 1; }
answers http://127.0.0.1:$HTTP/v2/health/ready || die "the server does not answer"
answers http://127.0.0.1:$API/health || die "the API does not answer"
# The locked models were trained without ImageNet normalization; the API applies it unless it is told not to.
curl -fsS -m 120 -H 'Content-Type: application/json' -d '{"model_name": "efficientvit_b0", "model_path": "/m/ALL_efficientvit_b0_seed42.pt", "num_classes": 4, "normalize": false, "class_names": ["Benign", "Malignant_Pre-B", "Malignant_Pro-B", "Malignant_early_Pre-B"]}' \
  http://127.0.0.1:$API/model/load > "$OUT/api_model.json" || die "the API could not load the checkpoint"
log "server and API ready; memory available: $(available) MB"

load() {  # load <model>: CUDA start-up can fail for lack of free memory while the file cache is large, and works on another attempt
  i=1; while :; do
    fresh; curl -fsS -m 180 -X POST http://127.0.0.1:$HTTP/v2/repository/models/$1/load >> "$OUT/load.log" 2>&1 && curl -fsS -m 5 http://127.0.0.1:$HTTP/v2/models/$1/ready >/dev/null 2>&1 && return 0
    [ $i -lt "${ATTEMPTS:-4}" ] || return 1; log "loading $1: attempt $i failed, trying again"; i=$((i + 1)); sleep 10
  done
}
client() {  # client <model> <name of the run> <more options>; the warm-up reads every image once, so that all paths take the files from the cache
  k=$1; o=$2; shift 2
  python3 "$HERE/end_to_end.py" --data "$TEST" --csv "$DIR/test_predictions.csv" --url http://127.0.0.1:$HTTP --model "$k" --network same-host --reps "${REPS:-3}" --warmup "${WARM:-325}" --out "$OUT/client/$o" "$@" > "$OUT/client/$o.out" 2>&1 ||
    { log "FAILED client run $o (see $OUT/client/$o.out)"; FAILS=$((FAILS + 1)); }
}
for k in trt ort; do
  load $k || { log "FAILED to load $k (see $OUT/load.log and $T.log)"; FAILS=$((FAILS + 1)); continue; }
  log "backend $k: requests to the server and to the API"
  client $k $k --app-url http://127.0.0.1:$API --app-route "/predict/triton?model_name=$k" --app-file-field file --app-label-field class_index
  log "backend $k: the same requests with the times of the server"
  client $k ${k}_server_times --metrics-url http://127.0.0.1:$METRICS/metrics
  curl -fsS -m 30 -X POST http://127.0.0.1:$HTTP/v2/repository/models/$k/unload >> "$OUT/load.log" 2>&1
done
docker exec $A python3 -c 'import sqlite3; print(sqlite3.connect("/tmp/inference_log.db").execute("select count(*) from inference_log").fetchone()[0])' > "$OUT/api_records.txt" 2>&1
log "results in $OUT ($FAILS failures)"
[ $FAILS = 0 ] || exit 1
