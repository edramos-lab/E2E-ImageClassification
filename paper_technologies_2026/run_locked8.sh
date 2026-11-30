#!/bin/sh
# Locked (seed 42) models on the Jetson Orin Nano: TensorRT build, parity on the 325 test images, latency, power.
# Protocol: batch 1, input resident on the GPU, 200 warm-up + 2000 timed inferences, then 30 s sustained with
# tegrastats at 1 s. nvpmodel is not changed. Idle baseline recorded first.
cd $HOME/int8_eval/locked8; mkdir -p out; cp ../all8/trt_g.py .
nvpmodel -q > out/nvpmodel.txt 2>&1
docker ps --format "{{.Names}}" > out/containers_running.txt
tegrastats --interval 1000 --logfile out/tegrastats_idle.log & TP=$!; sleep 30; kill $TP; wait $TP 2>/dev/null
for M in efficientvit_b0 efficientnet_b0 xception41 convnextv2_tiny swin_tiny_patch4_window7_224 inception_v4 nextvit_base deit3_base_patch16_224; do
  ln -sf test_x.npy test_$M.npy
  PRECS="fp32 fp16"; [ $M = efficientvit_b0 ] && { ln -sf calib_x.npy calib_$M.npy; PRECS="fp32 fp16 int8"; }
  for P in $PRECS; do
    if [ ! -f engine_${M}_$P.plan ]; then
      timeout 3300 python3 trt_g.py build $M $P >> out/results_raw.jsonl 2>> out/build_err.log || { echo "build $M $P" >> out/fail.log; continue; }
    fi
    python3 trt_g.py eval $M $P >> out/results_raw.jsonl 2>> out/err.log || echo "eval $M $P" >> out/fail.log
    tegrastats --interval 1000 --logfile out/tegrastats_${M}_$P.log & TP=$!
    python3 trt_g.py bench $M $P 200 2000 30 >> out/results_raw.jsonl 2>> out/err.log || echo "bench $M $P" >> out/fail.log
    kill $TP; wait $TP 2>/dev/null; sleep 10
  done
  echo $M >> out/DONE_MODELS
done
echo done > out/ALL_DONE
