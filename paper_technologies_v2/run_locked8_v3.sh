#!/bin/sh
# Locked (v3, seed 42) models on the Jetson Orin Nano: TensorRT build, parity on the 325 test images, latency, power;
# then the PyTorch and ONNX Runtime baselines. Same protocol as run_locked8.sh of the first locked set: batch 1, input resident on the
# GPU, 200 warm-up + 2000 timed inferences, 30 s sustained with tegrastats at 1 s; nvpmodel unchanged; idle baseline first.
# DeiT-III runs as deit_u17 (explicit-attention export, opset 17); FP32 with OPT_LVL=1, both precisions with a 256 MB workspace.
cd $HOME/int8_eval/locked8_v3; mkdir -p out
cp deit_unfused_op17.onnx deit_u17.onnx; ln -sf logits_pt_deit3_base_patch16_224.npy logits_pt_deit_u17.npy
nvpmodel -q > out/nvpmodel.txt 2>&1
docker ps --format "{{.Names}}" > out/containers_running.txt
tegrastats --interval 1000 --logfile out/tegrastats_idle.log & TP=$!; sleep 30; kill $TP; wait $TP 2>/dev/null
for M in efficientvit_b0 efficientnet_b0 xception41 convnextv2_tiny swin_tiny_patch4_window7_224 inception_v4 nextvit_base deit_u17; do
  ln -sf test_x.npy test_$M.npy
  PRECS="fp32 fp16"; [ $M = efficientvit_b0 ] && { ln -sf calib_x.npy calib_$M.npy; PRECS="fp32 fp16 int8"; }
  for P in $PRECS; do
    EV=""; if [ $M = deit_u17 ]; then EV="WS_MB=256"; [ $P = fp32 ] && EV="OPT_LVL=1 WS_MB=256"; fi
    if [ ! -f engine_${M}_$P.plan ]; then
      env $EV timeout 3300 python3 trt_g.py build $M $P >> out/results_raw.jsonl 2>> out/build_err.log || { echo "build $M $P" >> out/fail.log; continue; }
    fi
    python3 trt_g.py eval $M $P >> out/results_raw.jsonl 2>> out/err.log || echo "eval $M $P" >> out/fail.log
    tegrastats --interval 1000 --logfile out/tegrastats_${M}_$P.log & TP=$!
    python3 trt_g.py bench $M $P 200 2000 30 >> out/results_raw.jsonl 2>> out/err.log || echo "bench $M $P" >> out/fail.log
    kill $TP; wait $TP 2>/dev/null; sleep 10
  done
  echo $M >> out/DONE_MODELS
done
echo done > out/TRT_DONE
for M in efficientvit_b0 efficientnet_b0 xception41 convnextv2_tiny swin_tiny_patch4_window7_224 inception_v4 nextvit_base deit3_base_patch16_224; do
  for B in torch ort; do
    docker run --rm --runtime nvidia -v $PWD:/w -w /w --entrypoint python3 client-inference-api bench_baselines.py $M $B 30 2>>out/baseline_err.log | grep "^{" >> out/baselines.jsonl || echo "baseline $M $B" >> out/fail_baselines.log
  done
  echo $M >> out/BASELINES_DONE_MODELS
done
echo done > out/ALL_DONE
