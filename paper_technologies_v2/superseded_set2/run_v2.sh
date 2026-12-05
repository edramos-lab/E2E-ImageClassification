#!/bin/sh
# Retrain the 8 architectures x 3 seeds at the frozen configuration (selection.json, rstar.json) into runs_v2/.
# runs/ (the first locked models) is left untouched. Skips finished runs of runs_v2/ only.
cd $HOME/all_locked
mkdir -p runs_v2 logs_v2
for S in 42 43 44; do
  for M in efficientnet_b0 efficientvit_b0 xception41 convnextv2_tiny swin_tiny_patch4_window7_224 inception_v4 nextvit_base deit3_base_patch16_224; do
    [ -f runs_v2/$M/seed$S/test_result.json ] && continue
    docker run --rm --name allv2_${M}_$S --gpus all --ulimit nofile=1048576:1048576 --shm-size 16g -u $(id -u):$(id -g) -e HOME=/tmp -e HF_HOME=/w/hf \
      -v $HOME/all_locked:/w -w /w --entrypoint python derms-r-train:cuda train_locked_v2.py --model $M --seed $S > logs_v2/${M}_seed$S.log 2>&1 || echo "FAILED $M $S" >> logs_v2/failed.txt
  done
done
echo finished > logs_v2/ALL_DONE
