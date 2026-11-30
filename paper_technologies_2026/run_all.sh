#!/bin/sh
cd $HOME/all_locked
for S in 42 43 44; do
  for M in efficientnet_b0 efficientvit_b0 xception41 convnextv2_tiny swin_tiny_patch4_window7_224 inception_v4 nextvit_base deit3_base_patch16_224; do
    if [ -f runs/$M/seed$S/test_result.json ]; then continue; fi
    ./run.sh $M $S > logs/${M}_seed$S.log 2>&1 || echo "FAILED $M $S" >> logs/failed.txt
  done
done
echo finished > logs/ALL_DONE
