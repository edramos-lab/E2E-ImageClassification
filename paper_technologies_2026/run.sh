#!/bin/sh
# usage: run.sh <model> <seed> [extra args]   (runs inside the training image, one GPU)
M=$1; S=$2; shift 2
docker run --rm --gpus all --shm-size 16g -u $(id -u):$(id -g) -e HOME=/tmp -e HF_HOME=/w/hf \
  -v $HOME/all_locked:/w -w /w --entrypoint python derms-r-train:cuda train_locked.py --model $M --seed $S "$@"
