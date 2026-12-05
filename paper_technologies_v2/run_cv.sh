#!/bin/sh
# usage: run_cv.sh <container-name> [cv_grouped.py args]  -- train folder is mounted read-only; no test folder is mounted
N=$1; shift
docker run --rm --name $N --gpus all --ulimit nofile=1048576:1048576 --shm-size 16g -u $(id -u):$(id -g) -e HOME=/tmp -e HF_HOME=/w/hf \
  -v $HOME/all_locked:/w -v $HOME/all_locked/split_out/train:/data/train:ro -w /w --entrypoint python \
  derms-r-train:cuda cv_grouped.py --train_dir /data/train "$@"
