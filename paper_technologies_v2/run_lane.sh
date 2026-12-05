#!/bin/sh
# usage: run_lane.sh <name> <cv_seed> <grid>   -- reruns (resuming) until the log says ALL DONE
N=$1; S=$2; G=$3
until grep -q "ALL DONE" cv_out/$N.log 2>/dev/null; do
  ./run_cv.sh allcv_$N --out /w/cv_out/cv_seed$S.csv --cv_seed $S --grid $G >> cv_out/$N.log 2>&1; sleep 5
done
