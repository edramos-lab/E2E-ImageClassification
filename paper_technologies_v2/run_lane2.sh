#!/bin/sh
# usage: run_lane2.sh <name> <cv_seed>  -- fold assignment <cv_seed> at the frozen configurations of selection.json; resumes until ALL DONE
N=$1; S=$2
until grep -q "ALL DONE" cv_out/$N.log 2>/dev/null; do
  ./run_cv.sh allcv_$N --out /w/cv_out/cv_seed$S.csv --cv_seed $S --config_json /w/selection.json >> cv_out/$N.log 2>&1; sleep 5
done
