#!/bin/bash
cd /home/elhussienawad/HAR
PY=.venv/bin/python
R=research/t3_ensemble
for b in xgb2 xgb5; do
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 XGB_THREADS=4 $PY $R/run_batch.py --batch $b --seeds 0 --nseeds 3 --jobs 4 --threads 4 >> $R/results/logs/queue5.out 2>&1
done
echo QUEUE5 DONE >> $R/results/logs/queue5.out
