#!/bin/bash
cd /home/elhussienawad/HAR
PY=.venv/bin/python
R=research/t3_ensemble
while ! grep -q "QUEUE5 DONE" $R/results/logs/queue5.out; do sleep 10; done
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 XGB_THREADS=4 $PY $R/run_batch.py --batch confirm_xgb3 --seeds 0,1,2 --nseeds 10 --jobs 4 --threads 4 >> $R/results/logs/queue6.out 2>&1
echo QUEUE6 DONE >> $R/results/logs/queue6.out
