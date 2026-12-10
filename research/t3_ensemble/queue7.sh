#!/bin/bash
cd /home/elhussienawad/HAR
R=research/t3_ensemble
while ! grep -q "QUEUE6 DONE" $R/results/logs/queue6.out 2>/dev/null; do sleep 10; done
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 XGB_THREADS=3 .venv/bin/python $R/final_fit.py --xgb xgb_d4_n500 --jobs 5 > $R/results/logs/final_fit.out 2>&1
echo FINAL DONE >> $R/results/logs/final_fit.out
