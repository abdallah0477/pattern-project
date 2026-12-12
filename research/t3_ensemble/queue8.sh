#!/bin/bash
# Chi-squared SVM screening (seed 0, 3 stress seeds, inner + outer) + reference RBF-SVM rerun (score cache was pruned).
# Units run one at a time; the chi2 distance computations use CHI2_JOBS processes (memory: one 14k x 14k matrix at a time).
cd /home/elhussienawad/HAR
PY=.venv/bin/python
R=research/t3_ensemble
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 $PY $R/run_batch.py --batch chi2_ref --seeds 0 --nseeds 3 --jobs 4 --threads 4 >> $R/results/logs/chi2.out 2>&1
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CHI2_JOBS=8 $PY $R/run_batch.py --batch chi2 --seeds 0 --nseeds 3 --jobs 1 --threads 2 >> $R/results/logs/chi2.out 2>&1
echo QUEUE8 DONE >> $R/results/logs/chi2.out
