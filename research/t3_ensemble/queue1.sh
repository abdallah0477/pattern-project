#!/bin/bash
# Sequential queue (bounded parallelism: <= 16 threads in total at any time).
cd /home/elhussienawad/HAR
PY=.venv/bin/python
R=research/t3_ensemble
while pgrep -f "run_batch.py --batch refs" > /dev/null; do sleep 10; done
for b in xgb1 xgb2 xgb3 xgb4 xgb5; do
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 XGB_THREADS=4 $PY $R/run_batch.py --batch $b --seeds 0 --nseeds 3 --jobs 4 --threads 4 >> $R/results/logs/queue1.out 2>&1
done
for b in svmdiv svmbag; do
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 $PY $R/run_batch.py --batch $b --seeds 0 --nseeds 3 --jobs 8 --threads 2 >> $R/results/logs/queue1.out 2>&1
done
echo QUEUE1 DONE >> $R/results/logs/queue1.out
