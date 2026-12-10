#!/bin/bash
# Sequential queue, bounded parallelism (<= ~16 threads at a time). Re-runs skip finished units.
cd /home/elhussienawad/HAR
PY=.venv/bin/python
R=research/t3_ensemble
while pgrep -f "batch xgb1 " > /dev/null; do sleep 10; done
for b in svmdiv svmbag; do
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 $PY $R/run_batch.py --batch $b --seeds 0 --nseeds 3 --jobs 8 --threads 2 >> $R/results/logs/queue2.out 2>&1
done
for b in xgb3 xgb4 xgb2 xgb5; do
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 XGB_THREADS=4 $PY $R/run_batch.py --batch $b --seeds 0 --nseeds 3 --jobs 4 --threads 4 >> $R/results/logs/queue2.out 2>&1
done
echo QUEUE2 DONE >> $R/results/logs/queue2.out
