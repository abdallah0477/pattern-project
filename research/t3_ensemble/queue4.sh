#!/bin/bash
cd /home/elhussienawad/HAR
PY=.venv/bin/python
R=research/t3_ensemble
while pgrep -f "batch confirm_misc " > /dev/null; do sleep 10; done
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY $R/run_batch.py --batch confirm_spec --seeds 0,1,2 --nseeds 10 --jobs 5 --threads 1 >> $R/results/logs/queue4.out 2>&1
echo QUEUE4 DONE >> $R/results/logs/queue4.out
