"""Run a named batch of members through the nested protocol (outer LODO + inner 5-fold), checkpointing scores.

Run: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nohup python research/t3_ensemble/run_batch.py --batch refs > log &
Every finished (direction, seed, part) unit is one line in results/logs/<batch>_units.log; finished units are
skipped on re-run, so partial work survives an interruption.
"""
import argparse
import time

import ens_core as E
import batches

ap = argparse.ArgumentParser()
ap.add_argument("--batch", required=True)
ap.add_argument("--seeds", default="0")
ap.add_argument("--nseeds", type=int, default=3)
ap.add_argument("--jobs", type=int, default=6)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--no-inner", action="store_true")
ap.add_argument("--save-models", action="store_true")
a = ap.parse_args()
ms = batches.get(a.batch)
log = E.OUT / "logs" / f"{a.batch}_units.log"
log.parent.mkdir(parents=True, exist_ok=True)
t0 = time.time()
print(f"batch {a.batch}: {len(ms)} members {[m.name for m in ms]}", flush=True)
E.run_members(ms, seeds=[int(s) for s in a.seeds.split(",")], n_seeds=a.nseeds, inner=not a.no_inner,
              jobs=a.jobs, threads=a.threads, save_models=a.save_models, log=log)
print(f"batch {a.batch} done in {time.time() - t0:.0f}s", flush=True)
