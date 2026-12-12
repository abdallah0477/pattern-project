"""Run T4 units in parallel.  python run.py screen R0,E1,... svm,xgb [jobs] [seeds]"""
import hashlib
import os
import sys
import time

THREADS = os.environ.get("UNIT_THREADS", "2")
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = THREADS
os.environ["XGB_THREADS"] = THREADS

from joblib import Parallel, delayed  # noqa: E402

from t4h import HERE, unit, units_for  # noqa: E402


def main():
    phase, cands, kinds = sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(",")
    jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 7
    seeds = tuple(int(s) for s in sys.argv[5].split(",")) if len(sys.argv) > 5 else (0,)
    sha = hashlib.sha256((HERE / "PREREG.md").read_bytes()).hexdigest()
    print(f"PREREG sha256 {sha}", flush=True)
    todo = []
    for c in cands:
        for k in kinds:
            if c == "E6" and k != "svm":
                continue
            todo += units_for(c, k, phase, seeds)
    # E6 / subspace units are the slowest: start them first
    todo.sort(key=lambda u: (u[0] != "E6", u[3] is not None))
    print(f"{len(todo)} units, {jobs} jobs x {THREADS} threads", flush=True)
    t0 = time.time()
    for p in Parallel(n_jobs=jobs, return_as="generator_unordered")(delayed(unit)(*u) for u in todo):
        print(f"[{time.time() - t0:7.0f}s] {p}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
