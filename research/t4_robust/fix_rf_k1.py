"""Addendum 16 (B) addition: re-score RF1 and K1 on corrected F5'/F7' (descriptive)."""
import os
import sys
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
from joblib import Parallel, delayed  # noqa: E402
from t4h import unit  # noqa: E402
todo = [(c, "ens", d, None, i, "fix") for c in ("RF1", "K1") for i in (0, 1, 2) for d in ("A->B", "B->A")]
for r in Parallel(n_jobs=int(sys.argv[1]) if len(sys.argv) > 1 else 6, return_as="generator_unordered")(delayed(unit)(*u) for u in todo):
    print(r, flush=True)
