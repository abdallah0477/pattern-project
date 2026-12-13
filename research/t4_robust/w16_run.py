"""PREREG addendum 16, units only: (B) F5'/F7' re-score of C_ens, R0, MIX2, LG_m_cv; (D) C3inv, C3spec (full + LOFO).
python w16_run.py [jobs]   (analysis: w16_analyse.py; F10 is NOT scored here)"""
import hashlib
import os
import sys
import time

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
from joblib import Parallel, delayed  # noqa: E402

from t4h import HERE, unit, units_for  # noqa: E402

J = int(sys.argv[1]) if len(sys.argv) > 1 else 6
S = (0, 1, 2)
print("PREREG sha256", hashlib.sha256((HERE / "PREREG.md").read_bytes()).hexdigest(), flush=True)
print("corrupt.py sha256", hashlib.sha256((HERE / "corrupt.py").read_bytes()).hexdigest(), flush=True)
todo = [(c, "ens", d, None, i, "fix") for c in ("C_ens", "R0", "MIX2", "LG_m_cv") for i in S for d in ("A->B", "B->A")]
todo += units_for("C3inv", "ens", "w16", S) + units_for("C3spec", "ens", "w16", S)
print(len(todo), "units", flush=True)
t0 = time.time()
for k, r in enumerate(Parallel(n_jobs=J, return_as="generator_unordered")(delayed(unit)(*u) for u in todo)):
    print(f"[{k + 1}/{len(todo)}] {time.time() - t0:.0f}s {r}", flush=True)
