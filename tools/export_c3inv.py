"""Export the adopted T4 model C3inv (PREREG addendum 16) as a lean runtime model.

C3inv = mean of three probability vectors:
  SVM  (C_ens recipe: E2 calibration augmentation, flag -> KNN prep, softmax of OvR scores)
  XGB  (same prep, 500 rounds, exported to numpy arrays)
  XGB_inv on axis-permutation / sign-invariant features computed from its own per-row standardization
          (family x type windows, NO flag, KNN for missing cells), exported to numpy arrays.
Trained on devices A + B (all 7,209 labelled rows + augmentation, seed 2468), exactly like tools/export_robust.py.

Checks before writing: both runtime preprocessors equal the research Prep on clean and corrupted rows (1e-12),
runtime labels == research Ens3 labels on every row, and predict_row == batch predict.
usage: python tools/export_c3inv.py [out.pkl]   (default models/model_c3inv.pkl)
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research/t4_robust"), str(ROOT / "research/t3_models")]

from corrupt import FAMS, SEALED, corrupt, ref_stats  # noqa: E402
from feat import base_offset  # noqa: E402
from prep import Prep  # noqa: E402
from t4h import COMBOS, Ens3, build_train  # noqa: E402

from src.data import load_device  # noqa: E402
from src.robust_prep import RobustPreprocessor  # noqa: E402
from src.runtime import HARModel, Identity, InvariantXGBScorer, NumpyXGBScorer, Softmax, SVMScorer  # noqa: E402

SEED = 2468
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models/model_c3inv.pkl"
recipe, pkw, extra = COMBOS["C3inv"]
assert pkw == {"flag": 0.25, "impute": "knn"} and extra == {"ens3": "inv"}, (pkw, extra)

XA, yA = load_device("A")
XB, yB = load_device("B")
t0 = time.time()
XaA, yaA = build_train(XA, yA, recipe, None, SEED, False)
XaB, yaB = build_train(XB, yB, recipe, None, SEED + 1, True)
Xa, ya = np.vstack([XaA, XaB]), np.concatenate([yaA, yaB])
X, y = np.vstack([XA, XB]), np.concatenate([yA, yB])
print(f"training rows {len(Xa)}", flush=True)

# research reference model (exactly the code that was evaluated)
ref = Prep(**pkw).fit(Xa, X_orig=X)
Za = ref.transform(Xa)
m = Ens3(2.0 ** -8, "inv").fit(Za, ya, Xa, X)
print(f"fitted in {time.time() - t0:.0f}s", flush=True)

# runtime preprocessors
rp = RobustPreprocessor(flag=0.25).fit(Xa, X_orig=X)
# invariant member's prep: research Prep(windows='famtype', impute='knn', no flag) copied into the lean class;
# flag = inf disables flagging (only non-finite / |x| >= 1e3 cells become missing, as in the research Prep)
rp3 = RobustPreprocessor.__new__(RobustPreprocessor)
rp3.__dict__.update({k: v for k, v in m.p3.__dict__.items()})
rp3.flag, rp3.bank_size = np.inf, len(m.p3.bank_)
rp3.flo_ = np.zeros(len(rp3.keep_))
rp3.fhi_ = np.ones(len(rp3.keep_))

f = m.ens.svm.fast
S, M, single = m.idx
model = HARModel(
    preps={"robust": rp, "inv": rp3},
    members=[("robust", SVMScorer(f.gamma, f.sv, f.W, f.b, m.ens.svm.clip), Softmax()),
             ("robust", NumpyXGBScorer(m.ens.xgb.m.get_booster(), 500, None), Identity()),
             ("inv", InvariantXGBScorer(NumpyXGBScorer(m.x3.m.get_booster(), 500, None),
                                        S, M, single, rp3.mean_, rp3.scale_), Identity())],
    weights=[1 / 3, 1 / 3, 1 / 3], warmup_row=XA[0],
    meta={"config": "C3inv: C_ens (SVM + XGB, E2 + E3) + XGB on axis-permutation-invariant features, equal weights",
          "trained_on": f"devices A + B, all 7,209 labelled rows + augmentation (seed {SEED})",
          "study": "research/t4_robust (PREREG.md addendum 16, results/w16.md, results/w16_f10.md)",
          "study_metrics": {"clean": 97.97, "lofo_mean_F1_F5": 86.71, "p5": 54.84, "sealed_F10": 84.13}})
model.set_threads(1)

rng = np.random.default_rng(0)
parts = []
for k, fam in enumerate(FAMS + [SEALED, "F2", "F10"]):
    for dev, Xd in (("A", XA), ("B", XB)):
        idx = rng.choice(len(Xd), 150, replace=False)
        isA = dev == "A"
        parts.append(corrupt(Xd[idx], fam, 2 + k % 3, 7 + k, ref_stats(XB if isA else XA), base_offset(isA)))
Xc = np.vstack(parts)
for tag, Mx in [("clean A+B", X), ("corrupted", Xc)]:
    for nm, a, b in (("prep", rp.transform(Mx), ref.transform(Mx)), ("inv prep", rp3.transform(Mx), m.p3.transform(Mx))):
        assert np.allclose(a, b, atol=1e-12, rtol=0), f"{nm} mismatch on {tag}: {np.abs(a - b).max()}"
    want = m.predict_raw(Mx, ref.transform(Mx))
    bat = model.predict(Mx)
    t = time.perf_counter()
    row = np.array([model.predict_row(x) for x in Mx])
    dt = (time.perf_counter() - t) / len(Mx) * 1e3
    print(f"{tag:10s} n={len(Mx):5d}  preps==research  model==research {np.mean(bat == want):.4%}  "
          f"row==batch {np.mean(row == bat):.4%}  {dt:.2f} ms/row", flush=True)
    assert (bat == want).all() and (row == bat).all(), tag
print(f"train accuracy (A+B, in-sample, not an estimate): {np.mean(model.predict(X) == y):.4%}")
with open(OUT, "wb") as fh:
    pickle.dump(model, fh, protocol=pickle.HIGHEST_PROTOCOL)
print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
