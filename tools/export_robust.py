"""Fit and export the robust T4 model (C_ens) to models/model_robust.pkl, and verify it. models/model.pkl is untouched.

C_ens (research/t4_robust, PREREG addenda 2-3): equal-weight soft vote of
  * RBF SVM (C=8, gamma=2^-8, input clip +-2), probabilities = softmax of its one-vs-rest scores;
  * XGBoost (depth 4, lr 0.2, 500 trees), probabilities as-is;
on RobustPreprocessor (window standardization + flag 0.25 -> KNN impute), trained on all A+B rows + augmentation
(BASE = 2 x gain/offset + noise 0.05, 1 x gain/offset + noise 0.5, + 1 x physical calibration + noise 0.05).
Augmentation is drawn per device (each with its own base offset and statistics, as in the study) and stacked.

Checks (must all be 100%):
  * RobustPreprocessor == research Prep(flag=0.25, impute='knn') on clean, corrupted and NaN rows;
  * HARModel.predict == research Ens prediction, and predict_row == predict, on clean A+B + corrupted rows.
Run from the repo root: python tools/export_robust.py
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research/t4_robust"), str(ROOT / "research/t3_models")]

from corrupt import FAMS, SEALED, corrupt, ref_stats  # noqa: E402
from feat import base_offset  # noqa: E402
from prep import Prep  # noqa: E402
from t4h import COMBOS, Ens, build_train  # noqa: E402

from src.data import load_device  # noqa: E402
from src.robust_prep import RobustPreprocessor  # noqa: E402
from src.runtime import HARModel, Identity, Softmax, SVMScorer, XGBScorer  # noqa: E402

SEED = 2468
OUT = ROOT / "models/model_robust.pkl"
recipe, pkw, _ = COMBOS["C_ens"]
assert pkw == {"flag": 0.25, "impute": "knn"}, pkw

XA, yA = load_device("A")
XB, yB = load_device("B")
t0 = time.time()
# build_train's last argument is "the TEST device is A"; training device A -> False, B -> True
XaA, yaA = build_train(XA, yA, recipe, None, SEED, False)
XaB, yaB = build_train(XB, yB, recipe, None, SEED + 1, True)
Xa, ya = np.vstack([XaA, XaB]), np.concatenate([yaA, yaB])
X, y = np.vstack([XA, XB]), np.concatenate([yA, yB])
print(f"training rows {len(Xa)} (A {len(XaA)}, B {len(XaB)})", flush=True)

rp = RobustPreprocessor(flag=0.25).fit(Xa, X_orig=X)
ref = Prep(**pkw).fit(Xa, X_orig=X)
Za = rp.transform(Xa)
ens = Ens().fit(Za, ya)
print(f"fitted in {time.time() - t0:.0f}s", flush=True)

f = ens.svm.fast
model = HARModel(
    preps={"robust": rp},
    members=[("robust", SVMScorer(f.gamma, f.sv, f.W, f.b, ens.svm.clip), Softmax()),
             ("robust", XGBScorer(ens.xgb.m.get_booster(), 500, None), Identity())],
    weights=[0.5, 0.5], warmup_row=XA[0],
    meta={"config": "C_ens: equal-weight SVM + XGB on E2 (calibration aug) + E3 (flag -> KNN impute)",
          "trained_on": f"devices A + B, all 7,209 labelled rows + augmentation (seed {SEED})",
          "study": "research/t4_robust (PREREG.md, results/confirm_table.md)",
          "study_metrics": {"clean": 98.16, "lofo_unseen_mean": 81.18, "sealed_F6": 95.20, "p5": 14.31}})
model.set_threads(1)

# ---- verification rows: clean A+B + every corruption family (incl. NaN / spikes) on 300-row slices
rng = np.random.default_rng(0)
parts = []
for k, fam in enumerate(FAMS + [SEALED]):
    for dev, Xd in (("A", XA), ("B", XB)):
        idx = rng.choice(len(Xd), 150, replace=False)
        isA = dev == "A"
        parts.append(corrupt(Xd[idx], fam, 2 + k % 3, 7, ref_stats(XB if isA else XA), base_offset(isA)))
Xc = np.vstack(parts)
for tag, M in [("clean A+B", X), ("corrupted", Xc)]:
    zr, zp = rp.transform(M), ref.transform(M)
    assert np.allclose(zr, zp, atol=1e-12, rtol=0), f"preprocessor mismatch on {tag}: {np.abs(zr - zp).max()}"
    want = ens.predict(zp)
    bat = model.predict(M)
    t = time.perf_counter()
    row = np.array([model.predict_row(x) for x in M])
    dt = (time.perf_counter() - t) / len(M) * 1e3
    print(f"{tag:10s} n={len(M):5d}  prep==research  model==research {np.mean(bat == want):.4%}  "
          f"row==batch {np.mean(row == bat):.4%}  {dt:.2f} ms/row", flush=True)
    assert (bat == want).all() and (row == bat).all(), tag
print(f"train accuracy (A+B, in-sample, not an estimate): {np.mean(model.predict(X) == y):.4%}")

with open(OUT, "wb") as fh:
    pickle.dump(model, fh, protocol=pickle.HIGHEST_PROTOCOL)
print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:.1f} MB)")
