"""Export the recommended final model to models/model.pkl (lean src.runtime.HARModel) and verify it.

Source: models/final_soft_platt_Jrob_SVM+XGB+SVMnoise1.0.joblib, written by research/t3_ensemble/final_fit.py
(fitted on all A+B rows + augmentation). The export copies the fitted numbers unchanged; no refitting.

Checks (must all be 100%):
  * HARModel.predict_row == DeployedModel.predict on every A+B row (clean) and on 2,000 stressed rows;
  * HARModel.predict (batch) == HARModel.predict_row on the same rows.

Run from the repo root: python tools/export_model.py
"""
import pickle
import sys
import time
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research/t3_ensemble"), str(ROOT / "research/t3_models")]

from src.data import load_device  # noqa: E402
from src.runtime import HARModel, Identity, Platt, SVMScorer, XGBScorer  # noqa: E402
from src.stress import SCEN, stress  # noqa: E402

SRC = ROOT / "models/final_soft_platt_Jrob_SVM+XGB+SVMnoise1.0.joblib"
OUT = ROOT / "models/model.pkl"

dm = joblib.load(SRC)
assert dm.rule["kind"] == "soft" and dm.rule["cal"] == "platt", dm.rule

members = []
for m, name, cal in zip(dm.members, dm.meta["member_outputs"], dm.state["cals"]):
    key = m.aug if isinstance(m.aug, str) else str(tuple(m.aug))
    if m.kind == "svm":
        f = m.fast
        scorer = SVMScorer(f.gamma, f.sv, f.W, f.b, m.clip)
    elif m.kind == "xgb":
        n = int(name.rsplit("_n", 1)[1])
        scorer = XGBScorer(m.model.get_booster(), n, m.clip)
    else:
        raise ValueError(m.kind)
    kind = type(cal).__name__
    calib = Platt(cal.ab) if kind == "Platt" else Identity() if kind == "Ident" else None
    assert calib is not None, kind
    members.append((key, scorer, calib))

XA, yA = load_device("A")
XB, yB = load_device("B")
X = np.vstack([XA, XB])
y = np.concatenate([yA, yB])

model = HARModel(
    preps=dm.preps, members=members, weights=dm.state["w"], warmup_row=XA[0],
    meta={"config": "soft_platt_Jrob[SVM+xgb_d4_n500+svm_C3_g-8_clip2_noise1.0]",
          "source": SRC.name, "trained_on": "devices A + B, all 7,209 labelled rows + augmentation (seed 2468)",
          "members": dm.meta["member_outputs"], "weights": list(dm.state["w"]),
          "study_metrics": {"clean": 97.98, "stress_mean": 95.55, "stress_p5": 87.94, "held_out": 94.28}})
model.set_threads(1)

# ---- verification
rng = np.random.default_rng(0)
idx = rng.choice(len(X), 2000, replace=False)
Xs = np.vstack([stress(X[idx[i::len(SCEN)]], sc, 7, False) for i, sc in enumerate(SCEN)])
for tag, M in [("clean A+B", X), ("stressed", Xs)]:
    ref = np.asarray(dm.predict(M)).astype(int)
    t = time.perf_counter()
    row = np.array([model.predict_row(x) for x in M])
    dt = (time.perf_counter() - t) / len(M) * 1e3
    bat = model.predict(M)
    print(f"{tag:10s} n={len(M):5d}  row==original {np.mean(row == ref):.4%}  batch==row {np.mean(bat == row):.4%}"
          f"  {dt:.2f} ms/row")
    assert (row == ref).all() and (bat == row).all(), tag
print(f"train accuracy (A+B, in-sample, not an estimate): {np.mean(model.predict(X) == y):.4%}")

with open(OUT, "wb") as fh:
    pickle.dump(model, fh, protocol=pickle.HIGHEST_PROTOCOL)
print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:.1f} MB)")
