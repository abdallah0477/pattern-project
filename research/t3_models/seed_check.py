"""T3 seed check: are the step-2 gains real or one lucky seed?

For seed i in 0..N-1 the augmentation seed is (12345 / 12346) + 1000*i and the model random_state is i
(i = 0 reproduces the tuning runs). Every model is fitted on the same augmented data per seed, and all
are scored on the same 13 scenarios x 10 stress seeds (stress seeds fixed, as in T2/T3).
Per seed: clean, stress mean, p5, McNemar vs R0 of the same seed and the rule verdict vs R0.

Run: OMP_NUM_THREADS=8 python research/t3_models/seed_check.py [--n 5]
"""
import argparse
import time
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

import harness as H
from src.data import load_device
from src.preprocess import HARPreprocessor, augment
from src.stress import SCEN, stress

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=5)
args = ap.parse_args()

TREE = dict(learning_rate=0.2, max_leaf_nodes=7, max_depth=4, min_samples_leaf=100, l2_regularization=0.0,
            early_stopping=False)
MODELS = {
    "R0 T2 baseline": dict(learning_rate=0.1, max_iter=300),                      # auto early stopping
    "fast: lr 0.2, 50 trees": dict(learning_rate=0.2, max_iter=50, early_stopping=False),
    "balanced: depth 4, max_bins 64, 100 trees": dict(TREE, max_bins=64, max_iter=100),
    "robust: depth 4, max_features 0.3, 250 trees": dict(TREE, max_features=0.3, max_iter=250),
}
XA, yA = load_device("A")
XB, yB = load_device("B")
T0 = time.time()
R = {m: [] for m in MODELS}
for i in range(args.n):
    rr = {m: {} for m in MODELS}
    for d in H.DIRS:
        Xs, ys, Xt, yt, s0, held_A = ((XA, yA, XB, yB, 12345, False) if d == "A->B" else (XB, yB, XA, yA, 12346, True))
        Xa, ya = augment(Xs, ys, seed=s0 + 1000 * i, noise_std=0.05)
        prep = HARPreprocessor().fit(Xa)
        Za, Zt = prep.transform(Xa), prep.transform(Xt)
        fitted = {m: HistGradientBoostingClassifier(**p, random_state=i).fit(Za, ya) for m, p in MODELS.items()}
        for m, f in fitted.items():
            rr[m][d] = dict(pred=f.predict(Zt), stress={sc: [] for sc in SCEN})
        for sc in SCEN:
            for s in range(H.SEEDS):
                Zs = prep.transform(stress(Xt, sc, s, held_A))
                for m, f in fitted.items():
                    rr[m][d]["stress"][sc].append(float(np.mean(f.predict(Zs) == yt)))
    for m in MODELS:
        R[m].append(H.summarize(rr[m]))
    print(f"seed {i} done ({time.time() - T0:.0f}s)", flush=True)

ref = "R0 T2 baseline"
L = ["# T3 seed check of the three finalists", "",
     f"{args.n} seeds (augmentation seed and model random_state both change; seed 0 = the tuning run). "
     "Stress: 13 scenarios x 10 stress seeds x 2 directions. Deltas are paired (same seed) vs R0.", "",
     "| model | clean mean ± sd | stress mean ± sd | p5 mean ± sd | Δclean vs R0 | Δmean vs R0 | Δp5 vs R0 (min..max) | "
     "verdicts vs R0 per seed |", "|---|---|---|---|---|---|---|---|"]
for m in MODELS:
    c = np.array([r["clean"] for r in R[m]]); sm = np.array([r["st_mean"] for r in R[m]])
    p5 = np.array([r["st_p5"] for r in R[m]])
    c0 = np.array([r["clean"] for r in R[ref]]); sm0 = np.array([r["st_mean"] for r in R[ref]])
    p50 = np.array([r["st_p5"] for r in R[ref]])
    if m == ref:
        dl, vd = "—", "reference"
        dd = ("—", "—", "—")
    else:
        vs = [H.compare(R[m][i], R[ref][i]) for i in range(args.n)]
        vd = ", ".join(f"{v['verdict']} (p={v['p']:.2f})" for v in vs)
        dp = p5 - p50
        dd = (f"{(c - c0).mean():+.2f}", f"{(sm - sm0).mean():+.2f}", f"{dp.mean():+.2f} ({dp.min():+.2f}..{dp.max():+.2f})")
    L.append(f"| {m} | {c.mean():.2f} ± {c.std(ddof=1):.2f} | {sm.mean():.2f} ± {sm.std(ddof=1):.2f} | "
             f"{p5.mean():.2f} ± {p5.std(ddof=1):.2f} | {dd[0]} | {dd[1]} | {dd[2]} | {vd} |")
L += ["", "Per seed (clean / stress mean / p5):", ""]
for m in MODELS:
    L.append(f"- {m}: " + "; ".join(f"s{i} {r['clean']:.2f}/{r['st_mean']:.2f}/{r['st_p5']:.2f}" for i, r in enumerate(R[m])))
(H.HERE / "results" / "seed_check.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
print(f"\nTotal {time.time() - T0:.0f}s")
