"""T3 RBF-SVM final confirmation: best SVM vs best HGB, same seeds, full stress.

Models (each trained on the SAME augmented data per seed; aug mix0.5 unless --aug):
  HGB   robust finalist: depth 4, 7 leaves, min_leaf 100, max_features 0.3, lr 0.2, 250 trees (T3 3.8)
  SVM   RBF, C = 2^lc, gamma = 2^lg, input clipped to +-clip after the T2 pipeline (svm_search/variants/stageD)
Seeds i = 0..N-1: augmentation seed + 1000 i, model random_state i. Full stress: 13 scenarios x 10 seeds x 2
directions; held-out noise H1-H3 x 10 seeds x 2 directions. McNemar (pooled, per seed) SVM vs HGB.
Latency (A->B, seed 0, 500 rows, 1 thread): raw row -> transform_row (+ clip) -> predict, for
  HGB sklearn predict, SVM sklearn predict, SVM FastSVC.predict_row (float64 and float32).

Run: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python research/t3_models/svm_confirm.py --lc 3 --lg -8 --clip 2 [--n 3]
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

import t3_common as T
from src.preprocess import HARPreprocessor
from src.stress import SCEN
from svm_fast import FastSVC

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
ap = argparse.ArgumentParser()
ap.add_argument("--lc", type=float, required=True)
ap.add_argument("--lg", type=float, required=True)
ap.add_argument("--clip", type=float, required=True)
ap.add_argument("--aug", default="mix0.5")
ap.add_argument("--n", type=int, default=3)
ap.add_argument("--jobs", type=int, default=6)
args = ap.parse_args()
HGB = dict(learning_rate=0.2, max_leaf_nodes=7, max_depth=4, min_samples_leaf=100, l2_regularization=0.0,
           max_features=0.3, max_iter=250, early_stopping=False)
LOG = OUT / "svm_confirm_jobs.log"


class Clipped:
    def __init__(self, prep, c):
        self.prep, self.c = prep, c

    def transform(self, X):
        return np.clip(self.prep.transform(X), -self.c, self.c)


def job(i, d):
    t0 = time.time()
    D = T.data()
    (Xs, ys), (Xt, yt) = (D["A"], D["B"]) if d == "A->B" else (D["B"], D["A"])
    s0 = 12345 if d == "A->B" else 12346
    aug = args.aug if args.aug in ("none", "base", "mix0.5") else ("mix", float(args.aug[3:]))
    Xa, ya = T.train_data(Xs, ys, s0 + 1000 * i, aug)
    prep = HARPreprocessor().fit(Xa)
    Za = prep.transform(Xa)
    with threadpool_limits(limits=2):
        hgb = HistGradientBoostingClassifier(**HGB, random_state=i).fit(Za, ya)
    svm = SVC(C=2.0 ** args.lc, gamma=2.0 ** args.lg, cache_size=800).fit(np.clip(Za, -args.clip, args.clip), ya)
    fs = FastSVC(svm)
    F_h = dict(prep=prep, Xt=Xt, yt=yt, held_A=(d == "B->A"), Zt=prep.transform(Xt))
    F_s = dict(F_h, prep=Clipped(prep, args.clip), Zt=np.clip(F_h["Zt"], -args.clip, args.clip))
    out = {"HGB": T.score({"m": hgb.predict}, F_h, range(10), holdout=True)["m"],
           "SVM": T.score({"m": fs.predict}, F_s, range(10), holdout=True)["m"]}
    lat = None
    if i == 0 and d == "A->B":
        rows = Xt[:530]
        fs32 = FastSVC(svm, dtype=np.float32)
        paths = {"HGB sklearn predict": lambda x: hgb.predict(prep.transform_row(x)[None]),
                 "SVM sklearn predict": lambda x: svm.predict(np.clip(prep.transform_row(x), -args.clip, args.clip)[None]),
                 "SVM FastSVC float64": lambda x: fs.predict_row(np.clip(prep.transform_row(x), -args.clip, args.clip)),
                 "SVM FastSVC float32": lambda x: fs32.predict_row(np.clip(prep.transform_row(x), -args.clip, args.clip))}
        lat = {}
        with threadpool_limits(limits=1):
            for k, f in paths.items():
                for x in rows[:30]:
                    f(x)
                t = []
                for x in rows[30:]:
                    s = time.perf_counter(); f(x); t.append(time.perf_counter() - s)
                lat[k] = float(np.median(t) * 1e6)
            agree32 = float(np.mean([paths["SVM FastSVC float32"](x) == paths["SVM sklearn predict"](x)[0] for x in Xt[:2000]]))
        lat["float32 agreement with sklearn (2000 rows)"] = agree32
    with open(LOG, "a") as fh:
        fh.write(f"{time.strftime('%H:%M:%S')} done seed {i} {d} total {time.time() - t0:.0f}s nSV {len(fs.sv)}\n")
    res = {m: dict(pred=r["pred"].tolist(), stress=r["stress"], hold=r["hold"]) for m, r in out.items()}
    return (i, d), dict(res=res, lat=lat, nsv=len(fs.sv))


T0 = time.time()
LOG.write_text("")
R = dict(Parallel(n_jobs=args.jobs)(delayed(job)(i, d) for i in range(args.n) for d in ("A->B", "B->A")))
import pickle  # noqa: E402
pickle.dump(R, open(OUT / f"svm_confirm_raw_lc{args.lc:g}_lg{args.lg:g}_clip{args.clip:g}.pkl", "wb"))   # keep raw results
TRUE = np.concatenate([T.data()["B"][1], T.data()["A"][1]])
per = {m: [] for m in ("HGB", "SVM")}
mc = []
agree = []
for i in range(args.n):
    preds = {}
    for m in per:
        rr = [R[(i, d)]["res"][m] for d in ("A->B", "B->A")]
        p = np.array(rr[0]["pred"] + rr[1]["pred"])
        preds[m] = p
        st = 100 * np.array([x for r in rr for sc in SCEN for x in r["stress"][sc]])
        ho = 100 * np.array([x for r in rr for sc in r["hold"] for x in r["hold"][sc]])
        per[m].append(dict(clean=100 * np.mean(p == TRUE),
                           clean_AB=100 * np.mean(p[:len(rr[0]["pred"])] == TRUE[:len(rr[0]["pred"])]),
                           clean_BA=100 * np.mean(p[len(rr[0]["pred"]):] == TRUE[len(rr[0]["pred"]):]),
                           st_mean=st.mean(), st_p5=np.percentile(st, 5), hold=ho.mean(), hold_p5=np.percentile(ho, 5),
                           sit=100 * np.mean(p[TRUE == 3] == 3), stand=100 * np.mean(p[TRUE == 4] == 4),
                           scen={sc: 50 * (np.mean(rr[0]["stress"][sc]) + np.mean(rr[1]["stress"][sc])) * 100 / 100 for sc in SCEN}))
    a, b = preds["SVM"] == TRUE, preds["HGB"] == TRUE
    n10, n01 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    mc.append((n10, n01, binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0))
    # ensemble check is done separately (needs probabilities); here only agreement:
    agree.append(float(np.mean(preds["SVM"] == preds["HGB"])))

L = [f"# T3 RBF-SVM confirmation vs HGB ({args.n} seeds, full stress)", "",
     f"SVM: C = 2^{args.lc:g}, gamma = 2^{args.lg:g}, input clip +-{args.clip:g}, aug {args.aug}; "
     f"support vectors per fold (seed 0): A->B {R[(0, 'A->B')]['nsv']}, B->A {R[(0, 'B->A')]['nsv']}.",
     "HGB: depth 4, 7 leaves, min_leaf 100, max_features 0.3, lr 0.2, 250 trees, same augmented data.",
     "Stress 13 x 10 seeds x 2 directions; held-out noise H1-H3 x 10 seeds x 2 directions. mean ± sd over seeds.", "",
     "| model | clean | clean A->B | clean B->A | stress mean | stress p5 | held-out noise | held-out p5 | sit/stand recall |",
     "|---|---|---|---|---|---|---|---|---|"]
for m in ("HGB", "SVM"):
    g = lambda k: np.array([x[k] for x in per[m]])
    L.append(f"| {m} | {g('clean').mean():.2f} ± {g('clean').std(ddof=1):.2f} | {g('clean_AB').mean():.2f} | {g('clean_BA').mean():.2f} | "
             f"{g('st_mean').mean():.2f} ± {g('st_mean').std(ddof=1):.2f} | {g('st_p5').mean():.2f} ± {g('st_p5').std(ddof=1):.2f} | "
             f"{g('hold').mean():.2f} | {g('hold_p5').mean():.2f} | {g('sit').mean():.1f}/{g('stand').mean():.1f} |")
L += ["", "McNemar SVM vs HGB per seed (SVM right & HGB wrong / the reverse): "
      + "; ".join(f"s{i}: {a}/{b}, p={p:.3f}" for i, (a, b, p) in enumerate(mc)),
      f"Prediction agreement SVM vs HGB: {np.mean(agree) * 100:.2f}% (room for an ensemble = disagreements).", "",
      "## Per scenario (mean over seeds)", "", "| scenario | HGB | SVM |", "|---|---|---|"]
for sc in SCEN:
    L.append(f"| {sc} | {np.mean([x['scen'][sc] for x in per['HGB']]):.1f} | {np.mean([x['scen'][sc] for x in per['SVM']]):.1f} |")
lat = R[(0, "A->B")]["lat"]
L += ["", "## Single-row latency (µs, median of 500, 1 thread; raw row -> transform_row -> predict)", ""]
L += [f"- {k}: {v:.0f}" if "agreement" not in k else f"- {k}: {100 * v:.2f}%" for k, v in lat.items()]
(OUT / "svm_confirm.md").write_text("\n".join(L) + "\n")
json.dump({m: [{k: (v if not isinstance(v, np.floating) else float(v)) for k, v in x.items() if k != "scen"} for x in per[m]]
           for m in ("HGB", "SVM")}, open(OUT / "svm_confirm.json", "w"), default=float)
print("\n".join(L))
print(f"\nTotal {time.time() - T0:.0f}s", flush=True)
