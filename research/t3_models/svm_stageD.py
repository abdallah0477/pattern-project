"""T3 RBF-SVM stage D: ideas beyond the grid, all on the best C3/C4 cell (input clip as chosen in C3).

Variants (each vs the C3 best cell trained on mix0.5, same seeds):
  aug mix0.3 / mix1.0 / base    how much training noise suits the SVM
  class_weight=balanced
  VSV   virtual support vectors (Schölkopf, Burges & Vapnik 1996; DeCoste & Schölkopf 2002): fit on the clean
        original rows, take the support vectors, create the mix0.5-style copies of THOSE rows only, refit on
        originals + virtual SVs (smaller training set than full augmentation)
  sit/stand specialist  a second RBF-SVM trained only on sitting/standing rows (C x {1, 4}, same gamma); it
        re-decides every row the main model labels sitting or standing
  Nystroem + LR  Nystroem(n_components in {500, 1500}, same gamma) + LogisticRegression (approximate kernel)
Stress: 13 scenarios x 3 seeds x 2 directions + held-out noise H1-H3 x 3 seeds. One log line per job.

Run: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python research/t3_models/svm_stageD.py [--jobs 8]
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

import t3_common as T
from src.preprocess import HARPreprocessor, augment
from svm_fast import FastSVC

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
ap = argparse.ArgumentParser()
ap.add_argument("--jobs", type=int, default=8)
args = ap.parse_args()
SEEDS = (0, 1, 2)
LOG = OUT / "svm_D_jobs.log"

cells = {}
for f in ("svm_C3.json", "svm_C4.json"):          # best cell over the fine grid and the edge probe
    if (OUT / f).exists():
        cells.update({k: v for k, v in json.load(open(OUT / f)).items() if not k.startswith("_")})
best_clean = max(v["clean"] for v in cells.values())
BEST = max([v for v in cells.values() if v["clean"] >= best_clean - 0.3], key=lambda v: (v["st_p5"], v["clean"]))
LC, LG, SQ = BEST["log2C"], BEST["log2g"], BEST["squash"]
CLIP = float(SQ.split()[1])
assert SQ.startswith("clip")


class Clipped:
    def __init__(self, prep):
        self.prep = prep

    def transform(self, X):
        return np.clip(self.prep.transform(X), -CLIP, CLIP)


def fold_from(Xtr, ytr, d):
    D = T.data()
    Xt, yt = D["B"] if d == "A->B" else D["A"]
    prep = HARPreprocessor().fit(Xtr)
    cp = Clipped(prep)
    return dict(Za=cp.transform(Xtr), ya=ytr, prep=cp, Xt=Xt, yt=yt, held_A=(d == "B->A"), Zt=cp.transform(Xt))


def svc(**kw):
    return SVC(C=2.0 ** LC, gamma=2.0 ** LG, cache_size=800, **kw)


def job(variant, d):
    t0 = time.time()
    D = T.data()
    Xs, ys = D["A"] if d == "A->B" else D["B"]
    s0 = 12345 if d == "A->B" else 12346
    extra = {}
    if variant.startswith("aug "):
        a = variant.split()[1]
        aug = a if a in ("base", "none") else ("mix", float(a[3:]))
        F = fold_from(*T.train_data(Xs, ys, s0, aug), d)
        m = svc().fit(F["Za"], F["ya"]); pred = {"m": FastSVC(m).predict}
    elif variant == "class_weight balanced":
        F = fold_from(*T.train_data(Xs, ys, s0, "mix0.5"), d)
        m = svc(class_weight="balanced").fit(F["Za"], F["ya"]); pred = {"m": FastSVC(m).predict}
    elif variant == "VSV":
        F0 = fold_from(Xs, ys, d)
        sv = svc().fit(F0["Za"], F0["ya"]).support_
        Xv, yv = T.train_data(Xs[sv], ys[sv], s0, "mix0.5")          # originals of the SVs + their virtual copies
        Xtr = np.vstack([Xs, Xv[len(sv):]]); ytr = np.concatenate([ys, yv[len(sv):]])
        F = fold_from(Xtr, ytr, d)
        m = svc().fit(F["Za"], F["ya"]); pred = {"m": FastSVC(m).predict}
        extra["n_train"] = len(Xtr); extra["n_sv_clean"] = len(sv)
    elif variant == "sit/stand specialist":
        F = fold_from(*T.train_data(Xs, ys, s0, "mix0.5"), d)
        m = svc().fit(F["Za"], F["ya"]); fm = FastSVC(m)
        ss = np.isin(F["ya"], (3, 4))
        specs = {k: FastSVC(SVC(C=k * 2.0 ** LC, gamma=2.0 ** LG, cache_size=800).fit(F["Za"][ss], F["ya"][ss])) for k in (1, 4)}

        def combo(fs):
            def p(Z):
                y = fm.predict(Z)
                i = np.isin(y, (3, 4))
                if i.any():
                    y[i] = fs.predict(Z[i])
                return y
            return p
        pred = {"main": fm.predict, **{f"spec C x{k}": combo(f) for k, f in specs.items()}}
    elif variant.startswith("Nystroem"):
        n = int(variant.split()[1])
        F = fold_from(*T.train_data(Xs, ys, s0, "mix0.5"), d)
        m = make_pipeline(Nystroem(gamma=2.0 ** LG, n_components=n, random_state=0),
                          LogisticRegression(C=2.0 ** LC, max_iter=3000)).fit(F["Za"], F["ya"])
        pred = {"m": m.predict}
    else:
        raise ValueError(variant)
    fit_s = time.time() - t0
    r = T.score(pred, F, SEEDS, holdout=True)
    with open(LOG, "a") as fh:
        fh.write(f"{time.strftime('%H:%M:%S')} done {variant} {d} fit {fit_s:.0f}s total {time.time() - t0:.0f}s\n")
    nsv = int(m.n_support_.sum()) if hasattr(m, "n_support_") else None
    return (variant, d), {k: dict(pred=v["pred"].tolist(), stress=v["stress"], hold=v["hold"],
                                  clean=float(np.mean(v["pred"] == F["yt"]))) for k, v in r.items()} | {"_nsv": nsv, "_extra": extra}


VARIANTS = ["aug mix0.5", "aug mix0.3", "aug mix1.0", "aug base", "class_weight balanced", "VSV",
            "sit/stand specialist", "Nystroem 500", "Nystroem 1500"]
T0 = time.time()
LOG.write_text("")
print(f"stage D on log2C={LC}, log2g={LG}, {SQ}: {len(VARIANTS) * 2} jobs", flush=True)
res = dict(Parallel(n_jobs=args.jobs)(delayed(job)(v, d) for v in VARIANTS for d in ("A->B", "B->A")))

TRUE = np.concatenate([T.data()["B"][1], T.data()["A"][1]])
rows = {}
for v in VARIANTS:
    for k in [k for k in res[(v, "A->B")] if not k.startswith("_")]:
        rr = [res[(v, d)][k] for d in ("A->B", "B->A")]
        st = 100 * np.array([x for r in rr for sc in r["stress"] for x in r["stress"][sc]])
        ho = 100 * np.array([x for r in rr for sc in r["hold"] for x in r["hold"][sc]])
        pred = np.array(rr[0]["pred"] + rr[1]["pred"])
        name = v if k == "m" else f"{v}: {k}"
        rows[name] = dict(clean=50 * (rr[0]["clean"] + rr[1]["clean"]), clean_AB=100 * rr[0]["clean"], clean_BA=100 * rr[1]["clean"],
                          st_mean=float(st.mean()), st_p5=float(np.percentile(st, 5)), hold=float(ho.mean()),
                          sit=100 * float(np.mean(pred[TRUE == 3] == 3)), stand=100 * float(np.mean(pred[TRUE == 4] == 4)),
                          nsv=[res[(v, d)]["_nsv"] for d in ("A->B", "B->A")], extra=res[(v, "A->B")]["_extra"],
                          pred=pred.tolist())
from scipy.stats import binomtest  # noqa: E402
ref = rows["aug mix0.5"]
L = [f"# T3 RBF-SVM stage D (log2 C = {LC}, log2 gamma = {LG}, {SQ})", "",
     "Stress 13 x 3 seeds x 2 directions; held-out noise H1-H3 x 3 seeds x 2 directions. McNemar vs 'aug mix0.5'.", "",
     "| variant | clean A->B | clean B->A | clean | McNemar b/c | stress mean | p5 | held-out noise | sit/stand recall | SVs A->B/B->A |",
     "|---|---|---|---|---|---|---|---|---|---|"]
for n, r in rows.items():
    a, b = np.array(r["pred"]) == TRUE, np.array(ref["pred"]) == TRUE
    n10, n01 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    L.append(f"| {n} | {r['clean_AB']:.2f} | {r['clean_BA']:.2f} | {r['clean']:.2f} | {n10}/{n01}, p={p:.3f} | {r['st_mean']:.2f} | "
             f"{r['st_p5']:.2f} | {r['hold']:.2f} | {r['sit']:.1f}/{r['stand']:.1f} | {r['nsv'][0]}/{r['nsv'][1]} |")
L += ["", f"VSV: {rows['VSV']['extra']}"]
json.dump(rows, open(OUT / "svm_D.json", "w"))
(OUT / "svm_D.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
print(f"\nTotal {time.time() - T0:.0f}s", flush=True)
