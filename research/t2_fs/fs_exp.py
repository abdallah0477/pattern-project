"""T2 feature selection (E6), projections (E8) and leakage check (E0) on top of P3e.

All selectors / projections are fitted INSIDE each leave-one-device-out fold, on the (augmented)
training device only, after src.preprocess.HARPreprocessor. The held-out device is never used for fitting.

E0  permuted-label control: train on shuffled labels; accuracy must be ~chance.
E6  rank the 360 preprocessed features with ANOVA-F, mutual information, L1-logistic, mRMR (F relevance,
    |corr| redundancy) and 3 random orders; keep the top k in {30, 60, 100, 150, 200, 360}.
E8  PCA-k (k in 10, 20, 50, 100) alone and appended to the 360 features; LDA-5 alone and appended.

Metrics: clean accuracy per direction; stress mean / p5 over a stress subset (5 seeds);
latency is measured separately (E10). Decision rule as in robust_exp.py, vs k = 360 / no projection.

Run: OMP_NUM_THREADS=4 python research/t2_fs/fs_exp.py [--jobs 4] [--seeds 5]
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import binomtest
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.data import load_device  # noqa: E402
from src.preprocess import HARPreprocessor, augment  # noqa: E402
from src.stress import stress  # noqa: E402

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--jobs", type=int, default=4)
ap.add_argument("--seeds", type=int, default=5)
args = ap.parse_args()

XA, yA = load_device("A")
XB, yB = load_device("B")
SC = ["S2 gain", "S3 gain+offset", "S4 block gain", "S5 noise 0.3", "S6 spikes 0.01", "S7 1 window"]
KS = [30, 60, 100, 150, 200, 360]
MODELS = {"LR": lambda: LogisticRegression(C=0.1, max_iter=3000),
          "HGB": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0)}


def fold(direction):
    Xs, ys, Xt, yt, seed, held_A = ((XA, yA, XB, yB, 12345, False) if direction == "A->B"
                                    else (XB, yB, XA, yA, 12346, True))
    Xa, ya = augment(Xs, ys, seed=seed)
    prep = HARPreprocessor().fit(Xa)
    Za, Zt = prep.transform(Xa), prep.transform(Xt)
    Zs = {(sc, s): prep.transform(stress(Xt, sc, s, held_A)) for sc in SC for s in range(args.seeds)}
    return Za, ya, Zt, yt, Zs


def rankings(Za, ya):
    """Feature orderings (best first), fitted on the training fold only."""
    t = {}
    t0 = time.time(); F = np.nan_to_num(f_classif(Za, ya)[0]); r = {"ANOVA-F": np.argsort(-F)}; t["ANOVA-F"] = time.time() - t0
    t0 = time.time()
    sub = np.random.default_rng(0).choice(len(Za), min(4000, len(Za)), replace=False)   # MI on a subsample (speed)
    r["MI"] = np.argsort(-mutual_info_classif(Za[sub], ya[sub], random_state=0)); t["MI"] = time.time() - t0
    t0 = time.time()
    l1 = LogisticRegression(l1_ratio=1.0, solver="saga", C=0.02, max_iter=300, tol=1e-3).fit(Za, ya)
    r["L1-logistic"] = np.argsort(-np.abs(l1.coef_).max(0)); t["L1-logistic"] = time.time() - t0
    t0 = time.time()                                   # mRMR: relevance F (normalised) minus mean |corr| to selected
    Fn = F / F.max(); C = np.abs(np.corrcoef(Za.T)); np.fill_diagonal(C, 0)
    sel = [int(np.argmax(Fn))]; red = C[sel[0]].copy(); left = set(range(Za.shape[1])) - set(sel)
    while left:
        cand = np.array(sorted(left)); j = int(cand[np.argmax(Fn[cand] - red[cand] / len(sel))])
        sel.append(j); left.remove(j); red += C[j]
    r["mRMR"] = np.array(sel); t["mRMR"] = time.time() - t0
    for s in range(3):
        r[f"random{s}"] = np.random.default_rng(100 + s).permutation(Za.shape[1])
    return r, t


def evaluate(Ztr, ytr, Zte, yte, Zst, mname):
    m = MODELS[mname]().fit(Ztr, ytr)
    pred = m.predict(Zte)
    st = {sc: [float(np.mean(m.predict(Zst[(sc, s)]) == yte)) for s in range(args.seeds)] for sc in SC}
    return {"clean": float(np.mean(pred == yte)), "pred": pred.tolist(), **st}


def job_select(direction, method, k, mname, order):
    Za, ya, Zt, yt, Zs = FOLDS[direction]
    c = np.sort(order[:k])
    return ("sel", direction, method, k, mname), evaluate(Za[:, c], ya, Zt[:, c], yt, {q: v[:, c] for q, v in Zs.items()}, mname)


def job_proj(direction, kind, k, mname):
    Za, ya, Zt, yt, Zs = FOLDS[direction]
    P = (PCA(n_components=k, random_state=0) if kind.startswith("PCA") else LinearDiscriminantAnalysis(n_components=5)).fit(Za, ya)
    f = (lambda Z: P.transform(Z)) if kind.endswith("alone") else (lambda Z: np.hstack([Z, P.transform(Z)]))
    return ("proj", direction, kind, k, mname), evaluate(f(Za), ya, f(Zt), yt, {q: f(v) for q, v in Zs.items()}, mname)


def job_perm(direction, mname):
    Za, ya, Zt, yt, Zs = FOLDS[direction]
    yp = np.random.default_rng(7).permutation(ya)
    return ("perm", direction, mname), evaluate(Za, yp, Zt, yt, Zs, mname)


T0 = time.time()
FOLDS = {d: fold(d) for d in ("A->B", "B->A")}
RANK, RTIME = {}, {}
for d in FOLDS:
    RANK[d], RTIME[d] = rankings(FOLDS[d][0], FOLDS[d][1])
print(f"folds + rankings in {time.time() - T0:.0f}s; ranking times (s, A->B): "
      + ", ".join(f"{k} {v:.1f}" for k, v in RTIME["A->B"].items()), flush=True)

jobs = [delayed(job_perm)(d, m) for d in FOLDS for m in MODELS]
jobs += [delayed(job_select)(d, meth, k, m, RANK[d][meth]) for d in FOLDS for meth in RANK[d] for k in KS
         if not (k == 360 and meth != "ANOVA-F") for m in MODELS]
jobs += [delayed(job_proj)(d, f"PCA {how}", k, m) for d in FOLDS for how in ("alone", "appended")
         for k in (10, 20, 50, 100) for m in MODELS]
jobs += [delayed(job_proj)(d, f"LDA {how}", 5, m) for d in FOLDS for how in ("alone", "appended") for m in MODELS]
out = dict(Parallel(n_jobs=args.jobs, prefer="threads")(jobs))
print(f"{len(jobs)} jobs done in {time.time() - T0:.0f}s", flush=True)

TRUE = np.concatenate([yB, yA])


def agg(key_fn, mname):
    rr = [out[key_fn(d)] for d in ("A->B", "B->A")]
    pred = np.concatenate([np.array(r["pred"]) for r in rr])
    v = 100 * np.concatenate([r[sc] for r in rr for sc in SC])
    return (100 * rr[0]["clean"], 100 * rr[1]["clean"], 100 * np.mean([r["clean"] for r in rr]),
            v.mean(), np.percentile(v, 5), pred)


def verdict(row, ref):
    b = int(np.sum((row[5] == TRUE) & (ref[5] != TRUE))); c = int(np.sum((row[5] != TRUE) & (ref[5] == TRUE)))
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    ok = (abs(row[2] - ref[2]) <= 0.3 or p >= 0.05) and row[3] >= ref[3] - 0.3
    return f"{b}/{c}, p={p:.3f}", ("meets rule" if ok else "worse")


L = ["# T2 feature selection / dimensionality reduction (E0, E6, E8)", "",
     f"Stress subset: {', '.join(SC)}; {args.seeds} seeds; both directions. p5 = 5th percentile.",
     "Rule for feature selection: clean within 0.3 pt or McNemar p >= 0.05 vs all 360 features, and stress mean "
     "not more than 0.3 pt lower (selection is for compactness/speed, so no p5 gain is required).", "",
     "## E0 permuted-label control (must be ~16.7% = chance)", "", "| model | A->B | B->A |", "|---|---|---|"]
for m in MODELS:
    L.append(f"| {m} | {100*out[('perm','A->B',m)]['clean']:.2f} | {100*out[('perm','B->A',m)]['clean']:.2f} |")
L += ["", "Ranking fit time (s), A->B fold: " + ", ".join(f"{k} {v:.1f}" for k, v in RTIME["A->B"].items()), ""]
for m in MODELS:
    ref = agg(lambda d: ("sel", d, "ANOVA-F", 360, m), m)
    L += [f"## E6 feature selection: {m}", "",
          f"Reference (all 360): clean {ref[0]:.2f}/{ref[1]:.2f} (avg {ref[2]:.2f}), stress mean {ref[3]:.2f}, p5 {ref[4]:.2f}", "",
          "| method | k | clean A->B | clean B->A | clean avg | stress mean | stress p5 | McNemar vs 360 | rule |",
          "|---|---|---|---|---|---|---|---|---|"]
    for meth in RANK["A->B"]:
        for k in KS[:-1]:
            row = agg(lambda d: ("sel", d, meth, k, m), m)
            mc, v = verdict(row, ref)
            L.append(f"| {meth} | {k} | {row[0]:.2f} | {row[1]:.2f} | {row[2]:.2f} | {row[3]:.2f} | {row[4]:.2f} | {mc} | {v} |")
    L += ["", f"## E8 projections: {m}", "",
          "| projection | k | clean A->B | clean B->A | clean avg | stress mean | stress p5 | McNemar vs 360 | rule |",
          "|---|---|---|---|---|---|---|---|---|"]
    for kind, ks in [("PCA alone", (10, 20, 50, 100)), ("PCA appended", (10, 20, 50, 100)),
                     ("LDA alone", (5,)), ("LDA appended", (5,))]:
        for k in ks:
            row = agg(lambda d: ("proj", d, kind, k, m), m)
            mc, v = verdict(row, ref)
            L.append(f"| {kind} | {k} | {row[0]:.2f} | {row[1]:.2f} | {row[2]:.2f} | {row[3]:.2f} | {row[4]:.2f} | {mc} | {v} |")
    L.append("")

# selection overlap between folds (Jaccard of top-k chosen on A vs on B) — a simple stability view
L += ["## Selection agreement between the two folds (Jaccard of top-k sets chosen on A vs on B)", "",
      "| method | " + " | ".join(f"k={k}" for k in KS[:-1]) + " |", "|" + "---|" * len(KS)]
for meth in RANK["A->B"]:
    js = []
    for k in KS[:-1]:
        a, b = set(RANK["A->B"][meth][:k]), set(RANK["B->A"][meth][:k])
        js.append(f"{len(a & b) / len(a | b):.2f}")
    L.append(f"| {meth} | " + " | ".join(js) + " |")

(HERE / "fs_results.md").write_text("\n".join(L))
json.dump({"|".join(map(str, k)): {a: b for a, b in v.items() if a != "pred"} for k, v in out.items()},
          open(HERE / "fs_results.json", "w"))
np.savez(HERE / "fs_rankings.npz", **{f"{d}|{m}": RANK[d][m] for d in RANK for m in RANK[d]})
print("\n".join(L))
print(f"\nTotal {time.time() - T0:.0f}s")
