"""T3 RBF-SVM grid search, coarse to fine (Hsu, Chang & Lin, "A Practical Guide to SVM Classification").

Phase A (map): no augmentation (3,604 rows per fold, cheap fits), wide log2 grid
    log2 C in {-3, -1, ..., 13} (9) x log2 gamma in {-15, -13, ..., -3} (7) = 63 cells.
Phase B (zoom): augmented data ('base' and 'mix0.5'), step-1 log2 grid of 5 x 5 around the Phase-A centre
    (centre = best stress p5 among cells with clean >= best clean - 0.3; if it lies on the grid edge the window
    is shifted so the edge is explored), larger kernel cache.
Every (config, direction) is a job: fit libsvm SVC (1 thread), score clean + 13 stress scenarios x 3 seeds with
the batched FastSVC predictor (identical labels to SVC.predict, checked). One line per finished job is logged
(progress / stuck detection).

Run: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python research/t3_models/svm_search.py --phase A [--jobs 10]
     OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python research/t3_models/svm_search.py --phase B [--jobs 6]
"""
import argparse
import itertools
import json
import time
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.svm import SVC

import t3_common as T
from svm_fast import FastSVC

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
ap = argparse.ArgumentParser()
ap.add_argument("--phase", required=True, choices=["A", "B"])
ap.add_argument("--jobs", type=int, default=10)
args = ap.parse_args()
STRESS_SEEDS = (0, 1, 2)
LOG = OUT / f"svm_phase{args.phase}_jobs.log"


def job(aug, lc, lg, d, cache):
    t0 = time.time()
    F = T.fold(d, aug)
    m = SVC(C=2.0 ** lc, gamma=2.0 ** lg, cache_size=cache).fit(F["Za"], F["ya"])
    fit_s = time.time() - t0
    r = T.score({"m": FastSVC(m).predict}, F, STRESS_SEEDS, holdout=False)["m"]
    tot = time.time() - t0
    with open(LOG, "a") as fh:
        fh.write(f"{time.strftime('%H:%M:%S')} done {aug} log2C={lc} log2g={lg} {d} fit {fit_s:.0f}s total {tot:.0f}s "
                 f"nSV {int(m.n_support_.sum())} clean {100 * np.mean(r['pred'] == F['yt']):.2f}\n")
    return (aug, lc, lg, d), dict(pred=r["pred"].tolist(), stress=r["stress"], nsv=int(m.n_support_.sum()),
                                  fit_s=fit_s, clean=float(np.mean(r["pred"] == F["yt"])))


def summarize(res, aug, lc, lg):
    rr = [res[(aug, lc, lg, d)] for d in ("A->B", "B->A")]
    v = 100 * np.array([x for r in rr for sc in r["stress"] for x in r["stress"][sc]])
    return dict(aug=aug, log2C=lc, log2g=lg, clean_AB=100 * rr[0]["clean"], clean_BA=100 * rr[1]["clean"],
                clean=50 * (rr[0]["clean"] + rr[1]["clean"]), st_mean=float(v.mean()), st_p5=float(np.percentile(v, 5)),
                nsv=int(np.mean([r["nsv"] for r in rr])), fit_s=float(np.mean([r["fit_s"] for r in rr])),
                per_scen={sc: 50 * float(np.mean(rr[0]["stress"][sc]) + np.mean(rr[1]["stress"][sc])) for sc in rr[0]["stress"]},
                pred=rr[0]["pred"] + rr[1]["pred"])


def centre(S):
    best = max(v["clean"] for v in S.values())
    ok = [v for v in S.values() if v["clean"] >= best - 0.3]
    c = max(ok, key=lambda v: (v["st_p5"], v["clean"]))
    return c["log2C"], c["log2g"]


def tables(S, augs, LC, LG, title):
    L = [f"# {title}", "",
         f"Stress: 13 scenarios x {len(STRESS_SEEDS)} seeds x 2 directions (p5 over {13 * len(STRESS_SEEDS) * 2} values). Values in %.", ""]
    for a in augs:
        for key, lab, fmt in [("clean", "clean accuracy (avg A->B, B->A)", "{:.2f}"), ("st_mean", "stress mean", "{:.2f}"),
                              ("st_p5", "stress p5", "{:.2f}"), ("nsv", "support vectors", "{:d}"), ("fit_s", "fit s", "{:.1f}")]:
            L += [f"## aug = {a}: {lab}", "", "| log2 C \\ log2 gamma | " + " | ".join(map(str, LG)) + " |",
                  "|" + "---|" * (len(LG) + 1)]
            for lc in LC:
                L.append(f"| {lc} | " + " | ".join(fmt.format(S[f'{a}|{lc}|{lg}'][key]) if f'{a}|{lc}|{lg}' in S else "—"
                                                    for lg in LG) + " |")
            L.append("")
    best = max(v["clean"] for v in S.values())
    L += ["## Top 15 by clean", "", "| aug | log2 C | log2 gamma | clean A->B | clean B->A | clean | stress mean | p5 | SVs |",
          "|---|---|---|---|---|---|---|---|---|"]
    for v in sorted(S.values(), key=lambda v: -v["clean"])[:15]:
        L.append(f"| {v['aug']} | {v['log2C']} | {v['log2g']} | {v['clean_AB']:.2f} | {v['clean_BA']:.2f} | {v['clean']:.2f} | "
                 f"{v['st_mean']:.2f} | {v['st_p5']:.2f} | {v['nsv']} |")
    L += ["", f"## Top 15 by stress p5 among cells with clean >= {best - 0.3:.2f} (best - 0.3)", "",
          "| aug | log2 C | log2 gamma | clean | stress mean | p5 | SVs |", "|---|---|---|---|---|---|---|"]
    for v in sorted([v for v in S.values() if v["clean"] >= best - 0.3], key=lambda v: -v["st_p5"])[:15]:
        L.append(f"| {v['aug']} | {v['log2C']} | {v['log2g']} | {v['clean']:.2f} | {v['st_mean']:.2f} | {v['st_p5']:.2f} | {v['nsv']} |")
    return L


T0 = time.time()
LOG.write_text("")
if args.phase == "A":
    augs, LC, LG, cache = ["none"], list(range(-3, 14, 2)), list(range(-15, -2, 2)), 500
else:
    A = json.load(open(OUT / "svm_phaseA.json"))
    c, g = A["_centre"]
    LCa, LGa = list(range(-3, 14, 2)), list(range(-15, -2, 2))
    c = min(max(c, -1), 11)       # keep the 5-wide window inside a sensible range
    augs, LC, LG, cache = ["base", "mix0.5"], list(range(c - 2, c + 3)), list(range(g - 2, g + 3)), 1000
jobs = [(a, lc, lg, d) for a in augs for lc, lg in itertools.product(LC, LG) for d in ("A->B", "B->A")]
# expensive first (large gamma / small C -> many SVs), for load balance
jobs.sort(key=lambda j: (-j[2], j[1]))
print(f"phase {args.phase}: {len(jobs)} jobs, log2C {LC}, log2g {LG}, augs {augs}", flush=True)
res = dict(Parallel(n_jobs=args.jobs)(delayed(job)(*j, cache) for j in jobs))
S = {f"{a}|{lc}|{lg}": summarize(res, a, lc, lg) for a in augs for lc, lg in itertools.product(LC, LG)}
if args.phase == "A":
    S["_centre"] = centre(S)
json.dump(S, open(OUT / f"svm_phase{args.phase}.json", "w"))
S.pop("_centre", None)
L = tables(S, augs, LC, LG, f"T3 RBF-SVM grid search, phase {args.phase}")
if args.phase == "A":
    L += ["", f"Phase-B centre (best p5 among clean >= best - 0.3): log2 C = {centre(S)[0]}, log2 gamma = {centre(S)[1]}"]
(OUT / f"svm_phase{args.phase}.md").write_text("\n".join(L) + "\n")
print("\n".join(L[-36:]))
print(f"\nTotal {time.time() - T0:.0f}s", flush=True)
