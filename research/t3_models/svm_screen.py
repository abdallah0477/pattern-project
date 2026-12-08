"""T3 RBF-SVM, stage S1: coarse C x gamma x augmentation screen (Hsu, Chang & Lin style log grid).

Grid: augmentation {none, base, mix0.5} x C {0.1 .. 300, 8 values} x gamma {1/8 .. 8} x (1/360)
(1/360 = sklearn gamma='scale' here: the preprocessed features have variance ~1).
Each (config, direction) is one job, single-threaded libsvm, run in parallel processes.
Screen metrics: clean accuracy per direction; stress mean / p5 over 13 scenarios x 2 stress seeds x 2 directions
(a cheaper subset of the full 10 seeds; the finalists are re-run in full in svm_confirm.py); number of SVs.

Run: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python research/t3_models/svm_screen.py [--jobs 12]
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
ap.add_argument("--jobs", type=int, default=12)
args = ap.parse_args()

AUGS = ["mix0.5", "base", "none"]
CS = [0.1, 0.3, 1, 3, 10, 30, 100, 300]
GM = [0.125, 0.25, 0.5, 1, 2, 4, 8]
G0 = 1 / 360
STRESS_SEEDS = (0, 1, 2)


def job(aug, C, gm, d):
    F = T.fold(d, aug)
    t0 = time.time()
    m = SVC(C=C, gamma=gm * G0, cache_size=300).fit(F["Za"], F["ya"])
    fit_s = time.time() - t0
    fast = FastSVC(m)              # identical labels to m.predict (checked), ~10x faster in batch
    r = T.score({"m": fast.predict}, F, STRESS_SEEDS, holdout=False)["m"]
    return (aug, C, gm, d), dict(pred=r["pred"].tolist(), stress=r["stress"], nsv=int(m.n_support_.sum()),
                                 fit_s=fit_s, clean=float(np.mean(r["pred"] == F["yt"])))


T0 = time.time()
jobs = [delayed(job)(a, C, g, d) for a in AUGS for C, g in itertools.product(CS, GM) for d in ("A->B", "B->A")]
res = dict(Parallel(n_jobs=args.jobs, verbose=5)(jobs))
print(f"{len(jobs)} jobs in {time.time() - T0:.0f}s", flush=True)

S = {}
for a in AUGS:
    for C, g in itertools.product(CS, GM):
        rr = [res[(a, C, g, d)] for d in ("A->B", "B->A")]
        v = 100 * np.array([x for r in rr for sc in r["stress"] for x in r["stress"][sc]])
        S[f"{a}|{C}|{g}"] = dict(aug=a, C=C, gm=g, clean_AB=100 * rr[0]["clean"], clean_BA=100 * rr[1]["clean"],
                                 clean=50 * (rr[0]["clean"] + rr[1]["clean"]), st_mean=float(v.mean()),
                                 st_p5=float(np.percentile(v, 5)), nsv=int(np.mean([r["nsv"] for r in rr])),
                                 fit_s=float(np.mean([r["fit_s"] for r in rr])),
                                 per_scen={sc: 50 * float(np.mean(rr[0]["stress"][sc]) + np.mean(rr[1]["stress"][sc]))
                                           for sc in rr[0]["stress"]},
                                 pred=rr[0]["pred"] + rr[1]["pred"])
json.dump(S, open(OUT / "svm_screen.json", "w"))

L = ["# T3 RBF-SVM stage S1: C x gamma x augmentation screen", "",
     f"gamma = multiplier x 1/360 (= sklearn 'scale'). Stress subset: 13 scenarios x {len(STRESS_SEEDS)} seeds x 2 directions "
     "(p5 over 52 values; the finalists are re-run with 10 seeds). Values in %.", ""]
for a in AUGS:
    for key, lab, fmt in [("clean", "clean accuracy (avg of A->B, B->A)", "{:.2f}"), ("st_mean", "stress mean", "{:.2f}"),
                          ("st_p5", "stress p5", "{:.2f}"), ("nsv", "support vectors (avg)", "{:d}"),
                          ("fit_s", "fit time (s)", "{:.1f}")]:
        L += [f"## aug = {a}: {lab}", "", "| C \\ gamma x | " + " | ".join(str(g) for g in GM) + " |", "|" + "---|" * (len(GM) + 1)]
        for C in CS:
            L.append(f"| {C} | " + " | ".join(fmt.format(S[f'{a}|{C}|{g}'][key]) for g in GM) + " |")
        L.append("")
best_clean = max(v["clean"] for v in S.values())
L += ["## Top 15 by clean accuracy", "", "| aug | C | gamma x | clean A->B | clean B->A | clean | stress mean | p5 | SVs |",
      "|---|---|---|---|---|---|---|---|---|"]
for k, v in sorted(S.items(), key=lambda kv: -kv[1]["clean"])[:15]:
    L.append(f"| {v['aug']} | {v['C']} | {v['gm']} | {v['clean_AB']:.2f} | {v['clean_BA']:.2f} | {v['clean']:.2f} | "
             f"{v['st_mean']:.2f} | {v['st_p5']:.2f} | {v['nsv']} |")
L += ["", f"## Top 15 by stress p5 among configs with clean >= best - 0.3 ({best_clean - 0.3:.2f})", "",
      "| aug | C | gamma x | clean | stress mean | p5 | SVs |", "|---|---|---|---|---|---|---|"]
ok = {k: v for k, v in S.items() if v["clean"] >= best_clean - 0.3}
for k, v in sorted(ok.items(), key=lambda kv: -kv[1]["st_p5"])[:15]:
    L.append(f"| {v['aug']} | {v['C']} | {v['gm']} | {v['clean']:.2f} | {v['st_mean']:.2f} | {v['st_p5']:.2f} | {v['nsv']} |")
(OUT / "svm_screen.md").write_text("\n".join(L) + "\n")
print("\n".join(L[-40:]))
print(f"\nTotal {time.time() - T0:.0f}s")
