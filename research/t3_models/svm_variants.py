"""T3 RBF-SVM phase C: input squashing against spikes, then the grid extended around the winner.

Why: the RBF kernel uses squared distance, so one large outlier cell (S6 spikes) dominates ||x - sv||^2 even
after the pipeline's +-10 clip; trees only compare thresholds and are not affected. A tighter cap on the
SVM input bounds the effect of any single cell. Applied AFTER the T2 pipeline, to train, test and stress
rows alike (it is part of the model, not of the shared preprocessing):
  clip c :  z -> clip(z, -c, c)
  tanh c :  z -> c * tanh(z / c)        (smooth cap; ~identity for |z| << c)
Plans:
  C1  squash in {clip 10 (= current), clip 5, clip 4, clip 3, tanh 3, tanh 2} x 3 cells from phase B, aug mix0.5
  C3  fine grid: clip {3, 2.5, 2} x log2 C {3..9} x log2 gamma {-9.5, -9, -8.5, -8}
  C4  edge probe: clip {2, 1.5} x log2 C {1, 2, 3} x log2 gamma {-8, -7.5, -7}
  C2  extended grid log2 C {1,3,5,7,9} x log2 gamma {-13..-9} with the best squash of C1 (rule: best p5 with
      clean not below the clip-10 cell by more than 0.3, averaged over the 3 cells), aug mix0.5
Stress: 13 scenarios x 3 seeds x 2 directions, as in phases A/B. One log line per finished job.

Run: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python research/t3_models/svm_variants.py --plan C1 [--jobs 8]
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
ap.add_argument("--plan", required=True, choices=["C1", "C2", "C3", "C4"])
ap.add_argument("--jobs", type=int, default=8)
args = ap.parse_args()
STRESS_SEEDS = (0, 1, 2)
LOG = OUT / f"svm_{args.plan}_jobs.log"


def squash_fn(sq):
    kind, c = sq.split()
    c = float(c)
    return (lambda Z: np.clip(Z, -c, c)) if kind == "clip" else (lambda Z: c * np.tanh(Z / c))


class Squashed:
    """Wraps a fitted HARPreprocessor so that transform() also applies the squash."""
    def __init__(self, prep, f):
        self.prep, self.f = prep, f

    def transform(self, X):
        return self.f(self.prep.transform(X))


def job(aug, lc, lg, sq, d):
    t0 = time.time()
    F = T.fold(d, aug)
    f = squash_fn(sq)
    F = dict(F, Za=f(F["Za"]), Zt=f(F["Zt"]), prep=Squashed(F["prep"], f))
    m = SVC(C=2.0 ** lc, gamma=2.0 ** lg, cache_size=800).fit(F["Za"], F["ya"])
    fit_s = time.time() - t0
    r = T.score({"m": FastSVC(m).predict}, F, STRESS_SEEDS, holdout=False)["m"]
    with open(LOG, "a") as fh:
        fh.write(f"{time.strftime('%H:%M:%S')} done {aug} {sq} log2C={lc} log2g={lg} {d} fit {fit_s:.0f}s "
                 f"total {time.time() - t0:.0f}s nSV {int(m.n_support_.sum())} clean {100 * np.mean(r['pred'] == F['yt']):.2f}\n")
    return (aug, lc, lg, sq, d), dict(pred=r["pred"].tolist(), stress=r["stress"], nsv=int(m.n_support_.sum()),
                                      fit_s=fit_s, clean=float(np.mean(r["pred"] == F["yt"])))


def summ(res, k):
    rr = [res[k + (d,)] for d in ("A->B", "B->A")]
    v = 100 * np.array([x for r in rr for sc in r["stress"] for x in r["stress"][sc]])
    return dict(aug=k[0], log2C=k[1], log2g=k[2], squash=k[3], clean_AB=100 * rr[0]["clean"], clean_BA=100 * rr[1]["clean"],
                clean=50 * (rr[0]["clean"] + rr[1]["clean"]), st_mean=float(v.mean()), st_p5=float(np.percentile(v, 5)),
                nsv=int(np.mean([r["nsv"] for r in rr])),
                per_scen={sc: 50 * float(np.mean(rr[0]["stress"][sc]) + np.mean(rr[1]["stress"][sc])) for sc in rr[0]["stress"]},
                pred=rr[0]["pred"] + rr[1]["pred"])


T0 = time.time()
LOG.write_text("")
if args.plan == "C1":
    SQ = ["clip 10", "clip 5", "clip 4", "clip 3", "tanh 3", "tanh 2"]
    cells = [(4, -9), (1, -11), (5, -10)]
    keys = [("mix0.5", lc, lg, sq) for sq in SQ for lc, lg in cells]
elif args.plan == "C4":
    # edge probe beyond the C3 winner (tightest clip, largest gamma, smallest C)
    keys = [("mix0.5", lc, lg, sq) for sq in ("clip 2", "clip 1.5")
            for lc, lg in itertools.product((1, 2, 3), (-8, -7.5, -7))]
elif args.plan == "C3":
    # fine grid (half steps in gamma) incl. gamma above the C2 edge, and tighter clips
    keys = [("mix0.5", lc, lg, sq) for sq in ("clip 3", "clip 2.5", "clip 2")
            for lc, lg in itertools.product(range(3, 10), (-9.5, -9, -8.5, -8))]
else:
    C1 = json.load(open(OUT / "svm_C1.json"))
    sq = C1["_best_squash"]
    keys = [("mix0.5", lc, lg, sq) for lc, lg in itertools.product([1, 3, 5, 7, 9], range(-13, -8))]
jobs = [k + (d,) for k in keys for d in ("A->B", "B->A")]
jobs.sort(key=lambda j: (-j[2], j[1]))
print(f"plan {args.plan}: {len(jobs)} jobs", flush=True)
res = dict(Parallel(n_jobs=args.jobs)(delayed(job)(*j) for j in jobs))
S = {"|".join(map(str, k)): summ(res, k) for k in keys}

L = [f"# T3 RBF-SVM phase {args.plan}", "", f"Stress: 13 scenarios x {len(STRESS_SEEDS)} seeds x 2 directions. aug = mix0.5.", "",
     "| squash | log2 C | log2 gamma | clean A->B | clean B->A | clean | stress mean | p5 | S5 noise 1.0 | S6 spikes 0.05 | SVs |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
for v in sorted(S.values(), key=lambda v: (v["squash"], v["log2C"], v["log2g"])):
    L.append(f"| {v['squash']} | {v['log2C']} | {v['log2g']} | {v['clean_AB']:.2f} | {v['clean_BA']:.2f} | {v['clean']:.2f} | "
             f"{v['st_mean']:.2f} | {v['st_p5']:.2f} | {v['per_scen']['S5 noise 1.0']:.1f} | {v['per_scen']['S6 spikes 0.05']:.1f} | {v['nsv']} |")
if args.plan == "C1":
    agg = {}
    for sq in SQ:
        vs = [S[f"mix0.5|{lc}|{lg}|{sq}"] for lc, lg in cells]
        agg[sq] = (np.mean([v["clean"] for v in vs]), np.mean([v["st_mean"] for v in vs]), np.mean([v["st_p5"] for v in vs]))
    ref = agg["clip 10"][0]
    best = max([sq for sq in SQ if agg[sq][0] >= ref - 0.3], key=lambda sq: agg[sq][2])
    L += ["", "Averaged over the 3 cells:", "", "| squash | clean | stress mean | p5 |", "|---|---|---|---|"]
    L += [f"| {sq} | {a[0]:.2f} | {a[1]:.2f} | {a[2]:.2f} |" for sq, a in agg.items()]
    L += ["", f"Best squash (best p5 with clean >= clip-10 clean - 0.3): **{best}**"]
    S["_best_squash"] = best
json.dump(S, open(OUT / f"svm_{args.plan}.json", "w"))
(OUT / f"svm_{args.plan}.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
print(f"\nTotal {time.time() - T0:.0f}s", flush=True)
