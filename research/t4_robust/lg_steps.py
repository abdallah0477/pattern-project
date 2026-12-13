"""PREREG addenda 10-11: greedy LightGBM steps S2, S3, S4, S5, S1, then S6 (inner-CV grid).  python lg_steps.py [jobs]"""
import hashlib
import json
import os
import sys
import time

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from analyse import FAMS, load, metrics  # noqa: E402
from prep import Prep  # noqa: E402
from t4h import HERE, LGX, RES, build_train, data, lg_spec, unit, units_for  # noqa: E402

JOBS = int(sys.argv[1]) if len(sys.argv) > 1 else 14
S = (0, 1, 2)
LOG = []


def log(*a):
    t = " ".join(str(x) for x in a)
    print(t, flush=True)
    LOG.append(t)


def run(cand):
    todo = units_for(cand, "ens", "confirm", S)
    t0 = time.time()
    list(Parallel(n_jobs=JOBS)(delayed(unit)(*u) for u in todo))
    log(f"  ran {cand}: {len(todo)} units in {time.time() - t0:.0f}s")


def key(cand):
    return ("LG0", "ens") if cand == "LG_0" else (cand, "ens")


def latency(cand):
    rec, pkw, ex = lg_spec(cand.replace("_cv", ""))
    D = data()
    Xs, ys = D["A"]
    Xa, ya = build_train(Xs, ys, rec, None, 12345, False)
    prep = Prep(**pkw).fit(Xa, X_orig=Xs)
    cfg = ex["lgx"]
    if cand.endswith("_cv"):
        ch = json.loads((RES / "lg_cv.json").read_text())[cand.rsplit("_", 1)[0]]["AB"]
        cfg = dict(cfg, params=dict(cfg["params"], num_leaves=ch["num_leaves"], colsample_bytree=ch["colsample_bytree"]))
    m = LGX(**cfg).fit(Xa, ya, Xs, prep, 42)
    Xt = D["B"][0][:300]
    m.predict_raw(Xt[:1])
    t0 = time.perf_counter()
    for r in range(len(Xt)):
        m.predict_raw(Xt[r:r + 1])
    return 1000 * (time.perf_counter() - t0) / len(Xt)


def gate(cand, ref, s6=False):
    U = load("confirm")
    A, R = U[key(cand)], U[key(ref)]
    MA = {s: metrics(A, s) for s in S}
    MR = {s: metrics(R, s) for s in S}
    mean = lambda M, k: float(np.mean([M[s][k] for s in S]))  # noqa: E731
    d = lambda k: mean(MA, k) - mean(MR, k)  # noqa: E731
    mc, sig = [], 0
    for s in S:
        b = c = 0
        for dd in ("AB", "BA"):
            y = R[(dd, "full", s)]["yt"]
            r, a = R[(dd, "full", s)]["clean"] == y, A[(dd, "full", s)]["clean"] == y
            b += int(np.sum(r & ~a)); c += int(np.sum(~r & a))
        p = binomtest(c, b + c, 0.5).pvalue
        sig += p < 0.05 and b > c
        mc.append(f"{b}/{c} p={p:.3g}")
    leak = all(np.array_equal(A[(dd, "full", s)]["lk_" + n], A[(dd, "full", s)]["clean"])
               for dd in ("AB", "BA") for s in S for n in ("flat", "noise", "nan"))
    lat = latency(cand)
    g = {"clean": d("clean") >= -0.2 and sig <= 1, "sitstand": d("sit") >= -1 and d("stand") >= -1,
         "lat": lat <= 10, "leak": leak}
    if s6:
        g["robust"] = d("lofo") >= -0.3
    else:
        g["robust"] = d("lofo") >= 0.5 and min(d("U_" + f) for f in FAMS) >= -1
    row = {k: round(mean(MA, k), 2) for k in ["clean", "sit", "stand"] + ["U_" + f for f in FAMS] + ["lofo", "U_F6", "p5"]}
    log(f"  {cand} vs {ref}: " + ", ".join(f"{k} {v} ({v - mean(MR, k):+.2f})" for k, v in row.items()))
    log(f"  McNemar ref-only/cand-only per seed: {'; '.join(mc)} | latency {lat:.2f} ms | leak-block check {leak}")
    ok = all(g.values())
    log(f"  gate: {g} -> {'ADOPT' if ok else 'reject'}")
    return ok, row, lat


def cv_grid(ref):
    """S6: per direction, 3-fold stratified CV on the ORIGINAL rows of the training device only."""
    rec, pkw, ex = lg_spec(ref)
    D = data()
    grid = [(nl, cs) for nl in (15, 31) for cs in (0.3, 0.5)]
    out = {}
    for dd, (dev, held_is_A) in {"AB": ("A", False), "BA": ("B", True)}.items():
        Xs, ys = D[dev]

        def one(nl, cs, tr, va, f):
            Xa, ya = build_train(Xs[tr], ys[tr], rec, None, 777 + f, held_is_A)
            prep = Prep(**pkw).fit(Xa, X_orig=Xs[tr])
            cfg = dict(ex["lgx"], params=dict(ex["lgx"]["params"], num_leaves=nl, colsample_bytree=cs))
            m = LGX(**cfg).fit(Xa, ya, Xs[tr], prep, 42)
            return (nl, cs), float(np.mean(m.predict_raw(Xs[va]) == ys[va]))
        folds = list(StratifiedKFold(3, shuffle=True, random_state=0).split(Xs, ys))
        res = Parallel(n_jobs=JOBS)(delayed(one)(nl, cs, tr, va, f) for nl, cs in grid for f, (tr, va) in enumerate(folds))
        acc = {g: np.mean([a for gg, a in res if gg == g]) for g in grid}
        best = max(grid, key=lambda g: (round(acc[g], 4), g == (15, 0.3)))
        log(f"  S6 inner CV ({dd}, training device {dev} only): " + ", ".join(f"{g}: {100 * a:.2f}" for g, a in acc.items())
            + f" -> {best}")
        out[dd] = {"num_leaves": best[0], "colsample_bytree": best[1]}
    return out


def main():
    log(f"PREREG sha256 {hashlib.sha256((HERE / 'PREREG.md').read_bytes()).hexdigest()}")
    flags, ref = "", "LG_0"
    hist = []
    for step, letter in (("S2 sort", "s"), ("S3 level-free", "l"), ("S4 smoothing", "m"),
                         ("S5 sensor dropout", "d"), ("S1 NaN injection", "n")):
        cand = "LG_" + flags + letter
        log(f"\n== {step}: {cand} vs reference {ref}")
        run(cand)
        ok, row, lat = gate(cand, ref)
        hist.append((step, cand, ok, row, lat))
        if ok:
            flags, ref = flags + letter, cand
    log(f"\n== S6 grid on reference {ref}")
    cv = cv_grid(ref)
    allcv = json.loads((RES / "lg_cv.json").read_text()) if (RES / "lg_cv.json").exists() else {}
    allcv[ref] = cv
    (RES / "lg_cv.json").write_text(json.dumps(allcv, indent=1))
    if all(v == {"num_leaves": 15, "colsample_bytree": 0.3} for v in cv.values()):
        log("  inner CV keeps the default (15, 0.3) in both directions: nothing to gate")
    else:
        cand = ref + "_cv"
        run(cand)
        ok, row, lat = gate(cand, ref, s6=True)
        hist.append(("S6 grid", cand, ok, row, lat))
        if ok:
            ref = cand
    log(f"\nFINAL LGf = {ref}")
    (RES / "lg_steps.json").write_text(json.dumps({"final": ref, "steps": hist}, indent=1, default=str))
    (RES / "lg_steps.md").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
