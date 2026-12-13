"""PREREG addendum 14: MIX3 (0.5 C_ens + 0.5 LGf) gate vs MIX2, then F9 opened once.  python mix3.py [jobs]"""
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

from analyse import FAMS, load, metrics  # noqa: E402
from corrupt import SEV  # noqa: E402
from prep import Prep  # noqa: E402
from t4h import HERE, RES, Custom, build_train, data, lg_spec, spec, unit, units_for  # noqa: E402

J = int(sys.argv[1]) if len(sys.argv) > 1 else 14
S = (0, 1, 2)
LOG = []
DIRS = ("AB", "BA")


def log(*a):
    t = " ".join(str(x) for x in a)
    print(t, flush=True)
    LOG.append(t)


def latency(name):
    rec, pkw, ex = spec(name)
    D = data()
    Xs, ys = D["A"]
    Xa, ya = build_train(Xs, ys, rec, None, 12345, False)
    prep = Prep(**pkw).fit(Xa, X_orig=Xs)
    Za = prep.transform(Xa)
    lgcfg = None
    if name == "MIX3":
        lgcfg = dict(lg_spec("LG_m")[2]["lgx"])
        ch = json.loads((RES / "lg_cv.json").read_text())["LG_m"]["AB"]
        lgcfg["params"] = dict(lgcfg["params"], num_leaves=ch["num_leaves"], colsample_bytree=ch["colsample_bytree"])
    m = Custom(name, 2.0 ** -8, 42, lgcfg).fit(Za, ya, Xa, Xs, ys, prep)
    Xt = D["B"][0][:300]
    m.predict_raw(Xt[:1], prep.transform(Xt[:1]))
    ts = []
    for r in range(len(Xt)):
        t0 = time.perf_counter()
        x = Xt[r:r + 1]
        m.predict_raw(x, prep.transform(x))
        ts.append(1000 * (time.perf_counter() - t0))
    return float(np.median(ts))


log(f"PREREG sha256 {hashlib.sha256((HERE / 'PREREG.md').read_bytes()).hexdigest()}")
log(f"corrupt.py sha256 {hashlib.sha256((HERE / 'corrupt.py').read_bytes()).hexdigest()}")
# ---- 1. MIX3 confirm-phase units (full + LOFO)
todo = units_for("MIX3", "ens", "confirm", S)
t0 = time.time()
list(Parallel(n_jobs=J)(delayed(unit)(*u) for u in todo))
log(f"MIX3: {len(todo)} units in {time.time() - t0:.0f}s")
U = load("confirm")
A, R = U[("MIX3", "ens")], U[("MIX2", "ens")]
CE, LG = U[("C_ens", "ens")], U[("LG_m_cv", "ens")]
chk_e = all(np.array_equal(A[(d, "full", s)]["chk_ens"], CE[(d, "full", s)]["clean"]) for d in DIRS for s in S)
chk_l = all(np.array_equal(A[(d, "full", s)]["chk_lg"], LG[(d, "full", s)]["clean"]) for d in DIRS for s in S)
leak = all(np.array_equal(A[(d, "full", s)]["lk_" + n], A[(d, "full", s)]["clean"]) for d in DIRS for s in S
           for n in ("flat", "noise", "nan"))
log(f"checks: C_ens half reproduces {chk_e}; LGf half reproduces {chk_l}; leak-block check {leak}")
# ---- 2. gate vs MIX2
MA = {s: metrics(A, s) for s in S}
MR = {s: metrics(R, s) for s in S}
mean = lambda M, k: float(np.mean([M[s][k] for s in S]))  # noqa: E731
d = lambda k: mean(MA, k) - mean(MR, k)  # noqa: E731
mc, sig = [], 0
for s in S:
    b = c = 0
    for dd in DIRS:
        y = R[(dd, "full", s)]["yt"]
        r, a = R[(dd, "full", s)]["clean"] == y, A[(dd, "full", s)]["clean"] == y
        b += int(np.sum(r & ~a)); c += int(np.sum(~r & a))
    p = binomtest(c, b + c, 0.5).pvalue
    sig += p < 0.05 and b > c
    mc.append(f"{b}/{c} p={p:.3g}")
lat3, lat2 = latency("MIX3"), latency("MIX2")
g = {"clean": d("clean") >= -0.2 and sig <= 1, "sitstand": d("sit") >= -1 and d("stand") >= -1,
     "robust": d("lofo") >= 0.3 and min(d("U_" + f) for f in FAMS) >= -1, "lat": lat3 <= 10, "leak": leak}
ok = all(g.values())
keys = ["clean", "sit", "stand"] + ["U_" + f for f in FAMS] + ["lofo", "U_F6", "p5"]
log("\n| metric | MIX2 | MIX3 | diff |\n|---|---|---|---|")
for k in keys:
    log(f"| {k} | {mean(MR, k):.2f} | {mean(MA, k):.2f} | {d(k):+.2f} |")
log(f"\nMcNemar MIX2-only/MIX3-only per seed: {'; '.join(mc)}")
log(f"latency (idle, 1 thread, median per row incl. Prep): MIX3 {lat3:.2f} ms, MIX2 {lat2:.2f} ms (same run)")
log(f"gate: {g} -> {'PASS' if ok else 'FAIL'}")
# ---- 3. F9 opened once
M = {"LG0": "LG0", "C_ens": "C_ens", "MIX2": "MIX2", "LGf": "LG_m_cv", "MIX3": "MIX3"}
todo = [u for c in M.values() for u in units_for(c, "ens", "f9", S) if u[3] is None]
todo.sort(key=lambda u: u[0] not in ("C_ens", "MIX2", "MIX3"))
log(f"\n== F9 opened once: {len(todo)} units")
t0 = time.time()
list(Parallel(n_jobs=J)(delayed(unit)(*u) for u in todo))
log(f"  done in {time.time() - t0:.0f}s")
U9 = load("f9")
res = {}
for nm, c in M.items():
    u = U9[(c, "ens")]
    rep = all(np.array_equal(u[(dd, "full", s)]["clean"], U[(c, "ens")][(dd, "full", s)]["clean"]) for dd in DIRS for s in S)
    acc = {k: [] for k in ("all", "tilt", "window", "desync")}
    for dd in DIRS:
        for s in S:
            v = u[(dd, "full", s)]
            for k, p in v.items():
                if k.startswith("F9_"):
                    a = 100 * np.mean(p == v["yt"])
                    acc["all"].append(a)
                    acc[["tilt", "window", "desync"][int(k.split("_s")[1]) % 3]].append(a)
    res[nm] = {k: float(np.mean(x)) for k, x in acc.items()} | {"p5": float(np.percentile(acc["all"], 5)),
                                                                "reproduces_confirm": rep}
log("\n| model | F9 overall | tilt | window length | desync | F9 p5 | clean reproduces |\n|---|---|---|---|---|---|---|")
for nm, r in res.items():
    log(f"| {nm} | {r['all']:.2f} | {r['tilt']:.2f} | {r['window']:.2f} | {r['desync']:.2f} | {r['p5']:.1f} | "
        f"{r['reproduces_confirm']} |")
f9ok = res["MIX3"]["all"] >= res["MIX2"]["all"] - 0.3
adopt = ok and f9ok
log(f"\nRule: gate {'PASS' if ok else 'FAIL'}; F9(MIX3) {res['MIX3']['all']:.2f} >= F9(MIX2) {res['MIX2']['all']:.2f} - 0.3: "
    f"{f9ok} -> **{'MIX3 ADOPTED' if adopt else 'MIX2 stays'}**")
(RES / "mix3.json").write_text(json.dumps({"gate": g, "gate_pass": ok, "lat": [lat3, lat2], "f9": res, "adopt": adopt,
                                           "mix3": {k: mean(MA, k) for k in keys}, "mix2": {k: mean(MR, k) for k in keys}},
                                          indent=1))
(RES / "mix3.md").write_text("\n".join(LOG) + "\n")
