"""Single-row latency (1 thread) of members and ensembles: raw 561-row -> transform_row -> member scores -> combiner.

Uses models fitted on A->B seed 0 (refitted here, same data as the outer fold), 500 rows of device B (30 warm-up).
SVM path = FastSVC float32 decisions (labels identical to SVC.predict, svm_fast.py); XGB = Booster.inplace_predict
on a numpy row with nthread=1; HGB = sklearn predict_proba. Combiner cost (Platt + weighted mean / LR meta) is
measured on top. Writes results/latency.json {config: {total_us, parts}}.

Run: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python research/t3_ensemble/latency.py --members a,b,...
"""
import argparse
import json
import time

import numpy as np
from threadpoolctl import threadpool_limits

import batches
import ens_core as E
from src.preprocess import HARPreprocessor
from svm_fast import FastSVC

ap = argparse.ArgumentParser()
ap.add_argument("--members", required=True)
ap.add_argument("--ens", default="", help="name=memberA+memberB[+..];... combos to time (soft vote with Platt)")
a = ap.parse_args()
ALL = {n: m for ms in batches.B.values() for m in ms for n in [m.name]}
want = a.members.split(",")
Xs, ys, Xt, yt, s0, _ = E.source_target("A->B")
rows = Xt[:530]
path = E.OUT / "latency.json"
LAT = json.load(open(path)) if path.exists() else {}
fns = {}
PREP = {}
for full in want:
    base = full.split("_n")[0] if full.startswith("xgb_") and "_n" in full else full
    ntree = int(full.rsplit("_n", 1)[1]) if base != full else None
    m = ALL[base]
    akey = m.aug if isinstance(m.aug, str) else tuple(m.aug)
    Xa, ya, oid = E.aug_with_ids(Xs, ys, s0, akey)
    if akey not in PREP:
        PREP[akey] = HARPreprocessor().fit(Xa)
    prep = PREP[akey]
    if m.kind == "xgb" and ntree:
        m.params = dict(m.params)
        m.stages = None
        m.params["n_estimators"] = ntree
    m.fit(prep.transform(Xa), ya, oid, rs=0)
    clip = m.clip
    if m.kind == "svm":
        f32 = FastSVC(m.model, dtype=np.float32)
        fns[full] = (prep, lambda z, f=f32: f.decisions(z))
    elif m.kind == "xgb":
        bst = m.model.get_booster()
        bst.set_param({"nthread": 1})
        fns[full] = (prep, lambda z, b=bst: b.inplace_predict(z[None]))
    else:
        fns[full] = (prep, lambda z, mm=m.model: mm.predict_proba(z[None]))
    fns[full] = (fns[full][0], fns[full][1], clip)


def timeit(f):
    for x in rows[:30]:
        f(x)
    t = []
    for x in rows[30:]:
        s = time.perf_counter(); f(x); t.append(time.perf_counter() - s)
    return float(np.median(t) * 1e6)


with threadpool_limits(limits=1):
    prep0 = next(iter(fns.values()))[0]
    t_prep = timeit(lambda x: prep0.transform_row(x))
    for n, (prep, f, clip) in fns.items():
        tot = timeit(lambda x: f(np.clip(prep.transform_row(x), -clip, clip) if clip else prep.transform_row(x)))
        LAT[f"single:{n}"] = dict(total_us=tot, parts=dict(transform_row=t_prep, model=tot - t_prep))
        print(f"single:{n}: {tot:.0f} µs", flush=True)
    for spec in [s for s in a.ens.split(";") if s]:
        name, mem = spec.split("=")
        mem = mem.split("+")
        P = np.random.default_rng(0).random((6, 2))

        preps = []
        for m in mem:
            if all(fns[m][0] is not q for q in preps):
                preps.append(fns[m][0])
        pidx = [next(k for k, q in enumerate(preps) if q is fns[m][0]) for m in mem]

        def ens(x):
            zs = [q.transform_row(x) for q in preps]          # one transform per distinct preprocessor
            outs = []
            for m, k in zip(mem, pidx):
                z = zs[k]
                outs.append(np.ravel(fns[m][1](np.clip(z, -fns[m][2], fns[m][2]) if fns[m][2] else z)))
            ps = []
            for o in outs:
                if len(o) == 15:                                   # SVM: Platt on ovr-shaped decision
                    s = E.ovr_from_ovo(o.reshape(1, -1))[0]
                    p = 1 / (1 + np.exp(-(P[:, 0] * s + P[:, 1])))
                    ps.append(p / p.sum())
                else:
                    ps.append(o)
            return int(np.argmax(sum(ps) / len(ps)))
        tot = timeit(ens)
        LAT[name] = dict(total_us=tot, n_preps=len(preps), parts={m: LAT.get(f"single:{m}", {}).get("total_us") for m in mem})
        print(f"{name}: {tot:.0f} µs", flush=True)
json.dump(LAT, open(path, "w"), indent=1)
