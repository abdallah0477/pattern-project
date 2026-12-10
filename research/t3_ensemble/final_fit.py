"""Deployable final models fitted on ALL labelled data (device A + device B).

Same protocol as the study, with the A+B pool as the "training device":
  * members are fitted on augment(A+B) (augmentation seed 2468; each member's own augmentation / preprocessor);
  * the combiner (Platt calibrators, soft-vote weights on Jrob, or the stacking LR) is fitted on inner 5-fold OOF
    over the ORIGINAL A+B rows (stratified by class x device; augmentation inside each inner-train fold only; inner
    validation scored clean + under the 13 stress scenarios, stress seed 50+fold), exactly as ens_combine does;
  * there is no unseen device left, so no test accuracy exists for these files: the performance estimates are the
    leave-one-device-out numbers of the study. We report the inner-OOF J of each model as a sanity check.
Checks: predict_row (transform_row + per-member single-row scorers) == batch predict on 2,000 raw rows incl. stressed
rows with NaN/inf cells; single-row latency (1 thread, median of 500).

Run: OMP_NUM_THREADS=3 python research/t3_ensemble/final_fit.py --xgb xgb_d4_n500
"""
import argparse
import copy
import json
import time

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

import sys
sys.path[:0] = [str(__import__("pathlib").Path(__file__).resolve().parent)]
import batches
import ens_combine as C
import ens_core as E
from deploy import DeployedModel
from src.preprocess import HARPreprocessor
from src.stress import SCEN, stress

ap = argparse.ArgumentParser()
ap.add_argument("--xgb", default="xgb_d4_n500")
ap.add_argument("--jobs", type=int, default=5)
a = ap.parse_args()
ALL = {m.name: m for ms in batches.B.values() for m in ms}
SEED = 2468
S, SP = "svm_C3_g-8_clip2_mix0.5", "svm_C3_g-8_clip2_noise1.0"
FINALS = {
    "final_svm_ref": (dict(kind="single"), [S]),
    "final_soft_platt_Jrob_SVM+XGB+SVMnoise1.0": (dict(kind="soft", cal="platt", obj="Jrob"), [S, a.xgb, SP]),
    "final_stack_lr_SVM+XGB": (dict(kind="stack"), [S, a.xgb]),
}
STUDY = {"final_svm_ref": "single:" + S,
         "final_soft_platt_Jrob_SVM+XGB+SVMnoise1.0": f"soft_platt_Jrob[SVM+{a.xgb}+{SP}]",
         "final_stack_lr_SVM+XGB": f"stack_lr[SVM+{a.xgb}]"}
OUTS = list(dict.fromkeys(o for _, m in FINALS.values() for o in m))


def member(out):
    if out in ALL:
        return copy.deepcopy(ALL[out])
    return copy.deepcopy(ALL[out.rsplit("_n", 1)[0]])


def akey(m):
    return m.aug if isinstance(m.aug, str) else str(tuple(m.aug))


XA, yA = E.T.data()["A"]
XB, yB = E.T.data()["B"]
X, y = np.vstack([XA, XB]), np.concatenate([yA, yB])
dev = np.r_[np.zeros(len(yA), int), np.ones(len(yB), int)]
SPLITS = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y * 2 + dev))
for tr, va in SPLITS:
    assert not len(np.intersect1d(tr, va))


def fit_members(Xtr, ytr, ids, seed, outs):
    preps, fitted, done = {}, {}, {}
    for o in outs:
        m = member(o)
        base = m.name
        if base in done:
            fitted[o] = done[base]
            continue
        Xa, ya, oid = E.aug_with_ids(Xtr, ytr, seed, m.aug if isinstance(m.aug, str) else tuple(m.aug), ids=ids)
        if akey(m) not in preps:
            preps[akey(m)] = HARPreprocessor().fit(Xa)
        m.fit(preps[akey(m)].transform(Xa), ya, oid, rs=0)
        fitted[o] = done[base] = m
    return preps, fitted


def inner(f):
    tr, va = SPLITS[f]
    with threadpool_limits(limits=3):
        preps, fitted = fit_members(X[tr], y[tr], tr, SEED + 100 * (f + 1), OUTS)
        Xv = [X[va]] + [stress(X[va], sc, E.INNER_STRESS_SEED + f, False) for sc in SCEN]
        out = {}
        for o in OUTS:
            m = fitted[o]
            Zs = [preps[akey(m)].transform(x) for x in Xv]
            out[o] = np.stack([m.score_all(z)[o] for z in Zs])
    return f, out


t0 = time.time()
res = dict(Parallel(n_jobs=a.jobs)(delayed(inner)(f) for f in range(5)))
print(f"inner OOF done {time.time() - t0:.0f}s", flush=True)
va_all = np.concatenate([SPLITS[f][1] for f in range(5)])


class FakeData:                      # the structure ens_combine.rule_predict expects, direction key "AB+"
    pass


D = FakeData()
D.names, D.ovo, D.inn, D.out, D.yin, D.ids = OUTS, {}, {}, {}, {"AB+": y[va_all]}, {"AB+": va_all}
for o in OUTS:
    D.inn[(o, "AB+")] = np.concatenate([res[f][o] for f in range(5)], 1).astype(np.float64)
    D.out[(o, "AB+")] = D.inn[(o, "AB+")][:1]            # placeholder (no outer test set)
    D.ovo[o] = D.inn[(o, "AB+")].shape[-1] == 15

with threadpool_limits(limits=8):
    preps, fitted = fit_members(X, y, np.arange(len(y)), SEED, OUTS)
print(f"final members fitted {time.time() - t0:.0f}s", flush=True)

rows = np.vstack([XA[:700], XB[:700], stress(XB[:300], "S7 5 cells", 0, False), stress(XA[:300], "S5 noise 0.5", 0, True)])
LAT = {}
for name, (rule, outs) in FINALS.items():
    D.names = outs
    _, info = C.rule_predict(rule, D, "AB+")         # outer part is a placeholder; info = inner-OOF fit
    state = {}
    if rule["kind"] == "stack":
        state = dict(lr=info["_lr"], mu=info["_mu"], sd=info["_sd"])
    elif rule["kind"] != "single":
        cals = C.calibrators(D, "AB+", rule.get("cal", "platt"), rule.get("rows", "all"))
        state = dict(cals=[cals[o] for o in outs], w=info["w"])
    used = {akey(fitted[o]) for o in outs}
    dm = DeployedModel({k: v for k, v in preps.items() if k in used}, [fitted[o] for o in outs], rule, state,
                       dict(member_outputs=outs))
    pb = dm.predict(rows)
    pr = np.array([dm.predict_row(r) for r in rows])
    agree = float(np.mean(pb == pr))
    with threadpool_limits(limits=1):
        for r in rows[:30]:
            dm.predict_row(r)
        t = []
        for r in rows[30:530]:
            s = time.perf_counter(); dm.predict_row(r); t.append(time.perf_counter() - s)
    lat = float(np.median(t) * 1e6)
    fn = E.ROOT / "models" / f"{name}.joblib"
    joblib.dump(dm, fn, compress=3)
    side = dict(config=name, study_config=STUDY[name], rule=rule, members=outs, member_specs=[fitted[o].spec() for o in outs],
                training_data="devices A + B, all 7,209 labelled rows, + each member's augmentation (seed 2468)",
                combiner_fitted_on="inner stratified (class x device) 5-fold OOF over the original A+B rows, "
                                   "clean + 13 stress scenarios; augmentation inside inner-train folds only",
                combiner_state={k: v for k, v in info.items() if not k.startswith("_") and k != "curve"},
                inner_oof_J=info.get("J"),
                predict_row_equals_predict=agree, rows_checked=len(rows),
                latency_us_predict_row_1thread=lat,
                performance="no unseen device remains; use the leave-one-device-out study numbers "
                            "(research/t3_ensemble/results/SUMMARY.md) for this configuration",
                load="sys.path += ['research/t3_ensemble', 'research/t3_models']; m = joblib.load(path); "
                     "m.predict(X_raw) or m.predict_row(x_raw_561)")
    json.dump(side, open(fn.with_suffix(".json"), "w"), indent=1, default=str)
    LAT[name] = lat
    print(f"{name}: predict_row == predict on {agree * 100:.2f}% of {len(rows)} rows, latency {lat:.0f} µs, "
          f"inner J {side['inner_oof_J']}, state {side['combiner_state']}", flush=True)
json.dump(LAT, open(E.OUT / "final_latency.json", "w"), indent=1)
print(f"total {time.time() - t0:.0f}s")
