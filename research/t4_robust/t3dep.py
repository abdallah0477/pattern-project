"""The DEPLOYED T3 model (soft_platt_Jrob[SVM + xgb_d4_n500 + SVM noise1.0]) rebuilt per direction and scored
under the T4 protocol, for comparison with C_ens (not an adoption candidate).

Per (direction, aug seed i, held family):
  * members = the T3 members (same classes and hyperparameters), each with its T3 augmentation expressed as a T4
    recipe: SVM and XGB 'mix0.5' = BASE; noise SVM ('noise', 1.0) = 2 copies aff + n1.0. build_train drops the
    primitives of the held family (aff -> F1, noise -> F3), exactly as for the T4 candidates;
  * combiner = T3's: Platt calibrators + soft-vote weights on a simplex grid chosen by Jrob on inner 5-fold OOF
    over the training device (clean + 13 src.stress scenarios). The combiner has SEEN the stress families, so in a
    held unit the scenarios of that family are replaced by the clean OOF rows (F1: S2-S4, F3: S5, F4: S7, F5: S6);
  * held units: F1, F3 (augmentation + combiner) and F4, F5 (combiner only); full unit scores every family + F6.
Output: results/units/confirm/T3dep__ens__{AB|BA}__{held|full}__s{i}.npz (readable by analyse.py).
python t3dep.py [jobs]
"""
import copy
import os
import sys
import time

THREADS = os.environ.get("UNIT_THREADS", "2")
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = THREADS
os.environ["XGB_THREADS"] = THREADS

import numpy as np  # noqa: E402

from t4h import BASE, FAMS, RES, ROOT, SEALED, SEV, base_offset, build_train, corrupt, data, ref_stats  # noqa: E402

sys.path.insert(0, str(ROOT / "research" / "t3_ensemble"))
import batches  # noqa: E402
import ens_combine as C  # noqa: E402
import ens_core as E  # noqa: E402
from src.preprocess import HARPreprocessor  # noqa: E402
from src.stress import SCEN, stress  # noqa: E402

ALL = {m.name: m for ms in batches.B.values() for m in ms}
OUTS = ["svm_C3_g-8_clip2_mix0.5", "xgb_d4_n500", "svm_C3_g-8_clip2_noise1.0"]
BASE_OF = {"svm_C3_g-8_clip2_mix0.5": "svm_C3_g-8_clip2_mix0.5", "xgb_d4_n500": "xgb_d4",
           "svm_C3_g-8_clip2_noise1.0": "svm_C3_g-8_clip2_noise1.0"}
RECIPE = {"mix0.5": BASE, "noise1.0": [("aff", "n1.0"), ("aff", "n1.0")]}
AUG = {OUTS[0]: "mix0.5", OUTS[1]: "mix0.5", OUTS[2]: "noise1.0"}
RULE = dict(kind="soft", cal="platt", obj="Jrob")
SCEN_FAM = {"F1": ("S2", "S3", "S4"), "F3": ("S5",), "F4": ("S7",), "F5": ("S6",)}


def member(o):
    m = copy.deepcopy(ALL[BASE_OF[o]])
    if m.kind == "xgb":
        m.stages = [500]
    return m


def fit_all(Xs, ys, seed, held, held_is_A):
    preps, fitted = {}, {}
    for aug in ("mix0.5", "noise1.0"):
        Xa, ya = build_train(Xs, ys, RECIPE[aug], held, seed, held_is_A)
        preps[aug] = HARPreprocessor().fit(Xa)
        Za = preps[aug].transform(Xa)
        for o in OUTS:
            if AUG[o] == aug:
                fitted[o] = member(o).fit(Za, ya, np.zeros(len(ya), int), rs=seed % 1000)
    return preps, fitted


def scores(preps, fitted, X):
    Z = {k: p.transform(X) for k, p in preps.items()}
    return {o: fitted[o].score_all(Z[AUG[o]])[o] for o in OUTS}


class FakeData:
    pass


def unit(direction, held, i):
    tag = direction.replace("->", "")
    out = RES / "units" / "confirm" / f"T3dep__ens__{tag}__{held or 'full'}__s{i}.npz"
    if out.exists():
        return str(out)
    t0 = time.time()
    D = data()
    (Xs, ys), (Xt, yt) = (D["A"], D["B"]) if direction == "A->B" else (D["B"], D["A"])
    held_is_A = direction == "B->A"
    s0 = 12345 if direction == "A->B" else 12346
    # ---- combiner: inner 5-fold OOF on the training device (T3 protocol)
    inn = {o: [] for o in OUTS}
    yv, ids = [], []
    drop = SCEN_FAM.get(held, ())
    for f, (tr, va) in enumerate(E.inner_splits(ys, seed=1000 + i)):
        preps, fitted = fit_all(Xs[tr], ys[tr], E.inner_seed(s0, i, f), held, held_is_A)
        sets = [Xs[va]] + [Xs[va] if sc[:2] in drop else stress(Xs[va], sc, E.INNER_STRESS_SEED + f, held_is_A)
                           for sc in SCEN]
        sc_ = [scores(preps, fitted, x) for x in sets]
        for o in OUTS:
            inn[o].append(np.stack([s[o] for s in sc_]))
        yv.append(ys[va])
        ids.append(va)
    Dd = FakeData()
    Dd.names, Dd.ovo, Dd.inn, Dd.out = OUTS, {}, {}, {}
    Dd.yin, Dd.ids = {"X": np.concatenate(yv)}, {"X": np.concatenate(ids)}
    for o in OUTS:
        Dd.inn[(o, "X")] = np.concatenate(inn[o], 1).astype(np.float64)
        Dd.out[(o, "X")] = Dd.inn[(o, "X")][:1]
        Dd.ovo[o] = Dd.inn[(o, "X")].shape[-1] == 15
    _, info = C.rule_predict(RULE, Dd, "X")
    cals = C.calibrators(Dd, "X", "platt", "all")
    w = info["w"]
    # ---- outer members on the full training device
    preps, fitted = fit_all(Xs, ys, s0 + 1000 * i, held, held_is_A)

    def predict(X):
        S = scores(preps, fitted, X)
        return sum(wk * cals[o](S[o]) for wk, o in zip(w, OUTS)).argmax(-1).astype(np.int8)

    ref, base = ref_stats(Xs), base_offset(held_is_A)
    fams = [held] if held is not None else FAMS + [SEALED]
    res = {}
    if held is None:
        res["clean"] = predict(Xt)
    for fam in fams:
        for lv in range(len(SEV[fam])):
            for sd in range(100 + 10 * i, 106 + 10 * i):
                res[f"{fam}_l{lv}_s{sd}"] = predict(corrupt(Xt, fam, lv, sd + (500 if held_is_A else 0), ref, base))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, yt=yt.astype(np.int8), w=np.array(w), t_all=time.time() - t0, **res)
    os.replace(tmp, out)
    return f"{out.name} w={np.round(w, 2).tolist()} {time.time() - t0:.0f}s"


if __name__ == "__main__":
    from joblib import Parallel, delayed
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    todo = [(d, h, i) for i in (0, 1, 2) for d in ("A->B", "B->A") for h in (None, "F1", "F3", "F4", "F5")]
    print(f"{len(todo)} units", flush=True)
    t0 = time.time()
    for r in Parallel(n_jobs=jobs, return_as="generator_unordered")(delayed(unit)(*u) for u in todo):
        print(f"[{time.time() - t0:6.0f}s] {r}", flush=True)
    print("done", flush=True)
