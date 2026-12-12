"""Sit/stand specialist on top of C_ens ens (PREREG addendum 3).

One unit fits the C_ens ensemble + the specialists once and writes one npz per variant, named like the T4 units
(cand__ens__dir__held__s{i}.npz) so analyse.load() reads them:
  Cchk  = C_ens ens re-run (must equal the existing C_ens units)
  SS1   = primary (soft, binary SVM, all features)      SS1h = hard override
  SS2   = SS1 on posture features                       SS3  = binary XGB, soft
python ss.py [jobs]
"""
import os
import sys
import time

THREADS = os.environ.get("UNIT_THREADS", "2")
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = THREADS
os.environ["XGB_THREADS"] = THREADS

import numpy as np  # noqa: E402

from t4h import (COMBOS, FAMS, GROUPS, RES, SEALED, SEV, Ens, Prep, base_offset, build_train, corrupt,  # noqa: E402
                 data, ref_stats, units_for)

SIT, STAND = 3, 4
VARIANTS = ["Cchk", "SS1", "SS1h", "SS2", "SS3"]


class Spec:
    def __init__(self, kind="svm", cols=None):
        self.kind, self.cols = kind, cols

    def fit(self, Z, y):
        m = (y == SIT) | (y == STAND)
        Zs = Z[m] if self.cols is None else Z[m][:, self.cols]
        t = (y[m] == STAND).astype(int)
        if self.kind == "svm":
            from sklearn.svm import SVC
            g = 2.0 ** -8 * (Z.shape[1] / Zs.shape[1])
            self.m = SVC(C=8.0, gamma=g, cache_size=1000).fit(np.clip(Zs, -2, 2), t)
        else:
            import xgboost as xgb
            self.m = xgb.XGBClassifier(max_depth=4, learning_rate=0.2, n_estimators=500, tree_method="hist",
                                       n_jobs=int(THREADS), random_state=0).fit(Zs, t)
        return self

    def p_stand(self, Z):
        Zs = Z if self.cols is None else Z[:, self.cols]
        if self.kind == "svm":
            return 1 / (1 + np.exp(-2 * self.m.decision_function(np.clip(Zs, -2, 2))))
        return self.m.predict_proba(Zs)[:, 1]


def combine(P, s, hard=False):
    P = P.copy()
    top = P.argmax(1)
    r = (top == SIT) | (top == STAND)
    tot = P[r, SIT] + P[r, STAND]
    q = (s[r] > 0.5).astype(float) if hard else 0.5 * P[r, STAND] / tot + 0.5 * s[r]
    P[r, STAND], P[r, SIT] = tot * q, tot * (1 - q)
    return P.argmax(1).astype(np.int8)


def unit(direction, held, i, phase="confirm"):
    tag = direction.replace("->", "")
    outs = {v: RES / "units" / phase / f"{v}__ens__{tag}__{held or 'full'}__s{i}.npz" for v in VARIANTS}
    if all(o.exists() for o in outs.values()):
        return tag
    t0 = time.time()
    recipe, pkw, _ = COMBOS["C_ens"]
    D = data()
    (Xs, ys), (Xt, yt) = (D["A"], D["B"]) if direction == "A->B" else (D["B"], D["A"])
    held_is_A = direction == "B->A"
    s0 = 12345 if direction == "A->B" else 12346
    Xa, ya = build_train(Xs, ys, recipe, held, s0 + 1000 * i, held_is_A)
    prep = Prep(**pkw).fit(Xa, X_orig=Xs)
    Za = prep.transform(Xa)
    ens = Ens().fit(Za, ya)
    pos = {c: k for k, c in enumerate(prep.keep_)}
    post = np.array([pos[c] for g in ("t_acc", "t_grav", "angle") for c in GROUPS[g]])
    spec = {"SS1": Spec("svm").fit(Za, ya), "SS2": Spec("svm", post).fit(Za, ya), "SS3": Spec("xgb").fit(Za, ya)}

    def score(Z):
        P = ens.proba(Z)
        s1 = spec["SS1"].p_stand(Z)
        return {"Cchk": P.argmax(1).astype(np.int8), "SS1": combine(P, s1), "SS1h": combine(P, s1, hard=True),
                "SS2": combine(P, spec["SS2"].p_stand(Z)), "SS3": combine(P, spec["SS3"].p_stand(Z))}

    ref, base = ref_stats(Xs), base_offset(held_is_A)
    seeds = range(100 + 10 * i, 106 + 10 * i)
    fams = [held] if held is not None else FAMS + [SEALED]
    res = {v: {} for v in VARIANTS}
    if held is None:
        for v, p in score(prep.transform(Xt)).items():
            res[v]["clean"] = p
    for f in fams:
        for lv in range(len(SEV[f])):
            for sd in seeds:
                Xc = corrupt(Xt, f, lv, sd + (500 if direction == "B->A" else 0), ref, base)
                for v, p in score(prep.transform(Xc)).items():
                    res[v][f"{f}_l{lv}_s{sd}"] = p
    for v, o in outs.items():
        o.parent.mkdir(parents=True, exist_ok=True)
        tmp = o.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, yt=yt.astype(np.int8), t_all=time.time() - t0, **res[v])
        os.replace(tmp, o)
    return f"{tag} {held} s{i} {time.time() - t0:.0f}s"


if __name__ == "__main__":
    from joblib import Parallel, delayed
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    todo = [(u[2], u[3], u[4]) for u in units_for("C_ens", "ens", "confirm", (0, 1, 2))]
    todo.sort(key=lambda u: u[1] is not None)
    print(f"{len(todo)} units", flush=True)
    t0 = time.time()
    for r in Parallel(n_jobs=jobs, return_as="generator_unordered")(delayed(unit)(*u) for u in todo):
        print(f"[{time.time() - t0:6.0f}s] {r}", flush=True)
    print("done", flush=True)
