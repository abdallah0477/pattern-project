"""T4 harness: candidate = (training recipe, preprocessor options, model). Protocol (PREREG.md):

outer leave-one-device-out (A->B, B->A); for every corruption family f in F1-F5:
  * if the recipe contains primitives of f, f is scored by a model trained WITHOUT them (held-out = LOFO);
  * otherwise f is scored by the full model (f is unseen by construction).
The full model also scores every family ("seen" numbers, reported separately) and the clean test device.
Nothing here is tuned on the test device: model hyperparameters are the T3 values, option values are fixed
in PREREG.md before any run.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "t3_models"))
from corrupt import (FAMS, SEALED, SEV, corrupt, prim_cal, prim_drop, prim_geo, prim_noise,  # noqa: E402
                     ref_stats)
from feat import GROUPS, KEEP, base_offset  # noqa: E402
from prep import Prep  # noqa: E402
from src.data import load_device  # noqa: E402
from src.preprocess import augment  # noqa: E402

RES = HERE / "results"
PRIM_FAM = {"aff": "F1", "cal": "F1", "geo": "F2", "n0.05": "F3", "n0.5": "F3", "n1.0": "F3", "drop": "F4"}
BASE = [("aff", "n0.05"), ("aff", "n0.05"), ("aff", "n0.5")]          # = T3 'mix0.5'

# name -> (recipe copies, Prep kwargs, extra)
CANDS = {
    "R0":     (BASE, {}, {}),
    "E1":     (BASE + [("geo", "aff", "n0.05")], {"inv": "append"}, {}),
    "E1r":    (BASE + [("geo", "aff", "n0.05")], {"inv": "replace"}, {}),
    "E1g":    (BASE + [("geo", "aff", "n0.05")], {}, {}),
    "E2":     (BASE + [("cal", "n0.05")], {}, {}),
    "E3":     (BASE, {"flag": 0.25, "impute": "knn"}, {}),
    "E3m":    (BASE, {"flag": 0.25, "impute": "mean"}, {}),
    "E4":     (BASE + [("drop", "n0.05")], {"impute": "knn"}, {}),
    "E4m":    (BASE + [("drop", "n0.05")], {"impute": "mean"}, {}),
    "E5":     (BASE, {"windows": "famtype"}, {}),
    "E6":     (BASE, {"flag": 0.25, "impute": "knn"}, {"subspace": True}),
}
# PREREG step 1: union of the ADOPT / ADOPT-S primaries per model kind (screening, seed 0):
#   SVM: E2, E3, E6 -> C_svm ; XGB: E2, E3, E4 -> C_xgb ; ensemble: the pipeline adopted by BOTH members (E2+E3)
COMBOS = {
    "C_svm": (BASE + [("cal", "n0.05")], {"flag": 0.25, "impute": "knn"}, {"subspace": True}),
    "C_xgb": (BASE + [("cal", "n0.05"), ("drop", "n0.05")], {"flag": 0.25, "impute": "knn"}, {}),
    "C_ens": (BASE + [("cal", "n0.05")], {"flag": 0.25, "impute": "knn"}, {}),
    # PREREG addendum 4 (ridge rebuild of cols 65-265; SVM gamma x 360/561)
    "RF1": (BASE + [("cal", "n0.05")], {"flag": 0.25, "impute": "knn", "rfill": 10.0}, {"gscale": True}),
    "Cchk2": (BASE + [("cal", "n0.05")], {"flag": 0.25, "impute": "knn"}, {}),   # = C_ens re-run after the code change
    # PREREG addendum 5 (descriptive): keep raw cols 65-265
    # PREREG addendum 8: C_ens + Pattern LightGBM soft vote
    "MIX": (BASE + [("cal", "n0.05")], {"flag": 0.25, "impute": "knn"}, {"mix": True}),
    # PREREG addendum 9
    "MIX2": (BASE + [("cal", "n0.05")], {"flag": 0.25, "impute": "knn"}, {"custom": "MIX2"}),
    "SL2": (BASE + [("cal", "n0.05")], {"flag": 0.25, "impute": "knn"}, {"custom": "SL2"}),
    "PLGm": (BASE + [("cal", "n0.05")], {"flag": 0.25, "impute": "knn"}, {"custom": "PLGm"}),
    "K1": (BASE + [("cal", "n0.05")], {"flag": 0.25, "impute": "knn", "keepnoisy": True}, {"gscale": True, "leak": True}),
}
NC = np.arange(65, 266)


def noise_sigmas(X, y):
    """per-class noise std of cols 65-265 from the 13 exact duplicate pairs (cols 200-212 vs 213-225); T2 method."""
    d = (X[:, 200:213] - X[:, 213:226]) / np.sqrt(2)
    return np.array([d[y == k].std() for k in range(6)])


def leak_tests(Xt, yt, sig, seed):
    """Addendum 5: L1 (5 derangements) and L2 (all rows to class-5 level); returns {name: X}."""
    out = {}
    rng = np.random.default_rng([seed, 4242])
    for j in range(5):
        while True:
            pi = rng.permutation(6)
            if not np.any(pi == np.arange(6)):
                break
        add = np.sqrt(np.maximum(sig[pi[yt]] ** 2 - sig[yt] ** 2, 0))
        X = Xt.copy()
        X[:, NC] += rng.standard_normal((len(X), len(NC))) * add[:, None]
        out[f"L1_p{j}"] = X
    add = np.sqrt(np.maximum(sig[5] ** 2 - sig[yt] ** 2, 0))
    X = Xt.copy()
    X[:, NC] += rng.standard_normal((len(X), len(NC))) * add[:, None]
    out["L2"] = X
    return out


def corrupt_block(Xc, fam, level, seed, sdN):
    """Addendum 5: apply F3/F4/F5 also to cols 65-265 (separate RNG stream)."""
    rng = np.random.default_rng([778, int(fam[1]), level, seed])
    s = SEV[fam][level]
    X = Xc.copy()
    n, k = len(X), len(NC)
    if fam == "F3":
        X[:, NC] += rng.standard_normal((n, k)) * (s * rng.uniform(0.5, 1.5, (n, 1))) * sdN
    elif fam == "F4":
        X[:, NC] = np.where(rng.random((n, k)) < s, np.nan, X[:, NC])
    elif fam == "F5":
        m = rng.random((n, k)) < s
        X[:, NC] += np.where(m, rng.choice([-1, 1], (n, k)) * rng.uniform(5, 20, (n, k)) * sdN, 0.0)
    return X
_D = {}


def data():
    if not _D:
        _D["A"], _D["B"] = load_device("A"), load_device("B")
    return _D


def fams_of(recipe):
    return sorted({PRIM_FAM[p] for c in recipe for p in c})


def build_train(Xs, ys, recipe, held, seed, held_is_A_test):
    """Original rows + one augmented copy per recipe entry, minus primitives of family `held`."""
    base = base_offset(not held_is_A_test)          # base offset of the TRAINING device
    ref = ref_stats(Xs)
    outX, outy = [Xs], [ys]
    for ci, copy in enumerate(recipe):
        prims = [p for p in copy if PRIM_FAM[p] != held]
        if not prims:
            continue
        rng = np.random.default_rng([seed, ci, 31])
        Z = Xs.copy()
        if "geo" in prims:
            Z = prim_geo(Z, rng, base)
        if "cal" in prims:
            Z = prim_cal(Z, rng, base, ref)
        if "aff" in prims:
            Z = augment(Z, ys, n_copies=1, seed=seed + 101 * ci, noise_std=0.0)[0][len(Z):]
        for p in prims:
            if p.startswith("n"):
                Z = prim_noise(Z, rng, float(p[1:]), ref)
        if "drop" in prims:
            Z = prim_drop(Z, rng)
        outX.append(Z)
        outy.append(ys)
    return np.vstack(outX), np.concatenate(outy)


# ------------------------------------------------------------------ models
class SVM:
    def __init__(self, clip=2.0, C=8.0, gamma=2.0 ** -8):
        self.clip, self.C, self.gamma = clip, C, gamma

    def fit(self, Z, y):
        from sklearn.svm import SVC
        from svm_fast import FastSVC
        self.fast = FastSVC(SVC(C=self.C, gamma=self.gamma, cache_size=1000).fit(np.clip(Z, -self.clip, self.clip), y))
        return self

    def predict(self, Z):
        return self.fast.predict(np.clip(Z, -self.clip, self.clip), chunk=1024)


class XGB:
    def fit(self, Z, y):
        import xgboost as xgb
        self.m = xgb.XGBClassifier(max_depth=4, learning_rate=0.2, n_estimators=500, tree_method="hist",
                                   n_jobs=int(os.environ.get("XGB_THREADS", "2")), random_state=0).fit(Z, y)
        return self

    def predict(self, Z):
        return self.m.predict(Z)


SUBSETS = {"all": None, **{f"no_{g}": g for g in GROUPS}}


class Subspace:
    """Leave-one-group-out SVM members + the all-feature SVM. A member is unavailable for a row when
    >= 30% of the cells of any group it uses are missing/flagged; vote among available members
    (ties -> the all-feature member's label; if none available -> all-feature member)."""

    def __init__(self, prep):
        self.prep = prep
        pos = {c: i for i, c in enumerate(prep.keep_)}
        self.gpos = {g: np.array([pos[c] for c in cols]) for g, cols in GROUPS.items()}
        n = len(prep.keep_)
        self.cols = {m: (np.arange(n) if g is None else np.setdiff1d(np.arange(n), self.gpos[g]))
                     for m, g in SUBSETS.items()}

    def fit(self, Z, y):
        self.members = {m: SVM().fit(Z[:, c], y) for m, c in self.cols.items()}
        return self

    def predict_raw(self, X, Z):
        miss = np.isnan(self.prep._core(X))
        bad = {g: miss[:, p].mean(1) >= 0.3 for g, p in self.gpos.items()}
        P = {m: self.members[m].predict(Z[:, c]) for m, c in self.cols.items()}
        n = len(Z)
        votes = np.zeros((n, 6))
        avail_any = np.zeros(n, bool)
        for m, g in SUBSETS.items():
            used = [h for h in GROUPS if h != g]
            ok = ~np.any([bad[h] for h in used], axis=0)
            votes[np.arange(n)[ok], P[m][ok]] += 1 + 1e-3 * (m == "all")
            avail_any |= ok
        out = np.argmax(votes, 1)
        return np.where(avail_any, out, P["all"])


def svm_proba(svm, Z):
    """softmax of the SVM's one-vs-rest scores (as in the deployed ensemble)."""
    from src.runtime import ovr_from_ovo
    f = svm.fast
    Zc = np.clip(Z, -svm.clip, svm.clip)
    P = []
    for s in range(0, len(Zc), 1024):
        z = Zc[s:s + 1024]
        d2 = f.sv_sq[None, :] + (z ** 2).sum(1)[:, None] - 2.0 * (z @ f.sv.T)
        dec = np.exp(-f.gamma * np.maximum(d2, 0.0)) @ f.W.T + f.b
        o = ovr_from_ovo(dec)
        e = np.exp(o - o.max(1, keepdims=True))
        P.append(e / e.sum(1, keepdims=True))
    return np.vstack(P)


class Ens:
    """Equal-weight soft vote: XGB probabilities + softmax of the SVM's one-vs-rest scores (no tuning)."""

    def __init__(self, gamma=2.0 ** -8):
        self.gamma = gamma

    def fit(self, Z, y):
        self.svm, self.xgb = SVM(gamma=self.gamma).fit(Z, y), XGB().fit(Z, y)
        return self

    def proba(self, Z):
        return 0.5 * svm_proba(self.svm, Z) + 0.5 * self.xgb.m.predict_proba(Z)

    def predict(self, Z):
        return self.proba(Z).argmax(1)


class Mix:
    """0.5 x C_ens probabilities + 0.5 x Pattern-repo LightGBM (raw cols 266-560, original training rows)."""

    def __init__(self, gamma, rs):
        self.ens, self.rs = Ens(gamma), rs

    def fit(self, Za, ya, Xs, ys):
        sys.path.insert(0, str(ROOT / "pattern_lgbm"))
        from har.model import build_model
        self.ens.fit(Za, ya)
        self.lg = build_model().set_params(lgbm__random_state=self.rs).fit(Xs, ys)
        return self

    def predict_raw(self, X, Z):
        return (0.5 * self.ens.proba(Z) + 0.5 * self.lg.predict_proba(X)).argmax(1)


def _plg():
    sys.path.insert(0, str(ROOT / "pattern_lgbm"))
    from har.model import build_model
    return build_model()


class LGBp:
    """PREREG addendum 9: Pattern LightGBM (raw cols 266-560) trained on the candidate's AUGMENTED raw rows;
    at test, cells flagged by the candidate's Prep rule (or non-finite / |x| > 1e3) are filled by KNN in raw
    space: mean of the 10 nearest ORIGINAL training rows over observed cols 266-560 (z-scored by training sd)."""
    C0, C1 = 266, 561

    def fit(self, Xa, ya, Xs, prep, rs):
        self.prep = prep
        self.m = _plg().set_params(lgbm__random_state=rs).fit(Xa, ya)
        B = np.asarray(Xs, float)[:, self.C0:self.C1]
        B = B[np.isfinite(B).all(1)]
        self.mu_, self.sd_ = B.mean(0), B.std(0) + 1e-9
        self.bank_ = B[np.random.default_rng(0).permutation(len(B))[:4000]]
        return self

    def fill(self, X):
        X = self.prep._flagged(np.asarray(X, float))
        V = X[:, self.C0:self.C1].copy()
        miss = np.isnan(V)
        rows = np.where(miss.any(1))[0]
        if len(rows):
            Bz = (self.bank_ - self.mu_) / self.sd_
            for s0 in range(0, len(rows), 256):
                r = rows[s0:s0 + 256]
                Mr = miss[r]
                Zr = np.where(Mr, 0.0, (V[r] - self.mu_) / self.sd_)
                O = (~Mr).astype(float)
                d = (Zr ** 2).sum(1)[:, None] - 2 * Zr @ Bz.T + O @ (Bz ** 2).T
                d /= np.maximum(O.sum(1), 1)[:, None]
                nn = np.argpartition(d, 10, 1)[:, :10]
                V[r] = np.where(Mr, self.bank_[nn].mean(1), V[r])
        X[:, self.C0:self.C1] = V
        return X

    def proba(self, X):
        return self.m.predict_proba(self.fill(X))


class Custom:
    """MIX2 = 0.5 C_ens + 0.5 LGBp ; SL2 = 0.5 SVM + 0.5 LGBp ; PLGm = plain Pattern LightGBM (original rows)."""

    def __init__(self, name, gamma, rs):
        self.name, self.gamma, self.rs = name, gamma, rs

    def fit(self, Za, ya, Xa, Xs, ys, prep):
        if self.name == "PLGm":
            self.lg = _plg().set_params(lgbm__random_state=self.rs).fit(Xs, ys)
            return self
        self.lg = LGBp().fit(Xa, ya, Xs, prep, self.rs)
        self.a = Ens(self.gamma).fit(Za, ya) if self.name == "MIX2" else SVM(gamma=self.gamma).fit(Za, ya)
        return self

    def predict_raw(self, X, Z):
        if self.name == "PLGm":
            return self.lg.predict(X)
        pa = self.a.proba(Z) if self.name == "MIX2" else svm_proba(self.a, Z)
        return (0.5 * pa + 0.5 * self.lg.proba(X)).argmax(1)


def make_model(kind, prep, gamma=2.0 ** -8):
    if kind == "sub":
        return Subspace(prep)
    if kind in ("svm", "ens"):
        return {"svm": SVM, "ens": Ens}[kind](gamma=gamma)
    return XGB()


def predict(model, X, Z):
    return model.predict_raw(X, Z) if hasattr(model, "predict_raw") else model.predict(Z)


# ------------------------------------------------------------------ one unit
def unit(cand, kind, direction, held, i, phase):
    """Fit one model and score its test sets. held = None (full model) or a family name."""
    recipe, pkw, extra = (CANDS | COMBOS)[cand]
    if extra.get("subspace"):
        kind = "sub"
    out = RES / "units" / phase / f"{cand}__{kind}__{direction.replace('->', '')}__{held or 'full'}__s{i}.npz"
    if out.exists():
        return str(out)
    t0 = time.time()
    D = data()
    (Xs, ys), (Xt, yt) = (D["A"], D["B"]) if direction == "A->B" else (D["B"], D["A"])
    held_is_A = direction == "B->A"
    s0 = 12345 if direction == "A->B" else 12346
    Xa, ya = build_train(Xs, ys, recipe, held, s0 + 1000 * i, held_is_A)
    if phase == "perm":                          # label-permutation check: shuffle labels by ORIGINAL row
        perm = np.random.default_rng(99).permutation(len(ys))
        ya = np.tile(ys[perm], len(ya) // len(ys))
    prep = Prep(**pkw).fit(Xa, X_orig=Xs)
    Za = prep.transform(Xa)
    gamma = 2.0 ** -8 * (360 / Za.shape[1] if extra.get("gscale") else 1.0)
    if extra.get("mix"):
        model = Mix(gamma, 42 + i).fit(Za, ya, Xs, ys)
    elif extra.get("custom"):
        model = Custom(extra["custom"], gamma, 42 + i).fit(Za, ya, Xa, Xs, ys, prep)
    else:
        model = make_model(kind, prep, gamma).fit(Za, ya)
    t_fit = time.time() - t0
    ref, base = ref_stats(Xs), base_offset(held_is_A)
    seeds = range(4) if phase == "screen" else ([] if phase == "perm" else range(100 + 10 * i, 106 + 10 * i))
    fams = FAMS + ([SEALED] if phase == "confirm" else [])
    if phase == "f7":
        fams = ["F7"]
    if held is not None:
        fams = [held]
    res = {}
    if held is None:
        res["clean"] = predict(model, Xt, prep.transform(Xt)).astype(np.int8)
        if extra.get("custom") == "MIX2":
            res["chk_ens"] = model.a.predict(prep.transform(Xt)).astype(np.int8)
        if extra.get("mix"):
            res["chk_ens"] = model.ens.predict(prep.transform(Xt)).astype(np.int8)
    for f in fams:
        for lv in range(len(SEV[f])):
            for sd in seeds:
                Xc = corrupt(Xt, f, lv, sd + (500 if direction == "B->A" else 0), ref, base)
                res[f"{f}_l{lv}_s{sd}"] = predict(model, Xc, prep.transform(Xc)).astype(np.int8)
                if extra.get("leak") and f in ("F3", "F4", "F5"):
                    Xb = corrupt_block(Xc, f, lv, sd + (500 if direction == "B->A" else 0), Xs[:, NC].std(0))
                    res[f"X{f}_l{lv}_s{sd}"] = predict(model, Xb, prep.transform(Xb)).astype(np.int8)
    if extra.get("leak") and held is None:
        for k, Xl in leak_tests(Xt, yt, noise_sigmas(Xs, ys), 7 + i).items():
            res[k] = predict(model, Xl, prep.transform(Xl)).astype(np.int8)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, yt=yt.astype(np.int8), n_train=len(Xa), t_fit=t_fit, t_all=time.time() - t0, **res)
    os.replace(tmp, out)
    return str(out)


def units_for(cand, kind, phase, seeds=(0,)):
    recipe = (CANDS | COMBOS)[cand][0]
    helds = [None] + [f for f in fams_of(recipe) if f in FAMS]
    return [(cand, kind, d, h, i, phase) for i in seeds for d in ("A->B", "B->A") for h in helds]
