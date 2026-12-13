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
PRIM_FAM = {"aff": "F1", "cal": "F1", "geo": "F2", "n0.05": "F3", "n0.5": "F3", "n1.0": "F3", "drop": "F4",
            "sdrop": "F7"}   # sdrop (addendum 11, S5) reproduces no F1-F5 family, so it is never held out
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
    # PREREG addendum 10, step 0: LGBp alone (single LightGBM reference)
    "LG0": (BASE + [("cal", "n0.05")], {"flag": 0.25, "impute": "knn"}, {"custom": "LG0"}),
    # PREREG addendum 14: 0.5 C_ens + 0.5 LGf (LG_m_cv)
    "MIX3": (BASE + [("cal", "n0.05")], {"flag": 0.25, "impute": "knn"}, {"custom": "MIX3"}),
    "K1": (BASE + [("cal", "n0.05")], {"flag": 0.25, "impute": "knn", "keepnoisy": True}, {"gscale": True, "leak": True}),
    # PREREG addendum 16: C_ens + a third (XGB) member on invariant / spectral-only features
    "C3inv": (BASE + [("cal", "n0.05")], {"flag": 0.25, "impute": "knn"}, {"ens3": "inv"}),
    "C3spec": (BASE + [("cal", "n0.05")], {"flag": 0.25, "impute": "knn"}, {"ens3": "spec"}),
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
        if "sdrop" in prims:
            Z = prim_sdrop(Z, rng, ref)
        outX.append(Z)
        outy.append(ys)
    return np.vstack(outX), np.concatenate(outy)


def prim_sdrop(X, rng, ref):
    """Addendum 11 S5: each row w.p. 0.3 has one random sensor's cols 266-560 at the training median + 0.05 sd jitter."""
    from feat import SENSOR
    out = X.copy()
    rows = np.where(rng.random(len(X)) < 0.3)[0]
    sens = rng.integers(2, size=len(rows))
    for k, nm in enumerate(("acc", "gyro")):
        cols = np.where((SENSOR == nm) & (np.arange(X.shape[1]) >= 266))[0]
        r = rows[sens == k]
        out[np.ix_(r, cols)] = ref["med"][cols] + 0.05 * ref["sd"][cols] * rng.standard_normal((len(r), len(cols)))
    return out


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


def _inv_index():
    """addendum 16: positions (in the 360 kept columns) of signed triplets, magnitude triplets and invariant singles."""
    from corrupt import _f9_triplets
    pos = {int(c): i for i, c in enumerate(KEEP)}
    sg, mg = _f9_triplets()
    S = [np.array([pos[int(c)] for c in t]) for t in sg]
    M = [np.array([pos[int(c)] for c in t]) for t in mg]
    used = set(np.concatenate(S + M).tolist())
    single = np.array([pos[c] for c in [15, 55] + list(range(503, 558)) if c in pos and pos[c] not in used])
    return S, M, single


def inv_features(Z, prep, idx):
    """per row: sorted |signed triplets|, sorted magnitude triplets, invariant singles, on the prep output before the
    scaler (U = Z * scale + mean)."""
    S, M, single = idx
    U = Z * prep.scale_ + prep.mean_
    parts = [np.sort(np.abs(U[:, t]), 1) for t in S] + [np.sort(U[:, t], 1) for t in M] + [U[:, single]]
    return np.hstack(parts)


class Ens3:
    """addendum 16: mean of SVM, XGB (both exactly as in C_ens) and a third XGB on invariant ('inv') or spectral-only
    ('spec', kept cols 266-553) features. 'inv' uses its own Prep(windows='famtype', impute='knn') (amendment: the
    contiguous windows split axis triplets, and per-column flag bands are not permutation-invariant)."""

    def __init__(self, gamma, mode):
        self.ens, self.mode = Ens(gamma), mode
        if mode == "inv":
            self.idx = _inv_index()
        else:
            self.cols = np.where((KEEP >= 266) & (KEEP <= 553))[0]

    def feats(self, X, Z):
        if self.mode == "inv":
            return inv_features(self.p3.transform(X), self.p3, self.idx)
        return Z[:, self.cols]

    def fit(self, Za, ya, Xa, Xs):
        self.ens.fit(Za, ya)
        if self.mode == "inv":
            self.p3 = Prep(windows="famtype", impute="knn").fit(Xa, X_orig=Xs)
        self.x3 = XGB().fit(self.feats(Xa, Za), ya)
        return self

    def proba_raw(self, X, Z):
        return (2 * self.ens.proba(Z) + self.x3.m.predict_proba(self.feats(X, Z))) / 3

    def predict_raw(self, X, Z):
        return self.proba_raw(X, Z).argmax(1)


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

    def __init__(self, name, gamma, rs, lgcfg=None):
        self.name, self.gamma, self.rs, self.lgcfg = name, gamma, rs, lgcfg

    def fit(self, Za, ya, Xa, Xs, ys, prep):
        if self.name == "PLGm":
            self.lg = _plg().set_params(lgbm__random_state=self.rs).fit(Xs, ys)
            return self
        if self.name == "MIX3":
            self.lg = LGX(**self.lgcfg).fit(Xa, ya, Xs, prep, self.rs)
            self.a = Ens(self.gamma).fit(Za, ya)
            return self
        self.lg = LGBp().fit(Xa, ya, Xs, prep, self.rs)
        if self.name == "LG0":
            return self
        self.a = Ens(self.gamma).fit(Za, ya) if self.name == "MIX2" else SVM(gamma=self.gamma).fit(Za, ya)
        return self

    def predict_raw(self, X, Z):
        if self.name == "PLGm":
            return self.lg.predict(X)
        if self.name == "LG0":
            return self.lg.proba(X).argmax(1)
        pa = self.a.proba(Z) if self.name in ("MIX2", "MIX3") else svm_proba(self.a, Z)
        return (0.5 * pa + 0.5 * self.lg.proba(X)).argmax(1)


# ---------------------------------------------------------------- addendum 11: configurable single LightGBM
def _lg_index():
    """Per-row feature maps over raw cols 266-560 (positions relative to col 266). Never reads cols < 266."""
    from feat import ANGLE_XYZ, F_AXIS, FAM_START, _f_axis_cols
    trip, lvl = [], []
    for nm in F_AXIS:
        c = _f_axis_cols(FAM_START[nm])
        for st in ("mean", "std", "mad", "max", "min", "energy", "iqr", "entropy", "maxInds", "meanFreq"):
            trip.append(c[st])
        trip += [c["skk"][:, 0], c["skk"][:, 1]] + [c["bands"][:, b] for b in range(14)]
        lvl.append(c)
    trip.append(ANGLE_XYZ)
    trip = [np.asarray(t) for t in trip if min(t) >= 266]      # fBodyAcc mean triplet touches col 265: left unsorted
    return trip, lvl


class LGX(LGBp):
    """Addendum 11. cfg: sort (S2), lvl (S3), params (S4/S5/S6). Test-time handling as LGBp (flag -> NaN -> KNN fill)."""
    C0 = 266

    def __init__(self, sort=False, lvl=False, params=None):
        self.sort, self.lvl, self.params = sort, lvl, params or {}
        self.trip, self.fam = _lg_index()

    def feats(self, X):
        X = np.asarray(X, float)
        V = X[:, 266:561].copy()
        out = []
        if self.lvl:
            for c in self.fam:
                per_ax = []
                for a in range(3):
                    b = np.maximum(X[:, c["bands"][a]] + 1, 1e-9)
                    sh = np.log(b) - np.log(b[:, :8].sum(1, keepdims=True))
                    m = np.log(np.maximum(X[:, c["std"][a]] + 1, 1e-9))[:, None]
                    r = np.log(np.maximum(np.column_stack([X[:, c[st][a]] + 1 for st in ("mad", "max", "min", "iqr")]), 1e-9)) - m
                    per_ax.append((sh, r))
                S = np.stack([p[0] for p in per_ax], 2)                     # (n, 14, 3)
                R = np.stack([p[1] for p in per_ax], 2)                     # (n, 4, 3)
                if self.sort:
                    S, R = np.sort(S, 2), np.sort(R, 2)
                out += [S.reshape(len(X), -1), R.reshape(len(X), -1)]
        if self.sort:
            from feat import ANGLE_XYZ
            for t in self.trip:
                V[:, t - 266] = np.sort(np.abs(X[:, t]) if t[0] == ANGLE_XYZ[0] else X[:, t], 1)
        return np.hstack([V] + out)

    def fit(self, Xa, ya, Xs, prep, rs):
        from lightgbm import LGBMClassifier
        self.prep = prep
        kw = dict(n_estimators=120, learning_rate=0.1, num_leaves=15, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.3, n_jobs=1, random_state=rs, verbose=-1)
        kw.update(self.params)
        self.m = LGBMClassifier(**kw).fit(self.feats(Xa), ya)
        B = np.asarray(Xs, float)[:, 266:561]
        B = B[np.isfinite(B).all(1)]
        self.mu_, self.sd_ = B.mean(0), B.std(0) + 1e-9
        self.bank_ = B[np.random.default_rng(0).permutation(len(B))[:4000]]
        return self

    def proba(self, X):
        return self.m.predict_proba(self.feats(self.fill(X)))

    def predict_raw(self, X, Z=None):
        return self.proba(X).argmax(1)


SMOOTH = dict(n_estimators=400, learning_rate=0.05, extra_trees=True, min_child_samples=40, path_smooth=1.0)


def lg_spec(cand):
    """'LG_<flags>[_h<leaves>-<colsample>]': s sort, l level-free, m smoothing, d sensor-dropout copy (+bynode 0.5),
    n NaN-injection copy. Returns (recipe, Prep kwargs, extra)."""
    parts = cand.split("_")
    fl = parts[1]
    recipe = BASE + [("cal", "n0.05")]
    params = {}
    if "m" in fl:
        params.update(SMOOTH)
    if "d" in fl:
        recipe = recipe + [("sdrop", "n0.05")]
        params["feature_fraction_bynode"] = 0.5
    if "n" in fl:
        recipe = recipe + [("drop", "n0.05")]
    for tok in parts[2:]:
        if tok.startswith("h"):
            lv, cs = tok[1:].split("-")
            params.update(num_leaves=int(lv), colsample_bytree=float(cs))
        elif tok == "c15":                       # addendum 12 (S7)
            params["colsample_bytree"] = 0.15
    return recipe, {"flag": 0.25, "impute": "knn"}, {"lgx": dict(sort="s" in fl, lvl="l" in fl, params=params)}


def spec(cand):
    return lg_spec(cand) if cand.startswith("LG_") else (CANDS | COMBOS)[cand]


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
    recipe, pkw, extra = spec(cand)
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
        lgcfg = None
        if extra["custom"] == "MIX3":                # addendum 14: LGf = LG_m_cv, per-direction inner-CV choice
            lgcfg = dict(lg_spec("LG_m")[2]["lgx"])
            ch = json.loads((RES / "lg_cv.json").read_text())["LG_m"][direction.replace("->", "")]
            lgcfg["params"] = dict(lgcfg["params"], num_leaves=ch["num_leaves"], colsample_bytree=ch["colsample_bytree"])
        model = Custom(extra["custom"], gamma, 42 + i, lgcfg).fit(Za, ya, Xa, Xs, ys, prep)
    elif extra.get("ens3"):
        model = Ens3(gamma, extra["ens3"]).fit(Za, ya, Xa, Xs)
    elif "lgx" in extra:
        cfg = dict(extra["lgx"], params=dict(extra["lgx"]["params"]))
        if "_cv" in cand:                        # S6: per-direction choice from inner CV on the TRAINING device only
            ch = json.loads((RES / "lg_cv.json").read_text())[cand.split("_cv")[0]][direction.replace("->", "")]
            cfg["params"].update(num_leaves=ch["num_leaves"], colsample_bytree=ch["colsample_bytree"])
            if cand.endswith("_c15"):
                cfg["params"]["colsample_bytree"] = 0.15
        model = LGX(**cfg).fit(Xa, ya, Xs, prep, 42 + i)
    else:
        model = make_model(kind, prep, gamma).fit(Za, ya)
    t_fit = time.time() - t0
    ref, base = ref_stats(Xs), base_offset(held_is_A)
    seeds = range(4) if phase == "screen" else ([] if phase == "perm" else range(100 + 10 * i, 106 + 10 * i))
    fams = FAMS + ([SEALED] if phase == "confirm" else [])
    if phase == "f7":
        fams = ["F7"]
    if phase == "f8":
        fams = ["F8"]
    if phase == "f9":
        fams = ["F9"]
    if phase == "lgfull":
        fams = []
    if phase == "fix":                           # addendum 16 (B): corrected F5' and F7'
        fams = ["F5", "F7"]
    if phase == "w16":                           # addendum 16 (D): candidates, corrected generator
        fams = FAMS + ["F6", "F7"]
    if phase == "f10":                           # addendum 16 (E): sealed F10, opened once
        fams = ["F10"]
    if held is not None:
        fams = [held]
    res = {}
    if held is None:
        res["clean"] = predict(model, Xt, prep.transform(Xt)).astype(np.int8)
        if extra.get("custom") in ("MIX2", "MIX3"):
            res["chk_ens"] = model.a.predict(prep.transform(Xt)).astype(np.int8)
        if extra.get("custom") == "MIX3":
            res["chk_lg"] = model.lg.predict_raw(Xt).astype(np.int8)
        if extra.get("mix") or extra.get("ens3"):
            res["chk_ens"] = model.ens.predict(prep.transform(Xt)).astype(np.int8)
    for f in fams:
        for lv in range(len(SEV[f])):
            for sd in seeds:
                Xc = corrupt(Xt, f, lv, sd + (500 if direction == "B->A" else 0), ref, base)
                res[f"{f}_l{lv}_s{sd}"] = predict(model, Xc, prep.transform(Xc)).astype(np.int8)
                if extra.get("leak") and f in ("F3", "F4", "F5"):
                    Xb = corrupt_block(Xc, f, lv, sd + (500 if direction == "B->A" else 0), Xs[:, NC].std(0))
                    res[f"X{f}_l{lv}_s{sd}"] = predict(model, Xb, prep.transform(Xb)).astype(np.int8)
    if ("lgx" in extra or extra.get("custom") == "MIX3" or extra.get("ens3")) and held is None:          # addendum 11 check (d): leak block 65-265 must not matter
        rk = np.random.default_rng([i, 4243])
        for nm in ("flat", "noise", "nan"):
            Xl = Xt.copy()
            Xl[:, NC] = {"flat": np.broadcast_to(Xs[:, NC].mean(0), (len(Xt), len(NC))),
                         "noise": Xt[:, NC] + 4.986 * rk.standard_normal((len(Xt), len(NC))),
                         "nan": np.full((len(Xt), len(NC)), np.nan)}[nm]
            res["lk_" + nm] = predict(model, Xl, prep.transform(Xl)).astype(np.int8)
    if extra.get("leak") and held is None:
        for k, Xl in leak_tests(Xt, yt, noise_sigmas(Xs, ys), 7 + i).items():
            res[k] = predict(model, Xl, prep.transform(Xl)).astype(np.int8)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, yt=yt.astype(np.int8), n_train=len(Xa), t_fit=t_fit, t_all=time.time() - t0, **res)
    os.replace(tmp, out)
    return str(out)


def units_for(cand, kind, phase, seeds=(0,)):
    recipe = spec(cand)[0]
    helds = [None] + [f for f in fams_of(recipe) if f in FAMS]
    return [(cand, kind, d, h, i, phase) for i in seeds for d in ("A->B", "B->A") for h in helds]
