"""T3 ensemble study: shared core (members, nested device-grouped CV, score caching, metrics).

Protocol (no leakage):
  OUTER  leave-one-device-out (A->B, B->A), exactly the T3 harness folds: augmentation seed 12345/12346 + 1000*i,
         model random_state i. Reported numbers come only from here (clean test device, 13 stress scenarios,
         held-out noise H1-H3; screening uses stress seeds 0-2, confirmation 0-9).
  INNER  stratified 5-fold over the ORIGINAL rows of the training device only. Each inner fold augments ONLY its
         inner-train originals (so augmented copies never cross the split), fits the preprocessor on that
         augmented inner-train set, fits the members, and scores the inner-validation originals clean and under the
         13 stress scenarios (one stress seed, 50 + fold, different from the outer seeds). These out-of-fold (OOF)
         scores are the only data used to choose hyperparameters, calibrators, ensemble weights and meta-learners.
         The test device is never touched while selecting.

A "member" is a base model with a fixed augmentation and input transform. For every (member, direction, seed) we
store its raw scores (SVM: the 15 one-vs-one decision values; others: class probabilities) on every outer
evaluation set and on the inner OOF sets, in results/scores/. Ensembles are then combined post hoc from these
scores (ens_combine.py), so one fit of each member serves every ensemble rule.
"""
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "t3_models"))
import t3_common as T  # noqa: E402
from src.preprocess import HARPreprocessor  # noqa: E402
from src.stress import FAMILY, SCEN, stress  # noqa: E402

warnings.filterwarnings("ignore")
OUT = HERE / "results"
SCORES = OUT / "scores"
FITTED = OUT / "fitted"
CACHE = ROOT / "data" / "cache_ens"
DIRS = ("A->B", "B->A")
HOLD = T.HOLD
K_INNER = 5
N_SEEDS_MAX = 10
INNER_STRESS_SEED = 50


# ----------------------------------------------------------------------------- data / folds
def source_target(d):
    D = T.data()
    (Xs, ys), (Xt, yt) = (D["A"], D["B"]) if d == "A->B" else (D["B"], D["A"])
    s0, held_A = (12345, False) if d == "A->B" else (12346, True)
    return Xs, ys, Xt, yt, s0, held_A


def aug_with_ids(Xs, ys, seed, aug, ids=None):
    """Augment and return original-row ids of every augmented row (copies are stacked blockwise)."""
    ids = np.arange(len(Xs)) if ids is None else np.asarray(ids)
    if isinstance(aug, (tuple, list)) and aug[0] == "noise":      # 2 gain/offset copies with noise s
        from src.preprocess import augment
        Xa, ya = augment(Xs, ys, seed=seed, noise_std=float(aug[1]))
    else:
        Xa, ya = T.train_data(Xs, ys, seed, tuple(aug) if isinstance(aug, list) else aug)
    assert len(Xa) % len(Xs) == 0
    oid = np.tile(ids, len(Xa) // len(Xs))
    assert np.array_equal(Xa[:len(Xs)], Xs) and np.array_equal(ya, np.tile(ys, len(Xa) // len(Xs)))
    return Xa, ya, oid


def row_hash(X):
    return {hashlib.md5(np.ascontiguousarray(r).tobytes()).hexdigest() for r in X}


def inner_splits(ys, seed):
    """Stratified 5-fold over ORIGINAL rows of the training device. Returns list of (tr_ids, va_ids)."""
    skf = StratifiedKFold(K_INNER, shuffle=True, random_state=seed)
    sp = list(skf.split(np.zeros(len(ys)), ys))
    for tr, va in sp:
        assert len(np.intersect1d(tr, va)) == 0
    allva = np.concatenate([va for _, va in sp])
    assert np.array_equal(np.sort(allva), np.arange(len(ys)))
    return sp


def inner_seed(s0, i, f):
    return s0 + 1000 * i + 100 * (f + 1)


# ----------------------------------------------------------------------------- outer evaluation sets
def set_names(n_seeds):
    return (["clean"] + [f"{sc}|{q}" for sc in SCEN for q in range(n_seeds)]
            + [f"{h}|{q}" for h in HOLD for q in range(n_seeds)])


def outer_sets(d):
    """Raw (n_sets, n_test, 561) memmap of every outer evaluation set for direction d (10 seeds), cached on disk."""
    tag = d.replace("->", "")
    path = CACHE / f"evalsets_{tag}_s{N_SEEDS_MAX}.npy"
    names = set_names(N_SEEDS_MAX)
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        _, _, Xt, _, _, held_A = source_target(d)
        tmp = path.with_suffix(".tmp.npy")
        mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float64, shape=(len(names),) + Xt.shape)
        for k, nm in enumerate(names):
            if nm == "clean":
                mm[k] = Xt
                continue
            sc, q = nm.split("|")
            mm[k] = T.holdout_noise(Xt, sc, int(q), held_A) if sc in HOLD else stress(Xt, sc, int(q), held_A)
        mm.flush()
        del mm
        os.replace(tmp, path)
    return names, np.load(path, mmap_mode="r")


def select_sets(n_seeds):
    names = set_names(N_SEEDS_MAX)
    keep = [k for k, nm in enumerate(names) if nm == "clean" or int(nm.split("|")[1]) < n_seeds]
    return keep, [names[k] for k in keep]


# ----------------------------------------------------------------------------- members
def _ovo_dec(svc, Z, chunk=1024):
    """15 one-vs-one decision values (libsvm order), batched numpy (same as svm_fast.FastSVC)."""
    from svm_fast import FastSVC
    f = svc if isinstance(svc, FastSVC) else FastSVC(svc)
    out = np.empty((len(Z), len(f.pi)))
    for s in range(0, len(Z), chunk):
        z = Z[s:s + chunk]
        d2 = f.sv_sq[None, :] + (z ** 2).sum(1)[:, None] - 2.0 * (z @ f.sv.T)
        out[s:s + chunk] = np.exp(-f.gamma * np.maximum(d2, 0.0)) @ f.W.T + f.b
    return out


PI = np.array([i for i in range(6) for j in range(i + 1, 6)])
PJ = np.array([j for i in range(6) for j in range(i + 1, 6)])


def ovo_vote(dec):
    if dec.ndim > 2:
        return ovo_vote(dec.reshape(-1, dec.shape[-1])).reshape(dec.shape[:-1])
    win = np.where(dec > 0, PI[None, :], PJ[None, :])
    votes = np.zeros((len(dec), 6), np.int64)
    r = np.arange(len(dec))
    for p in range(dec.shape[1]):
        votes[r, win[:, p]] += 1
    return np.argmax(votes, 1)


def ovr_from_ovo(dec):
    """sklearn's decision_function_shape='ovr' (votes + bounded confidence), for Platt calibration."""
    if dec.ndim > 2:
        return ovr_from_ovo(dec.reshape(-1, dec.shape[-1])).reshape(dec.shape[:-1] + (6,))
    votes = np.zeros((len(dec), 6))
    conf = np.zeros((len(dec), 6))
    for p in range(dec.shape[1]):
        i, j = PI[p], PJ[p]
        votes[:, i] += dec[:, p] > 0
        votes[:, j] += dec[:, p] <= 0
        conf[:, i] += dec[:, p]
        conf[:, j] -= dec[:, p]
    return votes + conf / (3 * (np.abs(conf) + 1))


def chi2_dist(A, B, jobs=1):
    """Chi-squared distance sum_k (a_k - b_k)^2 / (a_k + b_k) between rows of A and B (non-negative inputs)."""
    from sklearn.metrics.pairwise import additive_chi2_kernel
    A, B = np.ascontiguousarray(A, np.float64), np.ascontiguousarray(B, np.float64)
    if jobs == 1 or len(A) < 2000:
        return -additive_chi2_kernel(A, B)
    from joblib import Parallel, delayed
    f = lambda a, b: -additive_chi2_kernel(np.array(a), np.array(b))  # noqa: E731 (copy: memmaps are read-only)
    return np.vstack(Parallel(n_jobs=jobs)(delayed(f)(A[i], B) for i in np.array_split(np.arange(len(A)), 4 * jobs)))


def ovo_W(svc):
    """libsvm OvO decision weights for a fitted SVC: dec = W @ k(x, SV) + b (same construction as FastSVC)."""
    start = np.concatenate([[0], np.cumsum(svc.n_support_)])
    dual = svc._dual_coef_ if hasattr(svc, "_dual_coef_") else svc.dual_coef_
    rows = []
    for i in range(6):
        for j in range(i + 1, 6):
            w = np.zeros(dual.shape[1])
            w[start[i]:start[i + 1]] = dual[j - 1, start[i]:start[i + 1]]
            w[start[j]:start[j + 1]] = dual[i, start[j]:start[j + 1]]
            rows.append(w)
    return np.array(rows), np.asarray(svc._intercept_, np.float64)


def l1_kernel_fn(gamma):
    def k(A, B):
        from sklearn.metrics.pairwise import manhattan_distances
        return np.exp(-gamma * manhattan_distances(A, B))
    return k


class Member:
    """name, kind in {svm, lapsvm, chi2svm, hgb, xgb, lr}, aug, params, clip (SVM/LR input clip), sub (bagging)."""

    def __init__(self, name, kind, aug="mix0.5", clip=None, sub=None, stages=None, **params):
        self.name, self.kind, self.aug, self.clip, self.sub, self.params = name, kind, aug, clip, sub, params
        self.stages = stages          # xgb only: also store scores after each of these tree counts

    def out_names(self):
        if self.kind == "chi2svm":        # one fit of the chi2 distance matrix, a (C, gamma) grid of SVMs on it
            return [f"{self.name}_C{lc:g}_g{lg:g}" for lc, lg in self.params["grid"]]
        return [f"{self.name}_n{k}" for k in self.stages] if self.stages else [self.name]

    def score_all(self, Z):
        if self.kind == "chi2svm":
            # chi2 needs non-negative input: clip to +-clip, then shift by +clip -> [0, 2 clip]
            D = chi2_dist(self._in(Z) + self.clip, self.sv, jobs=int(os.environ.get("CHI2_JOBS", "1")))
            return {n: np.exp(-g * D[:, idx]) @ W.T + b for n, (g, idx, W, b) in self.models.items()}
        if not self.stages:
            return {self.name: self.score(Z)}
        Z = self._in(Z)
        return {f"{self.name}_n{k}": self.model.predict_proba(Z, iteration_range=(0, k)) for k in self.stages}

    def spec(self):
        return dict(name=self.name, kind=self.kind, aug=self.aug if isinstance(self.aug, str) else list(self.aug),
                    clip=self.clip, sub=self.sub, stages=self.stages, params=self.params)

    def _in(self, Z):
        return np.clip(Z, -self.clip, self.clip) if self.clip else Z

    def fit(self, Z, y, oid, rs):
        if self.sub is not None:          # bagging over ORIGINAL rows (copies follow their original)
            frac, bseed = self.sub
            u = np.unique(oid)
            pick = np.random.default_rng([bseed, rs]).choice(u, int(frac * len(u)), replace=False)
            m = np.isin(oid, pick)
            Z, y = Z[m], y[m]
        Z = self._in(Z)
        k, p = self.kind, self.params
        if k == "svm":
            from sklearn.svm import SVC
            from svm_fast import FastSVC
            svc = SVC(C=p["C"], gamma=p["gamma"], cache_size=600).fit(Z, y)
            self.model = svc
            self.fast = FastSVC(svc)
        elif k == "lapsvm":
            from sklearn.svm import SVC
            svc = SVC(C=p["C"], kernel="precomputed", cache_size=600)
            from sklearn.metrics.pairwise import manhattan_distances
            G = np.exp(-p["gamma"] * manhattan_distances(Z, Z))
            svc.fit(G, y)
            self.sv = Z[svc.support_].copy()
            self.model = svc
        elif k == "chi2svm":
            # exponential chi2 kernel exp(-gamma * chi2(x, y)) on the clipped input shifted by +clip (>= 0)
            from sklearn.svm import SVC
            A = Z + self.clip
            D = chi2_dist(A, A, jobs=int(os.environ.get("CHI2_JOBS", "1")))
            fitted, used = {}, set()
            for (lc, lg), n in zip(p["grid"], self.out_names()):
                g = 2.0 ** lg
                G = np.exp(-g * D)
                svc = SVC(C=2.0 ** lc, kernel="precomputed", cache_size=600).fit(G, y)
                W, b = ovo_W(svc)
                chk = np.random.default_rng(0).choice(len(A), 300, replace=False)   # self-check vs libsvm predict
                dec = G[np.ix_(chk, svc.support_)] @ W.T + b
                assert (ovo_vote(dec) == svc.predict(G[chk])).all(), "chi2svm decision mismatch"
                fitted[n] = (g, svc.support_, W, b)
                used.update(svc.support_.tolist())
                del G
            u = np.array(sorted(used))                       # score against the union of all support vectors
            pos = {s: k for k, s in enumerate(u)}
            self.sv = A[u].copy()
            self.models = {n: (g, np.array([pos[s] for s in sup]), W, b) for n, (g, sup, W, b) in fitted.items()}
            self.model = None
        elif k == "hgb":
            from sklearn.ensemble import HistGradientBoostingClassifier
            self.model = HistGradientBoostingClassifier(**p, random_state=rs).fit(Z, y)
        elif k == "xgb":
            import xgboost as xgb
            q = dict(p)
            q.setdefault("tree_method", "hist")
            q.setdefault("n_jobs", int(os.environ.get("XGB_THREADS", "2")))
            if self.stages:
                q["n_estimators"] = max(self.stages)
            self.model = xgb.XGBClassifier(**q, random_state=rs).fit(Z, y)
        elif k == "lr":
            from sklearn.linear_model import LogisticRegression
            self.model = LogisticRegression(C=p.get("C", 1.0), max_iter=3000).fit(Z, y)
        else:
            raise ValueError(k)
        return self

    def score(self, Z):
        Z = self._in(Z)
        if self.kind == "svm":
            return _ovo_dec(self.fast, Z)
        if self.kind == "lapsvm":
            from sklearn.metrics.pairwise import manhattan_distances
            out = []
            for s in range(0, len(Z), 512):
                G = np.exp(-self.params["gamma"] * manhattan_distances(Z[s:s + 512], self.sv))
                Gf = np.zeros((len(G), self.model.shape_fit_[1]))
                Gf[:, self.model.support_] = G
                out.append(self.model.decision_function(Gf))
            return np.vstack(out)
        return self.model.predict_proba(Z)

    def is_ovo(self):
        return self.kind in ("svm", "lapsvm", "chi2svm")


def pred_from(scores, ovo):
    return ovo_vote(scores) if ovo else np.argmax(scores, -1)


# ----------------------------------------------------------------------------- jobs
def score_path(member, d, i, part):
    return SCORES / member / f"{d.replace('->', '')}_s{i}_{part}.npz"


def run_unit(members, d, i, part, n_seeds=3, save_models=False, log=None):
    """part = 'outer' or 'inner{f}'. Fits all members on the corresponding training data and stores scores."""
    t0 = time.time()
    todo = [m for m in members if any(not score_path(n, d, i, part).exists()
            or (part == "outer" and _outer_seeds(n, d, i) < n_seeds) for n in m.out_names())]
    if not todo:
        return
    Xs, ys, Xt, yt, s0, held_A = source_target(d)
    groups = {}
    for m in todo:
        groups.setdefault(m.aug if isinstance(m.aug, str) else tuple(m.aug), []).append(m)
    groups = {k: v for k, v in groups.items()}
    for aug, ms in groups.items():
        if part == "outer":
            Xa, ya, oid = aug_with_ids(Xs, ys, s0 + 1000 * i, aug)
            # leakage guard: no test-device row in the training data
            assert not (row_hash(Xt) & row_hash(Xa[:len(Xs)]))
        else:
            f = int(part[5:])
            tr, va = inner_splits(ys, seed=1000 + i)[f]
            Xa, ya, oid = aug_with_ids(Xs[tr], ys[tr], inner_seed(s0, i, f), aug, ids=tr)
            assert len(np.intersect1d(np.unique(oid), va)) == 0, "original row in both inner train and val"
            assert not (row_hash(Xs[va]) & row_hash(Xa)), "inner-val row content found in inner-train"
        prep = HARPreprocessor().fit(Xa)
        Za = prep.transform(Xa)
        tf = {}
        for m in ms:
            t1 = time.time()
            m.fit(Za, ya, oid, rs=i)
            tf[m.name] = time.time() - t1
        if part == "outer":
            keep, names = select_sets(n_seeds)
            _, sets = outer_sets(d)
            S = {n: [] for m in ms for n in m.out_names()}
            for k in keep:
                Z = prep.transform(np.asarray(sets[k]))
                for m in ms:
                    for n, v in m.score_all(Z).items():
                        S[n].append(v.astype(np.float32))
            for m in ms:
                for n in m.out_names():
                    p = score_path(n, d, i, part)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    _savez(p, scores=np.stack(S[n]), names=np.array(names), yt=yt,
                                        fit_s=tf[m.name], spec=json.dumps(m.spec()))
                if save_models:
                    FITTED.mkdir(parents=True, exist_ok=True)
                    joblib.dump(dict(prep=prep, member=m, spec=m.spec(), direction=d, seed=i),
                                FITTED / f"{m.name}_{d.replace('->', '')}_s{i}.joblib", compress=3)
        else:
            Zv = [prep.transform(Xs[va])] + [prep.transform(stress(Xs[va], sc, INNER_STRESS_SEED + f, held_A))
                                             for sc in SCEN]
            for m in ms:
                al = [m.score_all(Z) for Z in Zv]
                for n in m.out_names():
                    p = score_path(n, d, i, part)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    _savez(p, scores=np.stack([a[n].astype(np.float32) for a in al]), va=va, yv=ys[va],
                                        fit_s=tf[m.name], spec=json.dumps(m.spec()))
        for m in ms:                       # free memory
            for a in ("model", "fast", "sv", "models"):
                if hasattr(m, a) and not save_models:
                    delattr(m, a)
    if log:
        with open(log, "a") as fh:
            fh.write(f"{time.strftime('%H:%M:%S')} {d} s{i} {part} {[m.name for m in todo]} {time.time() - t0:.0f}s\n")


def _outer_seeds(name, d, i):
    p = score_path(name, d, i, "outer")
    if not p.exists():
        return 0
    nm = _npz(p)["names"]
    return 1 + max(int(x.split("|")[1]) for x in nm if x != "clean")


def run_members(members, seeds=(0,), n_seeds=3, inner=True, jobs=6, threads=2, save_models=False, log=None):
    from joblib import Parallel, delayed
    from threadpoolctl import threadpool_limits

    def unit(d, i, part):
        with threadpool_limits(limits=threads):
            run_unit(members, d, i, part, n_seeds, save_models, log)
    parts = ["outer"] + ([f"inner{f}" for f in range(K_INNER)] if inner else [])
    for d in DIRS:
        outer_sets(d)                       # build cache once, before the parallel section
    Parallel(n_jobs=jobs)(delayed(unit)(d, i, p) for i in seeds for d in DIRS for p in parts)


# ----------------------------------------------------------------------------- loading + metrics
def _npz(path, tries=60):
    """np.load with retries (a file may be in the middle of an atomic replace / old non-atomic write)."""
    for t in range(tries):
        try:
            z = np.load(path)
            return {k: z[k] for k in z.files}
        except (EOFError, ValueError, OSError) as e:
            if isinstance(e, FileNotFoundError) or t == tries - 1:
                raise
            time.sleep(5)


def _savez(path, **kw):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **kw)
    os.replace(tmp, path)


def load_outer(name, d, i, n_seeds=None):
    z = _npz(score_path(name, d, i, "outer"))
    S, names = z["scores"], list(z["names"])
    if n_seeds is not None:
        keep = [k for k, nm in enumerate(names) if nm == "clean" or int(nm.split("|")[1]) < n_seeds]
        S, names = S[keep], [names[k] for k in keep]
    return S.astype(np.float64), names, z["yt"]


def load_inner(name, d, i):
    """Concatenate inner OOF. Returns scores (14, n_src, k) [clean + 13 stress], y (n_src,), ids (n_src,)."""
    S, Y, V = [], [], []
    for f in range(K_INNER):
        z = _npz(score_path(name, d, i, f"inner{f}"))
        S.append(z["scores"]); Y.append(z["yv"]); V.append(z["va"])
    return np.concatenate(S, 1).astype(np.float64), np.concatenate(Y), np.concatenate(V)


def inner_metrics(pred, y):
    """pred (14, n). J = 0.5 clean + 0.5 mean stressed accuracy (inner selection objective)."""
    acc = 100 * (pred == y[None]).mean(1)
    return dict(clean=float(acc[0]), stress=float(acc[1:].mean()), J=float(0.5 * acc[0] + 0.5 * acc[1:].mean()))


def outer_metrics(preds, yts, names):
    """preds/yts: {d: array (n_sets, n)} / {d: (n,)}. Same definitions as the T3 harness."""
    acc = {d: 100 * (preds[d] == yts[d][None]).mean(1) for d in DIRS}
    st = np.concatenate([[acc[d][k] for k, nm in enumerate(names) if nm != "clean" and nm.split("|")[0] in SCEN]
                         for d in DIRS])
    ho = np.concatenate([[acc[d][k] for k, nm in enumerate(names) if nm.split("|")[0] in HOLD] for d in DIRS])
    per = {}
    for sc in SCEN + HOLD:
        per[sc] = float(np.mean([acc[d][k] for d in DIRS for k, nm in enumerate(names) if nm.split("|")[0] == sc]))
    pc = np.concatenate([preds[d][0] for d in DIRS])
    tc = np.concatenate([yts[d] for d in DIRS])
    cm = np.zeros((6, 6), int)
    np.add.at(cm, (tc, pc), 1)
    prec = 100 * np.diag(cm) / np.maximum(cm.sum(0), 1)
    rec = 100 * np.diag(cm) / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return dict(clean_AB=float(acc["A->B"][0]), clean_BA=float(acc["B->A"][0]),
                clean=float((acc["A->B"][0] + acc["B->A"][0]) / 2), st_mean=float(st.mean()),
                st_p5=float(np.percentile(st, 5)), st_worst=float(st.min()),
                hold=float(ho.mean()) if len(ho) else float("nan"), per_scen=per, cm=cm.tolist(),
                prec=prec.tolist(), rec=rec.tolist(), f1=f1.tolist(), pred=pc.tolist())


def compare(r, ref, true):
    """Pre-registered rule of research/t3_models/harness.py + held-out-noise guard (p5_exp.py)."""
    a, b = np.array(r["pred"]), np.array(ref["pred"])
    n10 = int(np.sum((a == true) & (b != true)))
    n01 = int(np.sum((a != true) & (b == true)))
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    clean_ok = abs(r["clean"] - ref["clean"]) <= 0.3 or p >= 0.05
    if clean_ok and r["st_mean"] >= ref["st_mean"] and r["st_p5"] >= ref["st_p5"] + 1.0:
        v = "ADOPT"
    elif clean_ok and r["st_mean"] >= ref["st_mean"] - 0.3 and r["st_p5"] >= ref["st_p5"] - 1.0:
        v = "EQUIV"
    else:
        v = "WORSE"
    if v == "WORSE" and not clean_ok and r["clean"] > ref["clean"]:
        # the rule's clean check is two-sided: a significant clean IMPROVEMENT fails it. Mark it, judge robustness.
        if r["st_mean"] >= ref["st_mean"] and r["st_p5"] >= ref["st_p5"] + 1.0:
            v = "ADOPT*"
        elif r["st_mean"] >= ref["st_mean"] - 0.3 and r["st_p5"] >= ref["st_p5"] - 1.0:
            v = "EQUIV*"
    if v.startswith("ADOPT") and r["hold"] < ref["hold"] - 0.3:
        v = "ADOPT-but-heldout-worse"
    return dict(n10=n10, n01=n01, p=float(p), verdict=v)


def true_pooled():
    return np.concatenate([source_target(d)[3] for d in DIRS])


# ----------------------------------------------------------------------------- leaderboard store (race-free)
LBDIR = OUT / "lb"


def lb_put(key, value):
    """One JSON file per leaderboard entry (atomic replace), so concurrent evaluators never clobber each other."""
    LBDIR.mkdir(parents=True, exist_ok=True)
    p = LBDIR / (hashlib.md5(key.encode()).hexdigest() + ".json")
    tmp = p.with_suffix(".tmp")
    json.dump(dict(key=key, value=value), open(tmp, "w"), default=float)
    os.replace(tmp, p)


def lb_load():
    """Merged leaderboard: legacy results/leaderboard.json, overridden by results/lb/*.json entries."""
    L = json.load(open(OUT / "leaderboard.json")) if (OUT / "leaderboard.json").exists() else {}
    for p in sorted(LBDIR.glob("*.json")) if LBDIR.exists() else []:
        try:
            e = json.load(open(p))
            L[e["key"]] = e["value"]
        except (json.JSONDecodeError, KeyError):
            pass
    return L


def lb_snapshot():
    """Write the merged view to results/leaderboard.json (called by summary.py, the single writer)."""
    L = lb_load()
    tmp = OUT / "leaderboard.json.tmp"
    json.dump(L, open(tmp, "w"), default=float)
    os.replace(tmp, OUT / "leaderboard.json")
    return L
