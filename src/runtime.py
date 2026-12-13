"""Lean inference runtime for the deployed HAR model C_ens (models/model.pkl).

Depends only on numpy and src.robust_prep / src.preprocess, so infer.py does not need the research code (or
xgboost) to load or run the model.

Pipeline for one raw 561-vector x:
  1. robust per-row preprocessing (RobustPreprocessor: sanitise, flag outliers, window standardization, KNN impute);
  2. each member scores the transformed row:
       SVM  -> one-vs-rest decision values (RBF kernel against the support vectors), clipped input -> softmax;
       XGB  -> 6 class probabilities from the trees exported to numpy arrays (NumpyXGBScorer; XGBScorer, which
               calls the xgboost library, gives the same output and is kept for export checks);
  3. equal-weight average of the two probability vectors, argmax -> label 0..5.
Platt is a generic calibrator class kept for models exported with Platt-calibrated members.
"""
import numpy as np

N_CLASSES = 6
EPS = 1e-6
# one-vs-one pair order used by libsvm / sklearn SVC: (0,1), (0,2), ..., (4,5)
PI = np.array([i for i in range(N_CLASSES) for j in range(i + 1, N_CLASSES)])
PJ = np.array([j for i in range(N_CLASSES) for j in range(i + 1, N_CLASSES)])


def ovr_from_ovo(dec):
    """sklearn's decision_function_shape='ovr' from OvO decisions: votes + bounded confidence. (n, 15) -> (n, 6)."""
    win = dec > 0
    votes = np.zeros((len(dec), N_CLASSES))
    conf = np.zeros((len(dec), N_CLASSES))
    for p in range(dec.shape[1]):
        i, j = PI[p], PJ[p]
        votes[:, i] += win[:, p]
        votes[:, j] += ~win[:, p]
        conf[:, i] += dec[:, p]
        conf[:, j] -= dec[:, p]
    return votes + conf / (3 * (np.abs(conf) + 1))


class SVMScorer:
    """RBF-SVM one-vs-one decision values as one kernel row + one matrix-vector product."""

    def __init__(self, gamma, sv, W, b, clip):
        self.gamma = float(gamma)
        self.sv = np.ascontiguousarray(sv, np.float64)
        self.sv_sq = (self.sv ** 2).sum(1)
        self.W = np.ascontiguousarray(W, np.float64)
        self.b = np.asarray(b, np.float64)
        self.clip = clip

    def __call__(self, Z):
        """Z: (n, d) transformed rows -> (n, 15) decision values."""
        Z = np.clip(Z, -self.clip, self.clip) if self.clip else Z
        d2 = self.sv_sq[None, :] + (Z ** 2).sum(1)[:, None] - 2.0 * (Z @ self.sv.T)
        return np.exp(-self.gamma * np.maximum(d2, 0.0)) @ self.W.T + self.b


class XGBScorer:
    def __init__(self, booster, n_rounds, clip):
        self.booster = booster
        self.n_rounds = int(n_rounds)
        self.clip = clip

    def __call__(self, Z):
        Z = np.clip(Z, -self.clip, self.clip) if self.clip else Z
        return self.booster.inplace_predict(Z, iteration_range=(0, self.n_rounds)).reshape(len(Z), N_CLASSES)


class NumpyXGBScorer:
    """XGBoost multi:softprob booster exported to numpy arrays (no xgboost import at inference).

    Every tree is padded to a complete binary tree of depth D in heap order (children of node h: 2h+1, 2h+2); a
    leaf above depth D becomes a split that always goes left (threshold +inf) and its value is copied into every
    leaf below it. One row walks all trees at once: D gathers over the (n_trees,) node vector, then the leaf
    values are summed per class (trees are sorted by class), the per-class base margin is added, and a softmax
    gives the probabilities. Comparisons are in float32, as in XGBoost; a missing value follows the tree's
    default direction. tools/numpy_xgb.py checks it against booster.predict.
    """

    def __init__(self, booster, n_rounds, clip):
        import json
        L = json.loads(booster.save_raw("json"))["learner"]
        M = L["gradient_booster"]["model"]
        n_class = int(L["learner_model_param"]["num_class"])
        trees = M["trees"][: int(n_rounds) * n_class]
        cls = np.array(M["tree_info"][: len(trees)])
        trees = [trees[k] for k in np.argsort(cls, kind="stable")]
        D = max(self._depth(t) for t in trees)
        I, T = 2 ** D - 1, len(trees)
        feat = np.zeros((T, I), np.int64)
        thr = np.full((T, I), np.inf, np.float32)
        defl = np.ones((T, I), bool)
        leaf = np.zeros((T, 2 ** D), np.float32)
        for k, t in enumerate(trees):
            lc, rc, sc = t["left_children"], t["right_children"], t["split_conditions"]
            stack = [(0, 0, 0)]                                  # (xgboost node id, heap index, depth)
            while stack:
                i, h, d = stack.pop()
                if lc[i] == -1:
                    lo = hi = h
                    for _ in range(D - d):
                        lo, hi = 2 * lo + 1, 2 * hi + 2
                    leaf[k, lo - I: hi - I + 1] = sc[i]
                else:
                    feat[k, h], thr[k, h], defl[k, h] = t["split_indices"][i], sc[i], t["default_left"][i]
                    stack += [(lc[i], 2 * h + 1, d + 1), (rc[i], 2 * h + 2, d + 1)]
        self.D, self.I, self.T = D, I, T
        self.feat, self.thr, self.defl, self.leaf = feat.ravel(), thr.ravel(), defl.ravel(), leaf.ravel()
        self.off = np.arange(T) * I
        self.loff = np.arange(T) * 2 ** D - I
        self.starts = np.concatenate([[0], np.cumsum(np.bincount(cls, minlength=n_class))[:-1]])
        self.base = np.array(json.loads(L["learner_model_param"]["base_score"]), np.float64)
        self.n_rounds, self.clip = int(n_rounds), clip

    @staticmethod
    def _depth(t):
        lc, rc, best, stack = t["left_children"], t["right_children"], 0, [(0, 0)]
        while stack:
            i, d = stack.pop()
            if lc[i] == -1:
                best = max(best, d)
            else:
                stack += [(lc[i], d + 1), (rc[i], d + 1)]
        return best

    def margin_row(self, z):
        z = np.asarray(z, np.float32).ravel()
        has_nan = np.isnan(z).any()
        h = np.zeros(self.T, np.int64)
        for _ in range(self.D):
            k = self.off + h
            v = z[self.feat[k]]
            left = v < self.thr[k]
            if has_nan:
                left = np.where(np.isnan(v), self.defl[k], left)
            h = 2 * h + 2 - left
        return np.add.reduceat(self.leaf[self.loff + h].astype(np.float64), self.starts) + self.base

    def __call__(self, Z):
        Z = np.atleast_2d(Z)
        Z = np.clip(Z, -self.clip, self.clip) if self.clip else Z
        m = np.vstack([self.margin_row(z) for z in Z])
        e = np.exp(m - m.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)


class InvariantXGBScorer:
    """Third member of C3inv: numpy-tree XGB on axis-permutation / sign-invariant features.

    Input Z is the output of the member's own preprocessor (family x type windows, no flag). Undo its scaler
    (U = Z * scale + mean), then per row: sorted |values| of each signed per-axis triplet (S), sorted values of
    each magnitude-type triplet (M), and the already-invariant single columns (single). Same as
    research/t4_robust/t4h.inv_features.
    """

    def __init__(self, xgb, S, M, single, mean, scale):
        self.xgb = xgb
        self.S = [np.asarray(t) for t in S]
        self.M = np.asarray(M)                  # (n_triplets, 3): sorted in one vectorized call
        self.single = np.asarray(single)
        self.mean, self.scale = np.asarray(mean, np.float64), np.asarray(scale, np.float64)

    def features(self, Z):
        U = np.atleast_2d(Z) * self.scale + self.mean
        parts = [np.sort(np.abs(U[:, t]), 1) for t in self.S]
        parts.append(np.sort(U[:, self.M], 2).reshape(len(U), -1))
        parts.append(U[:, self.single])
        return np.hstack(parts)

    def __call__(self, Z):
        return self.xgb(self.features(Z))


class Platt:
    """Per-class sigmoid on the OvR SVM scores, renormalised to sum to 1."""

    def __init__(self, ab):
        self.a = np.array([a for a, _ in ab])
        self.b = np.array([b for _, b in ab])

    def __call__(self, dec):
        p = 1.0 / (1.0 + np.exp(-(self.a * ovr_from_ovo(dec) + self.b)))
        return p / p.sum(1, keepdims=True)


class Softmax:
    """Softmax of the OvR SVM scores (the untuned SVM probabilities of the robust equal-weight ensemble)."""

    def __call__(self, dec):
        o = ovr_from_ovo(dec)
        e = np.exp(o - o.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)


class Identity:
    def __call__(self, p):
        return np.clip(p, EPS, 1)


class HARModel:
    def __init__(self, preps, members, weights, meta, warmup_row):
        self.preps = preps            # {key: fitted src.preprocess.HARPreprocessor}
        self.members = members        # list of (prep_key, scorer, calibrator)
        self.weights = np.asarray(weights, np.float64)
        self.meta = meta
        self.warmup_row = np.asarray(warmup_row, np.float64)

    def _proba(self, Z):
        return sum(w * cal(score(Z[key])) for w, (key, score, cal) in zip(self.weights, self.members))

    def predict_row(self, x):
        """One raw 561-vector -> int label 0..5."""
        x = np.asarray(x, np.float64).ravel()
        Z = {k: p.transform_row(x)[None] for k, p in self.preps.items()}
        return int(self._proba(Z).argmax(-1)[0])

    def predict_proba_row(self, x):
        """One raw 561-vector -> (6,) class probabilities (the vote the label is the argmax of)."""
        x = np.asarray(x, np.float64).ravel()
        p = self._proba({k: p.transform_row(x)[None] for k, p in self.preps.items()})[0]
        return p / p.sum()

    def predict(self, X, chunk=1024):
        """Batch of raw rows (n, 561) -> (n,) labels."""
        X = np.atleast_2d(np.asarray(X, np.float64))
        out = []
        for s in range(0, len(X), chunk):
            Z = {k: p.transform(X[s:s + chunk]) for k, p in self.preps.items()}
            out.append(self._proba(Z).argmax(-1))
        return np.concatenate(out).astype(int)

    def set_threads(self, n=1):
        for _, score, _ in self.members:
            if isinstance(score, XGBScorer):
                score.booster.set_param({"nthread": n})
