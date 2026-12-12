"""Lean inference runtime for the deployed HAR model (models/model.pkl).

HARModel reproduces research/t3_ensemble/deploy.DeployedModel for the soft-vote ensemble
soft_platt_Jrob[SVM + XGB + noisy SVM], but depends only on numpy, xgboost and src.preprocess,
so infer.py does not need the research code to load or run it.

Pipeline for one raw 561-vector x:
  1. per-row window standardization (HARPreprocessor.transform_row), one preprocessor per augmentation;
  2. each member scores its transformed row:
       SVM  -> 15 one-vs-one decision values (RBF kernel against the support vectors), clipped input;
       XGB  -> 6 class probabilities (multi:softprob);
  3. each score is calibrated to 6 probabilities (Platt on the SVM OvR scores; identity+clip for XGB);
  4. weighted sum of the probabilities, argmax -> label 0..5.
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
