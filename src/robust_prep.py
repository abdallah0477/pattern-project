"""Robust preprocessor of the deployed model C_ens (models/model.pkl): HARPreprocessor + flag -> KNN impute.

Lean copy of research/t4_robust/prep.Prep restricted to the deployed options (contiguous windows, flag=0.25,
impute='knn'); tools/export_robust.py checks that both give identical output. Every constant comes from the
training data; each row is transformed on its own.

flag   per row, a cell whose robust window z ((x - window median) / (1.4826 MAD)) lies outside the training
       [q0.0005, q0.9995] band widened by `flag` x band width, |x| >= 1e3 or a non-finite value -> missing
impute missing cells -> mean of the k nearest training rows, distance over the row's observed coordinates only
       (bank = 4,000 transformed original training rows)
"""
import warnings

import numpy as np

from src.preprocess import HARPreprocessor


class RobustPreprocessor(HARPreprocessor):
    def __init__(self, flag=0.25, knn_k=10, bank_size=4000, **kw):
        super().__init__(**kw)
        self.flag, self.knn_k, self.bank_size = flag, knn_k, bank_size

    def fit(self, X, X_orig=None):
        """X: training rows (augmented); X_orig: original training rows (KNN bank)."""
        X = np.asarray(X, float)
        Xf = X[np.isfinite(X[:, self._keep_cols()]).all(1)] if np.isnan(X).any() else X
        super().fit(Xf)
        R = self._robz(Xf)
        self.flo_, self.fhi_ = np.nanquantile(R, 0.0005, 0), np.nanquantile(R, 0.9995, 0)
        Xo = Xf if X_orig is None else np.asarray(X_orig, float)
        B = self._core(Xo)
        self.bank_ = B[np.random.default_rng(0).permutation(len(B))[:self.bank_size]]
        return self

    def _keep_cols(self):
        from src.preprocess import kept_columns
        return kept_columns(self.noisy)

    def _robz(self, X):
        Z = np.full((len(X), len(self.keep_)), np.nan)
        for w, p in zip(self.windows_, self._wpos):
            V = X[:, w]
            with warnings.catch_warnings():          # an all-missing window gives NaN, handled downstream
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(V, 1, keepdims=True)
                mad = 1.4826 * np.nanmedian(np.abs(V - med), 1, keepdims=True)
            mad = np.where(mad > 1e-12, mad, np.nan)
            Z[:, p] = (V - med) / mad
        return Z

    def _flagged(self, X):
        X = np.where(np.isfinite(X) & (np.abs(X) < 1e3), X, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            R = self._robz(X)
        wid = self.fhi_ - self.flo_
        bad = (R < self.flo_ - self.flag * wid) | (R > self.fhi_ + self.flag * wid)
        Xk = X[:, self.keep_]
        Xk[bad] = np.nan
        X = X.copy()
        X[:, self.keep_] = Xk
        return X

    def _core(self, X):
        """window standardization + scaler with missing / flagged cells kept as NaN; (n, 360)."""
        X = self._flagged(np.asarray(X, float))
        bad = np.isnan(X[:, self.keep_]).any(1)
        Z = np.empty((len(X), len(self.keep_)))
        if (~bad).any():
            Z[~bad] = self._rowstd(X[~bad])
        if bad.any():
            Z[bad] = self._rowstd(X[bad], nan=True)
        return (Z - self.mean_) / self.scale_

    def _knn(self, Z):
        out = Z.copy()
        miss = np.isnan(Z)
        rows = np.where(miss.any(1))[0]
        B = self.bank_
        for s in range(0, len(rows), 256):
            r = rows[s:s + 256]
            Zr, Mr = Z[r], miss[r]
            O = (~Mr).astype(float)
            Zo = np.where(Mr, 0.0, Zr)
            d = (Zo ** 2).sum(1)[:, None] - 2 * Zo @ B.T + O @ (B ** 2).T
            d /= np.maximum(O.sum(1), 1)[:, None]
            nn = np.argpartition(d, self.knn_k, 1)[:, :self.knn_k]
            out[r] = np.where(Mr, B[nn].mean(1), Zr)
        return out

    def transform(self, X):
        Z = self._core(np.atleast_2d(X))
        if np.isnan(Z).any():
            Z = self._knn(Z)
        Z = np.where(np.isnan(Z), 0.0, Z)
        return np.clip(Z, -self.clip, self.clip)

    def transform_row(self, x):
        """Fast path for a clean row (no missing, no flagged cell); otherwise the batch path. Same output."""
        x = np.asarray(x, float)
        v = x[self.keep_]
        if self.scale != "std" or self.win_clip is not None or not (np.isfinite(v).all() and np.abs(v).max() < 1e3):
            return self.transform(x[None])[0]
        z = np.empty_like(v)
        for p, kind, fl in zip(self._wpos, self.kinds_, self.floors_):
            b = v[p]
            m = np.median(b)
            mad = 1.4826 * np.median(np.abs(b - m))
            if mad > 1e-12:
                r = (b - m) / mad
                wid = self.fhi_[p] - self.flo_[p]
                if ((r < self.flo_[p] - self.flag * wid) | (r > self.fhi_[p] + self.flag * wid)).any():
                    return self.transform(x[None])[0]
            z[p] = b - m if kind == "center" else (b - m) / max(b.std(), fl)
        return np.clip((z - self.mean_) / self.scale_, -self.clip, self.clip)
