"""T4 preprocessor: HARPreprocessor + options. Every option uses training constants only and
transforms each row on its own.

windows  'contig' (current: 20 contiguous kept columns) | 'famtype' (one window per feature family x
         gain type x offset region; exact invariance to a physical per-sensor gain, see corrupt._phys_gain)
inv      None | 'append' | 'replace': sorted |angle(X/Y/Z, gravity)| (invariant to signed axis permutations);
         'replace' also drops the signed angle(X/Y/Z, g) columns
flag     None | m: per row, cells whose robust window z ((x - window median) / (1.4826 MAD)) lies outside the
         training [q0.0005, q0.9995] band widened by m * band width, |x| > 1e3 or non-finite -> NaN
impute   'mean' (NaN -> training mean, i.e. 0 after scaling) | 'knn' (mean of the k nearest training rows,
         distance over the observed coordinates only; bank = transformed ORIGINAL training rows)
"""
import warnings

import numpy as np

from feat import ANGLE_XYZ, FAMTYPE, KEEP
from src.preprocess import HARPreprocessor, _range


class Prep(HARPreprocessor):
    def __init__(self, windows="contig", inv=None, flag=None, impute="mean", knn_k=10, rfill=None, keepnoisy=False, **kw):
        super().__init__(**kw)
        self.windows, self.inv, self.flag, self.impute, self.knn_k = windows, inv, flag, impute, knn_k
        self.rfill = rfill          # PREREG addendum 4: ridge alpha for rebuilding cols 65-265, or None
        self.keepnoisy = keepnoisy  # PREREG addendum 5: append raw cols 65-265 (offset-fixed, scaled)

    def fit(self, X, X_orig=None):
        """X: training rows (augmented, may contain NaN rows); X_orig: original rows (KNN bank)."""
        X = np.asarray(X, float)
        Xf = X[np.isfinite(X[:, KEEP]).all(1)]
        super().fit(Xf)
        if self.windows == "famtype":
            off = np.intersect1d(_range(self.offset_block), self.keep_)
            wins = []
            for g in FAMTYPE:
                for reg in (True, False):
                    w = g[np.isin(g, off) == reg]
                    if len(w):
                        wins.append(w)
            assert np.array_equal(np.sort(np.concatenate(wins)), self.keep_)
            self.windows_ = wins
            self.kinds_ = ["std" if len(w) >= 3 else "center" for w in wins]
            self.floors_ = [self.floor_frac * float(np.median(Xf[:, w].std(1))) if k == "std" else None
                            for w, k in zip(wins, self.kinds_)]
            R = self._rowstd(Xf)
            self.mean_, sd = R.mean(0), R.std(0)
            self.scale_ = np.where(sd > 0, sd, 1.0)
            pos = {c: i for i, c in enumerate(self.keep_)}
            self._wpos = [np.array([pos[c] for c in w]) for w in self.windows_]
        if self.flag is not None:
            R = self._robz(Xf)
            self.flo_, self.fhi_ = np.nanquantile(R, 0.0005, 0), np.nanquantile(R, 0.9995, 0)
        if self.inv:
            A = self._inv_raw(Xf)
            self.imu_, self.isd_ = A.mean(0), A.std(0) + 1e-9
            self.angle_pos_ = np.searchsorted(self.keep_, ANGLE_XYZ)
        if self.impute == "knn":
            Xo = Xf if X_orig is None else np.asarray(X_orig, float)
            B = self._core(Xo)
            self.bank_ = B[np.random.default_rng(0).permutation(len(B))[:4000]]
        if self.keepnoisy:
            T = self._rf_target(Xf)
            self.kmu_, self.ksd_ = T.mean(0), T.std(0) + 1e-9
        if self.rfill is not None:
            from sklearn.linear_model import Ridge
            Xo = np.asarray(Xf if X_orig is None else X_orig, float)
            Xo = Xo[np.isfinite(Xo).all(1)]
            Zo = self._base(Xo)
            self.ridge_ = Ridge(alpha=self.rfill).fit(Zo, self._rf_target(Xo))
            P = self.ridge_.predict(Zo)
            self.rmu_, self.rsd_ = P.mean(0), P.std(0) + 1e-9
        return self

    @staticmethod
    def _rf_target(X):
        """raw cols 65-265; cols 65-135 minus the row median of cols 15-64 (T2 offset fix). Labels unused."""
        T = X[:, 65:266].copy()
        T[:, :71] -= np.median(X[:, 15:65], 1, keepdims=True)
        return T

    # ---- pieces -------------------------------------------------------------------------
    def _robz(self, X):
        Z = np.full((len(X), len(self.keep_)), np.nan)
        pos = {c: i for i, c in enumerate(self.keep_)}
        for w in self.windows_:
            V = X[:, w]
            med = np.nanmedian(V, 1, keepdims=True)
            mad = 1.4826 * np.nanmedian(np.abs(V - med), 1, keepdims=True)
            mad = np.where(mad > 1e-12, mad, np.nan)
            Z[:, [pos[c] for c in w]] = (V - med) / mad
        return Z

    def _flagged(self, X):
        X = np.where(np.isfinite(X) & (np.abs(X) < 1e3), X, np.nan)
        if self.flag is None:
            return X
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
        """window standardization + scaler, NaN preserved for missing / flagged cells; (n, 360)."""
        X = self._flagged(np.asarray(X, float))
        bad = np.isnan(X[:, self.keep_]).any(1)
        Z = np.empty((len(X), len(self.keep_)))
        if (~bad).any():
            Z[~bad] = self._rowstd(X[~bad])
        if bad.any():
            Z[bad] = self._rowstd(X[bad], nan=True)
        return (Z - self.mean_) / self.scale_

    def _inv_raw(self, X):
        return -np.sort(-np.abs(X[:, ANGLE_XYZ]), 1)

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
            # squared distance over observed coords, averaged by #observed
            d = (Zo ** 2).sum(1)[:, None] - 2 * Zo @ B.T + O @ (B ** 2).T
            d /= np.maximum(O.sum(1), 1)[:, None]
            nn = np.argpartition(d, self.knn_k, 1)[:, :self.knn_k]
            fill = B[nn].mean(1)
            out[r] = np.where(Mr, fill, Zr)
        return out

    def transform(self, X):
        Z = self._base(X)
        if self.rfill is not None:
            R = (self.ridge_.predict(Z) - self.rmu_) / self.rsd_
            Z = np.hstack([Z, np.clip(R, -self.clip, self.clip)])
        if self.keepnoisy:
            Xr = np.asarray(X, float)
            Xr = np.where(np.isfinite(Xr) & (np.abs(Xr) < 1e3), Xr, np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                T = Xr[:, 65:266].copy()
                T[:, :71] -= np.nanmedian(Xr[:, 15:65], 1, keepdims=True)
            K = np.clip((T - self.kmu_) / self.ksd_, -self.clip, self.clip)
            Z = np.hstack([Z, np.where(np.isnan(K), 0.0, K)])
        return Z

    def _base(self, X):
        Z = self._core(X)
        if self.impute == "knn" and np.isnan(Z).any():
            Z = self._knn(Z)
        Z = np.where(np.isnan(Z), 0.0, Z)
        Z = np.clip(Z, -self.clip, self.clip)
        if self.inv:
            Xr = np.asarray(X, float)
            A = (self._inv_raw(np.where(np.isfinite(Xr), Xr, np.nan)) - self.imu_) / self.isd_
            A = np.clip(np.where(np.isnan(A), 0.0, A), -self.clip, self.clip)
            if self.inv == "replace":
                Z = np.delete(Z, self.angle_pos_, 1)
            Z = np.hstack([Z, A])
        return Z

    def transform_row(self, x):
        """Fast path for a clean row (no missing, no flagged cell); otherwise the batch path. Same output."""
        x = np.asarray(x, float)
        if self.rfill is not None or self.keepnoisy:
            return self.transform(x[None])[0]
        v = x[self.keep_]
        if self.scale != "std" or self.win_clip is not None or not (np.isfinite(v).all() and np.abs(v).max() < 1e3):
            return self.transform(x[None])[0]
        z = np.empty_like(v)
        for p, kind, fl in zip(self._wpos, self.kinds_, self.floors_):
            b = v[p]
            m = np.median(b)
            if self.flag is not None:
                mad = 1.4826 * np.median(np.abs(b - m))
                if mad > 1e-12:
                    r = (b - m) / mad
                    wid = self.fhi_[p] - self.flo_[p]
                    if ((r < self.flo_[p] - self.flag * wid) | (r > self.fhi_[p] + self.flag * wid)).any():
                        return self.transform(x[None])[0]
            z[p] = b - m if kind == "center" else (b - m) / max(b.std(), fl)
        z = np.clip((z - self.mean_) / self.scale_, -self.clip, self.clip)
        if self.inv:
            a = np.clip((self._inv_raw(x[None])[0] - self.imu_) / self.isd_, -self.clip, self.clip)
            if self.inv == "replace":
                z = np.delete(z, self.angle_pos_)
            z = np.concatenate([z, a])
        return z
