"""Preprocessing for the robust HAR project (pipeline "P3e" from research/t2_gain and research/t2_width).

Steps (every test row is transformed alone, using only training constants):
  1. drop the injected class-dependent noise columns 65-265;
  2. per-row standardization inside contiguous windows of `win` kept columns
     (z = (x - row median) / max(row std, floor)); windows never cross the boundary of the
     observed offset block (cols 15-64 vs the rest). This cancels any offset or positive gain
     shared by a window, e.g. the -12.5 device offset, without hard-coding it;
  3. StandardScaler fitted on training data;
  4. clip to [-clip, clip].

Training only: `augment()` adds copies of the training rows with random gains/offsets on
random column groups, to simulate unseen devices.

Usage:
    from src.data import load_device
    from src.preprocess import HARPreprocessor, augment
    X, y = load_device("A")
    Xa, ya = augment(X, y)
    prep = HARPreprocessor().fit(Xa)
    Z = prep.transform(Xa)            # (n, 360)
    z = prep.transform_row(X[0])      # fast single-row path, (360,)
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from .layout import family_type_groups

N_FEATURES = 561
NOISY_DEFAULT = (65, 265)        # inclusive; verified in research/t2_noise
OFFSET_DEFAULT = (15, 64)        # clean part of the observed offset block 15-135 (inclusive)


def _spread(V, scale="std", nan=False):
    """Row-wise spread of V (n, m) -> (n, 1). scale: std | mad | iqr | maxstdmad.
    MAD and IQR are rescaled to match the std for Gaussian data."""
    med = np.nanmedian if nan else np.median
    if scale == "std":
        return (np.nanstd if nan else np.std)(V, 1, keepdims=True)
    if scale == "mad":
        return 1.4826 * med(np.abs(V - med(V, 1, keepdims=True)), 1, keepdims=True)
    if scale == "iqr":
        q = (np.nanpercentile if nan else np.percentile)(V, [25, 75], axis=1)
        return ((q[1] - q[0]) / 1.349)[:, None]
    if scale == "maxstdmad":
        return np.maximum(_spread(V, "std", nan), _spread(V, "mad", nan))
    raise ValueError(scale)


def _range(r):
    return np.arange(r[0], r[1] + 1) if r is not None else np.array([], int)


def kept_columns(noisy=NOISY_DEFAULT):
    return np.setdiff1d(np.arange(N_FEATURES), _range(noisy))


def make_windows(keep, offset_block, win=20):
    """Contiguous windows of `win` kept columns, split at the offset-block boundary.
    A short tail (< max(5, win // 4) columns) is merged into the previous window."""
    keep = np.asarray(keep)
    in_off = np.isin(keep, offset_block)
    windows = []
    for reg in (True, False):
        kc = keep[in_off == reg]
        start = len(windows)
        for s in range(0, len(kc), win):
            idx = kc[s:s + win]
            if len(idx) < max(5, win // 4) and len(windows) > start:
                windows[-1] = np.concatenate([windows[-1], idx])
                continue
            windows.append(idx)
    return windows


class HARPreprocessor(BaseEstimator, TransformerMixin):
    """Per-row window standardization + StandardScaler + clip. Input: raw (n, 561) features."""

    def __init__(self, noisy=NOISY_DEFAULT, offset_block=OFFSET_DEFAULT, win=20, floor_frac=0.1, clip=10.0,
                 scale="std", win_clip=None, raw_clip=None):
        self.noisy = noisy
        self.scale = scale
        self.win_clip = win_clip      # None or k: per row, clip window cells to median +- k * MAD first
        self.raw_clip = raw_clip      # None or q: clip raw columns to the training [q, 1-q] range (+-10%)
        self.offset_block = offset_block
        self.win = win
        self.floor_frac = floor_frac
        self.clip = clip

    # ---- fitting -------------------------------------------------------------------------
    def fit(self, X, y=None):
        X = self._check(X)
        self.keep_ = kept_columns(self.noisy)
        if self.raw_clip is not None:
            lo, hi = np.nanquantile(X, [self.raw_clip, 1 - self.raw_clip], axis=0)
            self.rlo_, self.rhi_ = lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)
            X = self._rawclip(X)
        off = np.intersect1d(_range(self.offset_block), self.keep_)
        self.windows_ = make_windows(self.keep_, off, self.win)
        # windows with < 3 columns are only centred; others are standardized with a std floor
        self.kinds_ = ["std" if len(w) >= 3 else "center" for w in self.windows_]
        self.floors_ = []
        for w, kind in zip(self.windows_, self.kinds_):
            V = self._winclip(X[:, w], np.median(X[:, w], 1, keepdims=True), False) if kind == "std" else None
            self.floors_.append(self.floor_frac * float(np.median(_spread(V, self.scale))) if kind == "std" else None)
        R = self._rowstd(X)
        self.mean_ = R.mean(0)
        sd = R.std(0)
        self.scale_ = np.where(sd > 0, sd, 1.0)      # same convention as sklearn StandardScaler
        # position of each window inside the 360 kept columns (for the fast single-row path)
        pos = {c: i for i, c in enumerate(self.keep_)}
        self._wpos = [np.array([pos[c] for c in w]) for w in self.windows_]
        self.n_features_out_ = len(self.keep_)
        return self

    # ---- transforms ----------------------------------------------------------------------
    def _rowstd(self, X, nan=False):
        Z = X.copy()
        for w, kind, fl in zip(self.windows_, self.kinds_, self.floors_):
            V = X[:, w]
            if nan:
                ok = ~np.isnan(V).all(1)              # windows with no finite cell stay NaN
                Zw = np.full_like(V, np.nan)
                Vo = V[ok]
                med = np.nanmedian(Vo, 1, keepdims=True)
                if kind != "center":
                    Vo = self._winclip(Vo, med, True)
                Zw[ok] = Vo - med if kind == "center" else (Vo - med) / np.maximum(_spread(Vo, self.scale, nan=True), fl)
                Z[:, w] = Zw
                continue
            med = np.median(V, 1, keepdims=True)
            if kind == "center":
                Z[:, w] = V - med
            else:
                V = self._winclip(V, med, False)
                Z[:, w] = (V - med) / np.maximum(_spread(V, self.scale), fl)
        return Z[:, self.keep_]

    def _winclip(self, V, med, nan):
        """Per-row winsorization inside a window (offset/gain-equivariant); no-op if win_clip is None."""
        if self.win_clip is None:
            return V
        mad = 1.4826 * (np.nanmedian if nan else np.median)(np.abs(V - med), 1, keepdims=True)
        lim = np.where(mad > 0, self.win_clip * mad, np.inf)
        return np.clip(V, med - lim, med + lim)

    def _rawclip(self, X):
        return np.clip(X, self.rlo_, self.rhi_) if self.raw_clip is not None else X

    def transform(self, X):
        X = self._rawclip(self._check(X))
        bad = ~np.isfinite(X).all(1)
        Z = np.empty((len(X), len(self.keep_)))
        if (~bad).any():
            Z[~bad] = (self._rowstd(X[~bad]) - self.mean_) / self.scale_
        if bad.any():                                   # rows with NaN/inf cells: NaN-aware window stats
            Xb = np.where(np.isfinite(X[bad]), X[bad], np.nan)
            Z[bad] = (self._rowstd(Xb, nan=True) - self.mean_) / self.scale_
        Z = np.where(np.isnan(Z), 0.0, Z)               # missing cell -> training mean
        return np.clip(Z, -self.clip, self.clip)

    def transform_row(self, x):
        """Fast path for one raw 561-vector; returns the (n_kept,) transformed row.
        NaN/inf cells are ignored by the window statistics and set to the training mean."""
        x = np.asarray(x, np.float64)
        v = x[self.keep_]
        if (self.scale != "std" or self.win_clip is not None or self.raw_clip is not None
                or not np.isfinite(v).all()):
            return self.transform(x[None])[0]
        z = np.empty_like(v)
        for p, kind, fl in zip(self._wpos, self.kinds_, self.floors_):
            b = v[p]
            m = np.median(b)
            z[p] = b - m if kind == "center" else (b - m) / max(b.std(), fl)
        return np.clip((z - self.mean_) / self.scale_, -self.clip, self.clip)

    @staticmethod
    def _check(X):
        X = np.asarray(X, np.float64)
        if X.ndim == 1:
            X = X[None, :]
        if X.shape[1] != N_FEATURES:
            raise ValueError(f"expected {N_FEATURES} features, got {X.shape[1]}")
        return X


def augment(X, y, n_copies=2, gain=(0.67, 1.5), offset_std=2.0, block_len=(15, 60),
            noisy=NOISY_DEFAULT, offset_block=OFFSET_DEFAULT, seed=12345, noise_std=0.0):
    """Return [X; n_copies shifted copies] and labels. Training data only.

    For every row of every copy, 1-3 groups get x -> g * x + o, with g log-uniform in `gain`
    and o uniform in +-offset_std * (median column std of the group). A group is, with equal
    probability, a (family x gain type) group from src.layout or a random contiguous run of
    `block_len` kept columns. Defaults reproduce research/t2_gain (P3e).
    noise_std > 0 also adds Gaussian noise to the copies: per row, sigma = noise_std * U(0.5, 1.5)
    times each column's std (non-stationary noise). It uses a separate RNG, so the gain/offset draws
    are identical to noise_std = 0.
    """
    X = np.asarray(X, np.float64)
    keep = kept_columns(noisy)
    groups = family_type_groups(keep, np.intersect1d(_range(offset_block), keep))
    rng = np.random.default_rng(seed)
    sd_full = np.zeros(N_FEATURES)
    sd_full[keep] = X[:, keep].std(0)
    lo, hi = np.log(gain[0]), np.log(gain[1])
    out_X, out_y = [X], [y]
    for _ in range(n_copies):
        Z = X.copy()
        for i in range(len(Z)):
            for _ in range(rng.integers(1, 4)):
                if rng.random() < 0.5:
                    idx = groups[rng.integers(len(groups))]
                else:
                    L = rng.integers(block_len[0], block_len[1] + 1)
                    s = rng.integers(0, len(keep) - L)
                    idx = keep[s:s + L]
                g = np.exp(rng.uniform(lo, hi))
                o = rng.uniform(-offset_std, offset_std) * np.median(sd_full[idx])
                Z[i, idx] = g * Z[i, idx] + o
        if noise_std > 0:
            nrng = np.random.default_rng([seed, 7, len(out_X)])
            s_row = noise_std * nrng.uniform(0.5, 1.5, size=(len(Z), 1))
            Z[:, keep] += nrng.standard_normal((len(Z), len(keep))) * s_row * sd_full[keep]
        out_X.append(Z)
        out_y.append(y)
    return np.vstack(out_X), np.concatenate(out_y)
