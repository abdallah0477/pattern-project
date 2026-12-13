"""PREREG addendum 15: translator fallback T.

A linear, label-free (at test time) map from raw cols 65-265 to the underlying kept columns, fitted with an
errors-in-variables correction for the known class-dependent noise of cols 65-265 (labels used in training only).
The classifier never sees cols 65-265 or translator outputs during training.
"""
import numpy as np

from corrupt import KEEP

SIG = np.array([0.149, 1.102, 2.059, 3.011, 4.006, 4.986])   # noise sd of cols 65-265 by class (T1)
NB = np.arange(65, 266)
D_OFF = 71                                                     # cols 65-135 carry the device offset


def x_of(X):
    """Translator input: raw cols 65-265, cols 65-135 centred by their own row mean (offset invariance)."""
    x = np.asarray(X, float)[:, NB].copy()
    x[:, :D_OFF] -= x[:, :D_OFF].mean(1, keepdims=True)
    return x


def _P():
    d = len(NB)
    P = np.eye(d)
    P[:D_OFF, :D_OFF] -= 1.0 / D_OFF
    return P


class Translator:
    def fit(self, Xs, ys, base, ref):
        """Xs, ys: training device original rows; base: training-device base offset; ref: ref_stats(Xs)."""
        x, y = x_of(Xs), (np.asarray(Xs, float) - base)[:, KEEP]
        # smoke-test correction 1: per-class noise variance estimated on the training device (labels: training only)
        self.sig2 = np.array([max(float(np.median(x[ys == c, D_OFF:].var(0)) - np.median(y[ys == c].var(0))), 0.0)
                              for c in range(6)])
        s2 = self.sig2[ys]
        v = float(np.median(y.var(0)))
        w = 1.0 / (s2 + v)
        self.P = _P()
        self.med, self.sd = ref["med"], ref["sd"]
        folds = np.random.default_rng(0).permutation(len(x)) % 5
        tr0 = np.trace(self._mom(x, y, w, s2)[2]) / x.shape[1]
        grid = [10.0 ** k * tr0 for k in range(-4, 2)]
        loss = []
        for a in grid:
            L = 0.0
            for f in range(5):
                t, va = folds != f, folds == f
                B, mx, my = self._solve(x[t], y[t], w[t], s2[t], a)
                if B is None:
                    L = np.inf
                    break
                r = y[va] - ((x[va] - mx) @ B + my)
                wv = w[va]
                L += (wv @ (r ** 2).sum(1)) / wv.sum() - (wv @ s2[va] / wv.sum()) * np.trace(B.T @ self.P @ B)
            loss.append(L / 5)
        self.alpha_grid, self.cv_loss = grid, loss
        if not np.isfinite(min(loss)):
            raise RuntimeError("no alpha keeps Sxx - N + alpha I positive definite")
        self.alpha = grid[int(np.argmin(loss))]
        self.B, self.mx, self.my = self._solve(x, y, w, s2, self.alpha)
        return self

    def _mom(self, x, y, w, s2):
        sw = w.sum()
        mx, my = w @ x / sw, w @ y / sw
        xc, yc = x - mx, y - my
        Sxx = (xc * w[:, None]).T @ xc / sw
        Sxy = (xc * w[:, None]).T @ yc / sw
        N = (w @ s2 / sw) * self.P
        return mx, my, Sxx, Sxy, N

    def _solve(self, x, y, w, s2, a):
        mx, my, Sxx, Sxy, N = self._mom(x, y, w, s2)
        M = Sxx - N + a * np.eye(len(Sxx))
        if np.linalg.eigvalsh(M).min() <= 0:      # smoke-test correction 2: only positive-definite alphas
            return None, mx, my
        return np.linalg.solve(M, Sxy), mx, my

    def reconstruct(self, X):
        """Underlying kept columns predicted from cols 65-265; returns a full raw row (base-free) for the classifier."""
        X = np.asarray(X, float)
        out = X.copy()
        out[:, KEEP] = (x_of(X) - self.mx) @ self.B + self.my
        return out

    def switch(self, X):
        """Per row: fraction of finite kept cells farther than 5 training sd from the training median > 0.5."""
        V = np.asarray(X, float)[:, KEEP]
        fin = np.isfinite(V)
        far = fin & (np.abs(np.where(fin, V, 0) - self.med[KEEP]) > 5 * self.sd[KEEP])
        return far.sum(1) / np.maximum(fin.sum(1), 1) > 0.5


def with_T(pred_fn, tr, X):
    """pred_fn(X) -> labels; rows where the switch fires are classified from their reconstruction."""
    p = pred_fn(X).copy()
    sw = tr.switch(X)
    if sw.any():
        p[sw] = pred_fn(tr.reconstruct(X[sw]))
    return p, sw
