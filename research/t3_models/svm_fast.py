"""Fast single-row prediction for a fitted sklearn SVC (RBF kernel, one-vs-one voting).

Prediction = libsvm's: for every class pair (i, j), i < j,
  dec_ij = sum_{s in SV_i} alpha^{(j-1)}_s K(x, s) + sum_{s in SV_j} alpha^{(i)}_s K(x, s) + b_ij
vote i if dec_ij > 0 else j; the class with most votes wins (ties -> lowest class index).
All 15 pair decisions are one matrix-vector product W @ k + b, with W (n_pairs x n_SV) precomputed.
Correctness is checked against SVC.predict in check() (must agree on every row).
"""
import numpy as np


class FastSVC:
    def __init__(self, svc, dtype=np.float64):
        if svc.kernel != "rbf":
            raise ValueError("RBF only")
        self.gamma = float(svc._gamma)
        self.sv = np.ascontiguousarray(svc.support_vectors_, dtype=dtype)
        self.sv_sq = (self.sv.astype(np.float64) ** 2).sum(1)
        self.classes = svc.classes_
        n_cls = len(self.classes)
        start = np.concatenate([[0], np.cumsum(svc.n_support_)])
        dual = svc._dual_coef_ if hasattr(svc, "_dual_coef_") else svc.dual_coef_
        pairs, rows = [], []
        for i in range(n_cls):
            for j in range(i + 1, n_cls):
                w = np.zeros(len(self.sv))
                si, sj = slice(start[i], start[i + 1]), slice(start[j], start[j + 1])
                w[si] = dual[j - 1, si]
                w[sj] = dual[i, sj]
                rows.append(w)
                pairs.append((i, j))
        self.W = np.array(rows)
        self.b = np.asarray(svc._intercept_, np.float64)
        self.pi = np.array([p[0] for p in pairs])
        self.pj = np.array([p[1] for p in pairs])
        self.n_cls = n_cls

    def decisions(self, x):
        x = np.asarray(x, self.sv.dtype)
        d2 = self.sv_sq + float(x @ x) - 2.0 * (self.sv @ x)
        k = np.exp(-self.gamma * np.maximum(d2, 0.0))
        return self.W @ k + self.b

    def predict_row(self, x):
        dec = self.decisions(x)
        votes = np.bincount(np.where(dec > 0, self.pi, self.pj), minlength=self.n_cls)
        return self.classes[int(np.argmax(votes))]


    def predict(self, Z, chunk=512):
        """Batched prediction: kernel block via one matrix product per chunk (BLAS), then OvO voting."""
        Z = np.asarray(Z, self.sv.dtype)
        out = np.empty(len(Z), dtype=self.classes.dtype)
        rows = np.arange(min(chunk, len(Z)))
        for s in range(0, len(Z), chunk):
            z = Z[s:s + chunk]
            d2 = self.sv_sq[None, :] + (z.astype(np.float64) ** 2).sum(1)[:, None] - 2.0 * (z @ self.sv.T)
            dec = np.exp(-self.gamma * np.maximum(d2, 0.0)) @ self.W.T + self.b
            win = np.where(dec > 0, self.pi[None, :], self.pj[None, :])
            votes = np.zeros((len(z), self.n_cls), np.int64)
            r = rows[:len(z)]
            for p in range(win.shape[1]):
                votes[r, win[:, p]] += 1
            out[s:s + chunk] = self.classes[np.argmax(votes, 1)]
        return out


def check(svc, Z):
    """Fraction of rows where FastSVC agrees with svc.predict (must be 1.0)."""
    f = FastSVC(svc)
    ref = svc.predict(Z)
    return float(np.mean([f.predict_row(z) == r for z, r in zip(Z, ref)]))
