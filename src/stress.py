"""Synthetic unseen-device stress tests, applied to RAW (n, 561) features of a held-out device.

Same generator as research/t2_robust/robust_exp.py (identical seeds), so numbers are comparable.
Families: shift (S2-S4: gains/offsets on random column runs or the offset block),
S5 non-stationary noise, S6 spikes (outlier cells), S7 missing/inf cells.
"""
import numpy as np

from .preprocess import kept_columns

KEEP = kept_columns()
OFFB = np.arange(15, 65)
SCEN = ["S2 gain", "S3 gain+offset", "S4 block gain",
        "S5 noise 0.1", "S5 noise 0.3", "S5 noise 0.5", "S5 noise 1.0",
        "S6 spikes 0.01", "S6 spikes 0.05",
        "S7 1 cell", "S7 5 cells", "S7 1 window", "S7 3 windows"]
FAMILY = {s: ("shift" if s[:2] in ("S2", "S3", "S4") else s[:2]) for s in SCEN}


def _logu(rng, lo, hi):
    return np.exp(rng.uniform(np.log(lo), np.log(hi)))


def stress(X, scen, seed, held_is_A):
    rng = np.random.default_rng([4242, SCEN.index(scen), seed, int(held_is_A)])
    Z = X.copy()
    sd = X[:, KEEP].std(0)
    n = len(Z)
    if scen in ("S2 gain", "S3 gain+offset"):
        for _ in range(rng.integers(1, 4)):
            L = rng.integers(10, 121)
            s = rng.integers(0, len(KEEP) - L)
            idx = KEEP[s:s + L]
            g = _logu(rng, 0.5, 2.0)
            o = rng.uniform(-6, 6) * np.median(X[:, idx].std(0)) if scen.startswith("S3") else 0.0
            Z[:, idx] = g * Z[:, idx] + o
    elif scen == "S4 block gain":
        Z[:, OFFB] *= _logu(rng, 0.5, 2.0)
    elif scen.startswith("S5 noise"):
        lvl = float(scen.split()[-1])
        s_row = lvl * rng.uniform(0.5, 1.5, size=(n, 1))
        Z[:, KEEP] += rng.standard_normal((n, len(KEEP))) * s_row * sd
    elif scen.startswith("S6 spikes"):
        frac = float(scen.split()[-1])
        mask = rng.random((n, len(KEEP))) < frac
        spikes = rng.choice([-1, 1], size=mask.shape) * rng.uniform(5, 20, size=mask.shape) * sd
        Z[:, KEEP] += np.where(mask, spikes, 0.0)
    elif scen.startswith("S7"):
        kind = scen.split(maxsplit=1)[1]
        for i in range(n):
            k = int(kind.split()[0])
            if "cell" in kind:
                cols = rng.choice(KEEP, k, replace=False)
            else:
                cols = np.concatenate([KEEP[s:s + 20] for s in rng.integers(0, len(KEEP) - 20, k)])
            Z[i, cols] = np.nan
            if i % 10 == 0:
                Z[i, cols[0]] = np.inf
    else:
        raise ValueError(scen)
    return Z
