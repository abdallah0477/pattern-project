"""Shared helpers for T3 experiments that change the training augmentation (so no cached stress sets).

train_data(Xs, ys, seed, aug)  aug in:
  'none'          original rows only
  'base'          augment(noise_std=0.05)                       (T2 final)
  'mix0.5'        base + 1 extra copy with gain/offset and noise 0.5 (T3 3.8 choice)
  ('mix', s)      base + 1 extra copy with noise s
fold(direction, aug, i)  -> dict(Za, ya, prep, Xt, yt, held_A); seed i shifts the augmentation seed by 1000*i.
score(predict, F, stress_seeds, holdout=True) -> per-scenario accuracy lists (fraction), clean predictions.
holdout_noise(...)  H1 Laplace 0.5, H2 Student-t3 0.5, H3 noise 1.0 on 30% of columns (never used for training).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data import load_device  # noqa: E402
from src.preprocess import HARPreprocessor, augment, kept_columns  # noqa: E402
from src.stress import SCEN, stress  # noqa: E402

HOLD = ["H1 laplace 0.5", "H2 t3 0.5", "H3 noise 1.0 on 30%"]
KEEP = kept_columns()
_DATA = {}


def data():
    if not _DATA:
        _DATA["A"] = load_device("A")
        _DATA["B"] = load_device("B")
    return _DATA


def train_data(Xs, ys, seed, aug):
    if aug == "none":
        return Xs.copy(), ys.copy()
    if aug == "base":
        return augment(Xs, ys, seed=seed, noise_std=0.05)
    s = 0.5 if aug == "mix0.5" else float(aug[1])
    Xa, ya = augment(Xs, ys, seed=seed, noise_std=0.05)
    Xe, ye = augment(Xs, ys, n_copies=1, seed=seed + 500, noise_std=s)
    n = len(Xs)
    return np.vstack([Xa, Xe[n:]]), np.concatenate([ya, ye[n:]])


def fold(direction, aug="base", i=0):
    D = data()
    (Xs, ys), (Xt, yt) = (D["A"], D["B"]) if direction == "A->B" else (D["B"], D["A"])
    s0, held_A = (12345, False) if direction == "A->B" else (12346, True)
    Xa, ya = train_data(Xs, ys, s0 + 1000 * i, aug)
    prep = HARPreprocessor().fit(Xa)
    return dict(Za=prep.transform(Xa), ya=ya, prep=prep, Xt=Xt, yt=yt, held_A=held_A, Zt=prep.transform(Xt))


def holdout_noise(X, scen, seed, held_A):
    rng = np.random.default_rng([9191, HOLD.index(scen), seed, int(held_A)])
    Z = X.copy()
    n, k = len(Z), len(KEEP)
    sd = X[:, KEEP].std(0)
    lvl = rng.uniform(0.5, 1.5, size=(n, 1))
    if scen.startswith("H1"):
        E = rng.laplace(0, 1 / np.sqrt(2), (n, k)) * 0.5
    elif scen.startswith("H2"):
        E = rng.standard_t(3, (n, k)) / np.sqrt(3) * 0.5
    else:
        E = rng.standard_normal((n, k)) * (rng.random((n, k)) < 0.3)
    Z[:, KEEP] += E * lvl * sd
    return Z


def score(predicts, F, stress_seeds, holdout=True):
    """predicts: {name: f(Z) -> labels}. Returns {name: dict(pred, stress={scen: [acc]}, hold={scen: [acc]})}."""
    out = {k: dict(pred=f(F["Zt"]), stress={sc: [] for sc in SCEN}, hold={sc: [] for sc in HOLD}) for k, f in predicts.items()}
    for sc in SCEN:
        for q in stress_seeds:
            Zs = F["prep"].transform(stress(F["Xt"], sc, q, F["held_A"]))
            for k, f in predicts.items():
                out[k]["stress"][sc].append(float(np.mean(f(Zs) == F["yt"])))
    if holdout:
        for sc in HOLD:
            for q in stress_seeds:
                Zs = F["prep"].transform(holdout_noise(F["Xt"], sc, q, F["held_A"]))
                for k, f in predicts.items():
                    out[k]["hold"][sc].append(float(np.mean(f(Zs) == F["yt"])))
    return out
