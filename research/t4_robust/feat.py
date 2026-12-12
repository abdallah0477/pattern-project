"""Feature-layout helpers for T4 (UCI-HAR 561 layout, src/layout.py hypothesis, checked on device B:
corr(tGravityAcc-mean-k, angle(k, gravity)) = -0.99; corr(max_k, -min_k) = 0.94).

Geometry: a signed axis permutation (p, s): new axis i = s[i] * old axis p[i].
Applied to per-axis feature families consistently (time and frequency domain, angles).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.layout import FAMID, FAMILY_NAMES, FEATURE_NAMES, TYPES  # noqa: E402
from src.preprocess import kept_columns  # noqa: E402

KEEP = kept_columns()
N = 561
FAM_START = {nm: int(np.where(FAMID == k)[0][0]) for k, nm in enumerate(FAMILY_NAMES)}
T_AXIS = ["tBodyAcc", "tGravityAcc", "tBodyAccJerk", "tBodyGyro", "tBodyGyroJerk"]
F_AXIS = ["fBodyAcc", "fBodyAccJerk", "fBodyGyro"]
ANGLE_XYZ = np.array([558, 559, 560])
OFFSET_A = (15, 135, 12.4968)           # device A = device B + 12.5 on cols 15-135 (T1); the "world" keeps it
PAIR = {(0, 1): 0, (0, 2): 1, (1, 2): 2}


def base_offset(held_is_A):
    b = np.zeros(N)
    if held_is_A:
        b[OFFSET_A[0]:OFFSET_A[1] + 1] = OFFSET_A[2]
    return b


def _t_axis_cols(s0):
    """per-axis stat blocks inside a 40-col time family starting at s0: name -> (3,) or (3, k) columns"""
    c = {st: s0 + o + np.arange(3) for st, o in
         [("mean", 0), ("std", 3), ("mad", 6), ("max", 9), ("min", 12), ("energy", 16), ("iqr", 19), ("entropy", 22)]}
    c["ar"] = s0 + 25 + np.arange(12).reshape(3, 4)
    c["corr"] = s0 + 37 + np.arange(3)
    return c


def _f_axis_cols(s0):
    c = {st: s0 + o + np.arange(3) for st, o in
         [("mean", 0), ("std", 3), ("mad", 6), ("max", 9), ("min", 12), ("energy", 16), ("iqr", 19), ("entropy", 22),
          ("maxInds", 25), ("meanFreq", 28)]}
    c["skk"] = s0 + 31 + np.arange(6).reshape(3, 2)
    c["bands"] = s0 + 37 + np.arange(42).reshape(3, 14)
    return c


def geometry(X, p, s):
    """Signed axis permutation of raw rows X (n, 561) (offset already removed). A kept column whose source
    would be a dropped (noise-injected) column keeps its own value. Returns a copy."""
    Xn = X.copy()
    drop = np.setdiff1d(np.arange(N), KEEP)
    Xn[:, drop] = np.nan
    Z = _geometry(Xn, p, s)
    Z = np.where(np.isnan(Z) & ~np.isnan(X), X, Z)
    Z[:, drop] = X[:, drop]
    return Z


def _geometry(X, p, s):
    p, s = np.asarray(p), np.asarray(s, float)
    Z = X.copy()
    for nm in T_AXIS:
        c = _t_axis_cols(FAM_START[nm])
        for st in ("std", "mad", "energy", "iqr", "entropy"):
            Z[:, c[st]] = X[:, c[st][p]]
        Z[:, c["ar"].ravel()] = X[:, c["ar"][p].ravel()]
        Z[:, c["mean"]] = X[:, c["mean"][p]] * s
        mx, mn = X[:, c["max"][p]], X[:, c["min"][p]]
        Z[:, c["max"]] = np.where(s > 0, mx, -mn)
        Z[:, c["min"]] = np.where(s > 0, mn, -mx)
        for (i, j), k in PAIR.items():
            a, b = sorted((p[i], p[j]))
            Z[:, c["corr"][k]] = X[:, c["corr"][PAIR[(a, b)]]] * s[i] * s[j]
    for nm in F_AXIS:                  # magnitude spectra: sign-invariant, permute only
        c = _f_axis_cols(FAM_START[nm])
        for st in ("mean", "std", "mad", "max", "min", "energy", "iqr", "entropy", "maxInds", "meanFreq"):
            Z[:, c[st]] = X[:, c[st][p]]
        Z[:, c["skk"].ravel()] = X[:, c["skk"][p].ravel()]
        Z[:, c["bands"].ravel()] = X[:, c["bands"][p].ravel()]
    Z[:, ANGLE_XYZ] = X[:, ANGLE_XYZ[p]] * s     # angle(axis, g) ~ -g_axis (normalized); angles 554-557 invariant
    return Z


GEO_KINDS = ["flip1", "swap2", "flip1+swap2", "flip2", "signed_perm"]


def random_geo(rng, kind):
    p, s = np.arange(3), np.ones(3)
    if kind in ("flip1", "flip1+swap2"):
        s[rng.integers(3)] = -1
    if kind in ("swap2", "flip1+swap2"):
        i, j = rng.choice(3, 2, replace=False)
        p[[i, j]] = p[[j, i]]
    if kind == "flip2":
        s[rng.choice(3, 2, replace=False)] = -1
    if kind == "signed_perm":
        while True:
            p, s = rng.permutation(3), rng.choice([-1.0, 1.0], 3)
            if not ((p == np.arange(3)).all() and (s > 0).all()):
                break
    return p, s


# ---- groups used by calibration, missingness and the subspace ensemble -------------------------
def sensor_of(col):
    n = FEATURE_NAMES[col]
    return "gyro" if "Gyro" in n else ("acc" if "Acc" in n else "angle")


SENSOR = np.array([sensor_of(c) for c in range(N)])
DOMAIN = np.array(["angle" if n.startswith("angle") else n[0] for n in FEATURE_NAMES])   # t / f / angle
# coarse groups over KEPT columns, for subspace members and structured missingness
GROUPS = {
    "t_acc": np.arange(0, 40),
    "t_grav": np.arange(40, 65),
    "f_acc": np.arange(266, 424),
    "f_gyro": np.arange(424, 503),
    "f_mag": np.arange(503, 554),
    "angle": np.arange(554, 561),
}
FAMTYPE = [np.where((FAMID == k) & (TYPES == ty) & np.isin(np.arange(N), KEEP))[0]
           for k in range(len(FAMILY_NAMES)) for ty in "LESI"]
FAMTYPE = [g for g in FAMTYPE if len(g)]


def check():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((5, N))
    for kind in GEO_KINDS:
        p, s = random_geo(rng, kind)
        Y = geometry(X, p, s)
        # inverse: old axis p[i] = s[i] * new axis i  -> inverse perm q with q[p[i]] = i, sign s[i]
        q = np.argsort(p)
        assert np.allclose(geometry(Y, q, s[q]), X), kind
    assert sum(len(g) for g in GROUPS.values()) == len(KEEP)
    assert np.isin(np.concatenate(list(GROUPS.values())), KEEP).all()
    print("feat ok")


if __name__ == "__main__":
    check()
