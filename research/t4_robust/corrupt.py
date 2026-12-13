"""T4 corruption families (test "world") and the matching training-augmentation primitives.

All corruptions act on RAW (n, 561) rows. Severity is scaled by TRAINING-fold column statistics
(`ref`: dict from ref_stats(X_train)), never by the test device. The device's own base offset
(device A: -12.5 on cols 15-135) is removed before a physical corruption and added back after,
so e.g. a sign flip acts on the underlying feature, not on the synthetic offset.

Test families (device-level: one draw per (severity, seed) shared by all rows, except per-row noise/masks):
  F1 calibration  per-column offsets, physical per-sensor gain (L: g(f+1)-1, E: g^2(f+1)-1, S: g f), acc axis bias
  F2 geometry     signed axis permutations (flip, swap, ...)
  F3 noise        Gaussian / Laplace / t3, per-row level, per-family heteroscedastic factor
  F4 missing      NaN cells: iid, whole family x type groups, or whole coarse groups (sensor/domain)
  F5 impulse      spikes, + stuck columns or + saturation
  F6 SEALED       spectral (sampling-rate surrogate), drift along row order, column permutation
F6 is never used for augmentation or for any choice; it is scored once, at confirmation.
"""
import numpy as np

from feat import (ANGLE_XYZ, FAMTYPE, GEO_KINDS, GROUPS, KEEP, N, SENSOR, FAM_START, F_AXIS, _f_axis_cols,
                  geometry, random_geo)
from src.layout import TYPES

FAMS = ["F1", "F2", "F3", "F4", "F5"]
SEALED = "F6"
SEV = {"F1": [0.2, 0.4, 0.6, 0.8, 1.0], "F2": [0, 1, 2, 3, 4], "F3": [0.1, 0.25, 0.5, 0.75, 1.0],
       "F4": [0.1, 0.25, 0.4, 0.55, 0.7], "F5": [0.005, 0.01, 0.02, 0.05, 0.1], "F6": [0.2, 0.4, 0.6, 0.8, 1.0],
       "F7": [0.2, 0.4, 0.6, 0.8, 1.0], "F8": [0.2, 0.4, 0.6, 0.8, 1.0],
       "F9": [0.2, 0.4, 0.6, 0.8, 1.0], "F10": [0.2, 0.4, 0.6, 0.8, 1.0]}
FAMNAME = {"F1": "calibration", "F2": "geometry", "F3": "noise", "F4": "missing", "F5": "impulse/range",
           "F6": "sealed (spectral/drift/permutation)", "F7": "sealed 2 (sensor dropout/quantization/per-row gain)",
           "F8": "sealed 3 (low-pass/nonlinearity/mixed windows)",
           "F9": "sealed 4 (orientation tilt/window-length mismatch/acc-gyro desync)",
           "F10": "sealed 5 (compound seen families/single-sensor geometry/soft compression)"}
SEALED2 = "F7"   # PREREG addendum 9: built 2026-12-12 before MIX2/SL2 runs; scored once, after selection
SEALED3 = "F8"   # PREREG addendum 10: built 2026-12-12 before any LightGBM-study run; scored once, at step 7
SEALED5 = "F10"  # PREREG addendum 16: built 2026-12-13 before any candidate run; scored once
SEALED4 = "F9"   # PREREG addendum 14: built 2026-12-12 before any MIX3 run; scored once
_REL = np.concatenate([np.arange(8) / 7, np.arange(4) / 3, np.arange(2) / 1])   # relative band position, 14 bands


def _f9_triplets():
    """Addendum 14: (signed, magnitude) per-axis triplets fully inside KEEP."""
    from feat import T_AXIS, _t_axis_cols
    keep = set(KEEP.tolist())
    sg, mg = [], []
    for nm in T_AXIS:
        c = _t_axis_cols(FAM_START[nm])
        sg.append(c["mean"])
        mg += [c[st] for st in ("std", "mad", "max", "min", "energy", "iqr", "entropy")] + [c["ar"][:, k] for k in range(4)]
    for nm in F_AXIS:
        c = _f_axis_cols(FAM_START[nm])
        mg += [c[st] for st in ("mean", "std", "mad", "max", "min", "energy", "iqr", "entropy", "maxInds", "meanFreq")]
        mg += [c["skk"][:, k] for k in range(2)] + [c["bands"][:, b] for b in range(14)]
    sg.append(ANGLE_XYZ)
    ok = lambda t: all(int(x) in keep for x in t)  # noqa: E731
    return [np.asarray(t) for t in sg if ok(t)], [np.asarray(t) for t in mg if ok(t)]


def _rot(rng, deg):
    k = rng.standard_normal(3)
    k /= np.linalg.norm(k)
    th = np.deg2rad(deg)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def ref_stats(X):
    """Training-fold statistics used to scale severities (original rows only, offset NOT removed:
    std and quantile widths are offset-invariant; quantiles are stored relative to the median)."""
    sd = X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    med = np.median(X, 0)
    return dict(sd=sd, qlo=np.quantile(X, 0.01, 0) - med, qhi=np.quantile(X, 0.99, 0) - med, med=med)


def _phys_gain(Z, cols, g):
    t = TYPES[cols]
    v = Z[..., cols]
    out = np.where(t == "L", g * (v + 1) - 1, np.where(t == "E", g * g * (v + 1) - 1, np.where(t == "S", g * v, v)))
    Z[..., cols] = out


# ---------------------------------------------------------------- test families (device-level)
def _train_med(ref, base):
    """Training-device median of the UNDERLYING features. ref["med"] is computed on the raw training rows, which carry
    the TRAINING device's base offset; `base` is the TEST device's. Two devices: training base = base_offset(test is B).
    (Fix 2026-12-13: F5 stuck/saturation and F7 dropout used ref["med"] - base, shifting cols 15-64 by +-12.5.)"""
    from feat import base_offset
    return ref["med"] - base_offset(not base.any())


def corrupt(X, fam, level, seed, ref, base):
    """X raw (n, 561) of the held-out device; level = index 0..4 into SEV[fam]; base = device base offset."""
    rng = np.random.default_rng([777, int(fam[1]), level, seed])
    s = SEV[fam][level]
    n = len(X)
    U = X - base                     # underlying features
    sd = ref["sd"]
    if fam == "F1":
        U[:, KEEP] += rng.standard_normal(len(KEEP)) * s * sd[KEEP]                      # per-column offsets
        for sens in ("acc", "gyro"):                                                      # physical gain
            g = np.exp(rng.uniform(-s, s) * np.log(2))
            _phys_gain(U, np.where(SENSOR == sens)[0], g)
        k = rng.integers(3)                                                               # acc axis bias
        b = rng.normal(0, 0.5 * s)
        g0 = FAM_START["tGravityAcc"]
        U[:, [g0 + k, g0 + 9 + k, g0 + 12 + k]] += b
        U[:, ANGLE_XYZ[k]] -= b
    elif fam == "F2":
        p, sg = random_geo(rng, GEO_KINDS[s])
        U = geometry(U, p, sg)
    elif fam == "F3":
        dist = ["gauss", "laplace", "t3"][seed % 3]
        fac = np.exp(rng.uniform(np.log(0.5), np.log(2), len(FAMTYPE)))
        f_col = np.ones(N)
        for g, f in zip(FAMTYPE, fac):
            f_col[g] = f
        E = {"gauss": lambda sh: rng.standard_normal(sh),
             "laplace": lambda sh: rng.laplace(0, 1 / np.sqrt(2), sh),
             "t3": lambda sh: rng.standard_t(3, sh) / np.sqrt(3)}[dist]((n, len(KEEP)))
        lvl = s * rng.uniform(0.5, 1.5, (n, 1))
        U[:, KEEP] += E * lvl * sd[KEEP] * f_col[KEEP]
    elif fam == "F4":
        U[mask_rows(rng, n, s, ["iid", "famtype", "group"][seed % 3])] = np.nan
    elif fam == "F5":
        m = rng.random((n, len(KEEP))) < s
        spk = rng.choice([-1, 1], m.shape) * rng.uniform(5, 20, m.shape) * sd[KEEP]
        U[:, KEEP] += np.where(m, spk, 0.0)
        kind = seed % 3
        if kind == 1:                                     # stuck columns at one training-like value
            cols = rng.choice(KEEP, max(1, int(2 * s * len(KEEP))), replace=False)
            U[:, cols] = _train_med(ref, base)[cols] + rng.uniform(-1, 1, len(cols)) * sd[cols]
        elif kind == 2:                                   # saturation at a training quantile band
            q = min(0.45, 4 * s)
            lo = _train_med(ref, base) + ref["qlo"] * (1 - q)
            hi = _train_med(ref, base) + ref["qhi"] * (1 - q)
            U[:, KEEP] = np.clip(U[:, KEEP], lo[KEEP], hi[KEEP])
    elif fam == "F6":
        kind = seed % 3
        if kind == 0:                                     # sampling-rate surrogate: spectra shift by a fraction of a band
            t = 0.5 * s
            for nm in F_AXIS:
                c = _f_axis_cols(FAM_START[nm])
                for a in range(3):
                    bb = c["bands"][a][:8]
                    U[:, bb[:-1]] = (1 - t) * U[:, bb[:-1]] + t * U[:, bb[1:]]
                U[:, c["meanFreq"]] += t * sd[c["meanFreq"]] * rng.choice([-1, 1])
                U[:, c["maxInds"]] += t * sd[c["maxInds"]] * rng.choice([-1, 1])
        elif kind == 1:                                   # slow drift along the row order
            d = rng.standard_normal(len(KEEP)) * sd[KEEP]
            U[:, KEEP] += (np.arange(n) / max(n - 1, 1))[:, None] * 2 * s * d
        else:                                             # permute k kept columns among themselves
            k = max(2, int(40 * s))
            cols = rng.choice(KEEP, k, replace=False)
            U[:, cols] = U[:, rng.permutation(cols)]
    elif fam == "F7":
        kind = seed % 3
        idle = _train_med(ref, base)                     # training median of the underlying feature
        if kind == 0:                                     # per-row sensor dropout: one sensor reports its idle value
            rows = np.where(rng.random(n) < 0.5 * s)[0]
            sens = rng.integers(2, size=len(rows))
            for nm, k in (("acc", 0), ("gyro", 1)):
                cols = np.intersect1d(np.where(SENSOR == nm)[0], KEEP)
                r = rows[sens == k]
                U[np.ix_(r, cols)] = idle[cols] + 0.05 * sd[cols] * rng.standard_normal((len(r), len(cols)))
        elif kind == 1:                                   # quantization (resolution loss), step 0.5 s sd per column
            step = 0.5 * s * sd[KEEP]
            U[:, KEEP] = idle[KEEP] + np.round((U[:, KEEP] - idle[KEEP]) / step) * step
        else:                                             # per-row physical gain, separate per sensor
            for nm in ("acc", "gyro"):
                g = np.exp(rng.normal(0, 0.35 * s, (n, 1)))
                _phys_gain(U, np.intersect1d(np.where(SENSOR == nm)[0], KEEP), g)
    elif fam == "F8":
        kind = seed % 3
        from feat import base_offset
        idle = ref["med"] - base_offset(not base.any())  # training median of the underlying feature (training base removed)
        if kind == 0:                                     # low-pass: upper bands attenuated, meanFreq lowered
            a = np.exp(-1.5 * s * _REL)
            for nm in F_AXIS:
                c = _f_axis_cols(FAM_START[nm])
                for ax in range(3):
                    bb = c["bands"][ax]
                    U[:, bb] = a * (U[:, bb] + 1) - 1
                U[:, c["meanFreq"]] -= 0.5 * s * sd[c["meanFreq"]]
        elif kind == 1:                                   # monotone compressive nonlinearity per column
            z = (U[:, KEEP] - idle[KEEP]) / sd[KEEP]
            U[:, KEEP] = idle[KEEP] + sd[KEEP] * z / (1 + s * np.abs(z) / 3)
        else:                                             # mixed-activity windows with a random other row
            lam = 0.25 * s
            j = (np.arange(n) + rng.integers(1, n, n)) % n
            V = U[:, KEEP].copy()
            U[:, KEEP] = (1 - lam) * V + lam * V[j]
    elif fam == "F9":
        kind = seed % 3
        if kind == 0:                                     # continuous orientation tilt, 45 s degrees
            R = _rot(rng, 45 * s)
            W = R * R
            sg, mg = _f9_triplets()
            for t in sg:
                U[:, t] = U[:, t] @ R.T
            for t in mg:
                U[:, t] = U[:, t] @ W.T
        elif kind == 1:                                   # window-length mismatch
            sgn = rng.choice([-1, 1])
            w = np.exp(sgn * 0.5 * s)
            from src.layout import FEATURE_NAMES
            E = np.intersect1d(np.where(TYPES == "E")[0], KEEP)
            ent = np.intersect1d([i for i, nm in enumerate(FEATURE_NAMES) if "entropy" in nm], KEEP)
            mi = np.intersect1d(np.concatenate([_f_axis_cols(FAM_START[nm])["maxInds"] for nm in F_AXIS]), KEEP)
            U[:, E] = w * (U[:, E] + 1) - 1
            U[:, ent] -= sgn * 0.5 * s * sd[ent]
            U[:, mi] = (U[:, mi] + 1) / w - 1
        else:                                             # accelerometer / gyroscope desync
            lam = 0.5 * s
            j = (np.arange(n) + rng.integers(1, n, n)) % n
            g = np.intersect1d(np.where(SENSOR == "gyro")[0], KEEP)
            V = U[:, g].copy()
            U[:, g] = (1 - lam) * V + lam * V[j]
    elif fam == "F10":
        kind = seed % 3
        if kind == 0:                                     # compound: two seen families in sequence, same level index
            a, b = [("F1", "F3"), ("F1", "F4"), ("F3", "F5"), ("F4", "F5")][rng.integers(4)]
            Xc = corrupt(U + base, a, level, seed, ref, base)
            return corrupt(Xc, b, level, seed + 1, ref, base)
        elif kind == 1:                                   # single-sensor geometry: one sensor's axes swapped / flipped
            sens = ["acc", "gyro"][rng.integers(2)]
            i, j = rng.choice(3, 2, replace=False)
            p = np.arange(3)
            p[i], p[j] = j, i
            sgn = np.where(rng.random(3) < s, -1.0, 1.0)
            sg, mg = _f9_triplets()
            for t in sg:
                if SENSOR[t[0]] == sens:
                    U[:, t] = U[:, t[p]] * sgn
            for t in mg:
                if SENSOR[t[0]] == sens:
                    U[:, t] = U[:, t[p]]
        else:                                             # soft compression toward the training median
            m = _train_med(ref, base)[KEEP]
            c = 3 * (1.2 - s) * sd[KEEP]
            U[:, KEEP] = m + c * np.tanh((U[:, KEEP] - m) / c)
    else:
        raise ValueError(fam)
    return U + base


def mask_rows(rng, n, frac, pattern):
    """Boolean (n, 561) NaN mask hitting ~frac of the kept columns per row."""
    M = np.zeros((n, N), bool)
    k = len(KEEP)
    if pattern == "iid":
        M[:, KEEP] = rng.random((n, k)) < frac
        return M
    pool = FAMTYPE if pattern == "famtype" else list(GROUPS.values())
    for i in range(n):
        got = 0
        for j in rng.permutation(len(pool)):
            if got >= frac * k:
                break
            g = pool[j]
            if pattern == "group" and got + len(g) > 1.3 * frac * k and got > 0:
                continue
            M[i, g] = True
            got += len(g)
    return M


# ---------------------------------------------------------------- training primitives (per-row draws)
def prim_geo(X, rng, base):
    U = X - base
    out = U.copy()
    kinds = rng.integers(len(GEO_KINDS), size=len(X))
    for kk in range(len(GEO_KINDS)):
        idx = np.where(kinds == kk)[0]
        for i in idx:                                    # each row its own random op
            p, s = random_geo(rng, GEO_KINDS[kk])
            out[i] = geometry(U[i:i + 1], p, s)[0]
    return out + base


def prim_cal(X, rng, base, ref):
    U = X - base
    n = len(X)
    s = rng.uniform(0, 1, (n, 1))
    U[:, KEEP] += rng.standard_normal((n, len(KEEP))) * s * 0.5 * ref["sd"][KEEP]
    for sens in ("acc", "gyro"):
        g = np.exp(rng.uniform(-1, 1, (n, 1)) * s * np.log(2))
        _phys_gain(U, np.where(SENSOR == sens)[0], g)
    g0 = FAM_START["tGravityAcc"]
    k = rng.integers(3, size=n)
    b = rng.normal(0, 0.5, n) * s[:, 0]
    r = np.arange(n)
    for o in (0, 9, 12):
        U[r, g0 + o + k] += b
    U[r, ANGLE_XYZ[k]] -= b
    return U + base


def prim_drop(X, rng):
    out = X.copy()
    frac = rng.uniform(0.05, 0.5, len(X))
    pats = rng.integers(3, size=len(X))
    for p, name in enumerate(["iid", "famtype", "group"]):
        idx = np.where(pats == p)[0]
        for f in np.unique(np.round(frac[idx], 2)):
            ii = idx[np.round(frac[idx], 2) == f]
            out[ii] = np.where(mask_rows(rng, len(ii), f, name), np.nan, out[ii])
    return out


def prim_noise(X, rng, level, ref):
    out = X.copy()
    s_row = level * rng.uniform(0.5, 1.5, (len(X), 1))
    out[:, KEEP] += rng.standard_normal((len(X), len(KEEP))) * s_row * ref["sd"][KEEP]
    return out
