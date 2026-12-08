"""T2 window-width study (derived from research/t2_gain/t2_gain_analysis.py; adds --win/--out, restricted to P1d/P3e with LR C=0.1 and HGB).
Original: preprocessing that is robust to unknown sensor gains (and offsets) on unknown feature groups.

Leak-free: the class-dependent noisy columns (default 65-265, see --noisy) are dropped in every pipeline.
Each test row is transformed alone (per-row statistics + training constants only).

Run:  python research/t2_gain/t2_gain_analysis.py [--noisy 65-265] [--seeds 20] [--quick]
Paths are relative to this file; temp files go to the scratchpad (TMP below) only if needed.
"""
import argparse, os, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data" / "Student_Release_v2"
TMP = Path("/tmp/claude-1000/s/843207323747/scratchpad")

ap = argparse.ArgumentParser()
ap.add_argument("--noisy", default="65-265", help="inclusive column range(s) to drop, e.g. '65-265' or '65-135,136-265' or 'none'")
ap.add_argument("--seeds", type=int, default=20)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--jobs", type=int, default=-1)
ap.add_argument("--win", type=int, default=20, help="window width for per-row standardization")
ap.add_argument("--out", default=None, help="JSON file for results")
args = ap.parse_args()

def parse_ranges(s):
    if s.lower() == "none":
        return np.array([], int)
    out = []
    for part in s.split(","):
        a, b = part.split("-")
        out.extend(range(int(a), int(b) + 1))
    return np.array(sorted(set(out)), int)

NOISY = parse_ranges(args.noisy)
KEEP = np.setdiff1d(np.arange(561), NOISY)
OFFB = np.arange(15, 65)                          # clean part of the observed offset block 15-135
OFFB = np.intersect1d(OFFB, KEEP)
T0 = time.time()

def log(*a):
    print(*a, flush=True)

# --------------------------------------------------------------------------------------------
# 0. data
# --------------------------------------------------------------------------------------------
cols = [str(i) for i in range(561)]
dA = pd.read_csv(DATA / "Device_A" / "train_data.csv")
dB = pd.read_csv(DATA / "Device_B" / "train_data.csv")
XA, yA = dA[cols].to_numpy(float), dA["target"].to_numpy(int)
XB, yB = dB[cols].to_numpy(float), dB["target"].to_numpy(int)
log(f"[0] A {XA.shape}, B {XB.shape}; noisy cols dropped: {args.noisy} ({len(NOISY)} cols); kept {len(KEEP)}")

# --------------------------------------------------------------------------------------------
# 1. feature layout hypothesis (public UCI HAR 561 layout) + gain type of every column
#    type L = linear in raw signal magnitude (x g), E = energy (x g^2), S = signed linear (mean/max/min of
#    signed signals, x g), I = invariant to a positive gain (corr, arCoeff, angle, skew, kurt, maxInds,
#    meanFreq, entropy treated as ~invariant)
# --------------------------------------------------------------------------------------------
def t_block(name, signed):
    n, t = [], []
    def add(stat, typ, k):
        for i in range(k):
            n.append(f"{name}-{stat}{i}"); t.append(typ)
    add("mean", "S" if signed else "S", 3)   # body signals are zero-mean signed; gravity signed
    add("std", "L", 3); add("mad", "L", 3)
    add("max", "S", 3); add("min", "S", 3)
    add("sma", "L", 1); add("energy", "E", 3); add("iqr", "L", 3); add("entropy", "I", 3)
    add("arCoeff", "I", 12); add("correlation", "I", 3)
    return n, t

def t_mag(name):
    n, t = [], []
    for stat, typ in [("mean", "L"), ("std", "L"), ("mad", "L"), ("max", "L"), ("min", "L"), ("sma", "L"),
                      ("energy", "E"), ("iqr", "L"), ("entropy", "I")]:
        n.append(f"{name}-{stat}"); t.append(typ)
    for i in range(4):
        n.append(f"{name}-arCoeff{i}"); t.append("I")
    return n, t

def f_block(name):
    n, t = [], []
    def add(stat, typ, k):
        for i in range(k):
            n.append(f"{name}-{stat}{i}"); t.append(typ)
    for stat in ["mean", "std", "mad", "max", "min"]:
        add(stat, "L", 3)
    add("sma", "L", 1); add("energy", "E", 3); add("iqr", "L", 3); add("entropy", "I", 3)
    add("maxInds", "I", 3); add("meanFreq", "I", 3); add("skewkurt", "I", 6); add("bandsEnergy", "E", 42)
    return n, t

def f_mag(name):
    n, t = [], []
    for stat, typ in [("mean", "L"), ("std", "L"), ("mad", "L"), ("max", "L"), ("min", "L"), ("sma", "L"),
                      ("energy", "E"), ("iqr", "L"), ("entropy", "I"), ("maxInds", "I"), ("meanFreq", "I"),
                      ("skewness", "I"), ("kurtosis", "I")]:
        n.append(f"{name}-{stat}"); t.append(typ)
    return n, t

FAMS = []  # (family name, sensor, builder output)
for nm, sens in [("tBodyAcc", "acc"), ("tGravityAcc", "acc"), ("tBodyAccJerk", "acc"), ("tBodyGyro", "gyro"),
                 ("tBodyGyroJerk", "gyro")]:
    FAMS.append((nm, sens, t_block(nm, True)))
for nm, sens in [("tBodyAccMag", "acc"), ("tGravityAccMag", "acc"), ("tBodyAccJerkMag", "acc"),
                 ("tBodyGyroMag", "gyro"), ("tBodyGyroJerkMag", "gyro")]:
    FAMS.append((nm, sens, t_mag(nm)))
for nm, sens in [("fBodyAcc", "acc"), ("fBodyAccJerk", "acc"), ("fBodyGyro", "gyro")]:
    FAMS.append((nm, sens, f_block(nm)))
for nm, sens in [("fBodyAccMag", "acc"), ("fBodyAccJerkMag", "acc"), ("fBodyGyroMag", "gyro"),
                 ("fBodyGyroJerkMag", "gyro")]:
    FAMS.append((nm, sens, f_mag(nm)))
FAMS.append(("angle", "mixed", ([f"angle{i}" for i in range(7)], ["I"] * 7)))
NAMES, TYPES, FAMID = [], [], []
for k, (nm, sens, (n, t)) in enumerate(FAMS):
    NAMES += n; TYPES += t; FAMID += [k] * len(n)
TYPES = np.array(TYPES); FAMID = np.array(FAMID)
assert len(NAMES) == 561, len(NAMES)
FAMNAME = [f[0] for f in FAMS]

# ---- data checks of the type hypothesis (device B; offset block taken from B where B ≈ unshifted) ----
log("\n[1] Layout hypothesis checks (UCI-HAR 561 layout; data are min-max scaled to [-1,1])")
okcols = np.setdiff1d(KEEP, np.arange(15, 136))          # columns with neither offset nor injected noise
Xc = np.vstack([XA[:, okcols], XB[:, okcols]]); yc = np.concatenate([yA, yB])
mn = Xc.min(0); static_med = np.median(Xc[yc >= 3], 0)
for ty in ["L", "E", "S", "I"]:
    m = TYPES[okcols] == ty
    log(f"  type {ty}: n={m.sum():3d} | frac col-min within 0.02 of -1: {np.mean(mn[m] < -0.98):.2f} | "
        f"median of static-class (sit/stand/lay) median: {np.median(static_med[m]):+.3f} | "
        f"frac static median < -0.9: {np.mean(static_med[m] < -0.9):.2f}")
# homogeneity degree: slope of log(x+1) on the family's reference log-scale (mean log(x+1) of its std columns)
# on dynamic rows (walk/up/down), where values are away from the -1 floor.  Expect L ~ 1, E ~ 2, I ~ 0.
eps = 1e-3
dyn = np.vstack([XA[yA <= 2], XB[yB <= 2]])
deg = np.full(561, np.nan)
for k, (nm, sens, _) in enumerate(FAMS[:-1]):
    fc = np.where(FAMID == k)[0]
    ref_cols = [c for c in fc if "-std" in NAMES[c] and c in okcols]
    if not ref_cols:
        continue
    r = np.log(np.clip(dyn[:, ref_cols] + 1, eps, None)).mean(1)
    r = r - r.mean()
    for c in fc:
        if c in okcols:
            v = np.log(np.clip(dyn[:, c] + 1, eps, None))
            deg[c] = np.dot(v - v.mean(), r) / np.dot(r, r)
for ty in ["L", "E", "S", "I"]:
    m = (TYPES == ty) & ~np.isnan(deg)
    q = np.percentile(deg[m], [25, 50, 75])
    log(f"  degree slope of log(x+1) vs family log-std, type {ty}: n={m.sum():3d} median {q[1]:+.2f} IQR [{q[0]:+.2f}, {q[2]:+.2f}]")
# bandsEnergy vs fBody 'energy' columns specifically, and std vs energy of the same axis (scale check)
for fam in ["tBodyAcc", "tBodyGyro", "fBodyAcc", "fBodyGyro"]:
    k = FAMNAME.index(fam); fc = np.where(FAMID == k)[0]
    s_ = [c for c in fc if "-std0" in NAMES[c]][0]; e_ = [c for c in fc if "-energy0" in NAMES[c]][0]
    if s_ in okcols and e_ in okcols:
        a = np.log(np.clip(dyn[:, s_] + 1, eps, None)); b = np.log(np.clip(dyn[:, e_] + 1, eps, None))
        sl = np.polyfit(a, b, 1)[0]
        log(f"  {fam}: slope log(energyX+1) vs log(stdX+1) on dynamic rows = {sl:.2f} (energy-type => ~2 if x+1 ∝ raw)")
# correlation-cluster cross-check against UCI families
fb = pd.read_csv(HERE.parent / "feature_blocks.csv")
blk = fb.set_index("feature").loc[np.arange(561), "block_id"].to_numpy()
okc = okcols
pur = []
for b in np.unique(blk[okc]):
    m = okc[blk[okc] == b]
    if len(m) >= 3:
        pur.append((len(m), np.bincount(FAMID[m]).max() / len(m), np.unique(TYPES[m]).size))
pur = np.array(pur)
log(f"  feature_blocks.csv clusters (size>=3, on clean cols): {len(pur)} clusters, "
    f"size-weighted family purity {np.average(pur[:,1], weights=pur[:,0]):.3f}, "
    f"median #gain-types per cluster {np.median(pur[:,2]):.0f}, largest cluster {int(pur[:,0].max())} cols")
sizes = np.bincount(blk[okc])
log(f"  clusters touching clean cols: {np.sum(sizes>0)}; singletons {np.sum(sizes==1)}; frac cols in clusters of size<3 "
    f"{sizes[blk[okc]][sizes[blk[okc]]<3].size/len(okc):.2f}")

# --------------------------------------------------------------------------------------------
# 2. gain groups used for per-row normalization (on kept columns only)
#    G_ft  = UCI family x gain type (L/E/S/I), split at the observed offset-block boundary (15-64 vs rest)
#    G_fam = UCI family (all types), split the same way
#    G_win = contiguous windows of 20 kept columns, split the same way (layout-agnostic control)
# --------------------------------------------------------------------------------------------
INOFF = np.isin(np.arange(561), OFFB)

def make_groups(kind):
    gs = []
    if kind in ("ft", "fam"):
        for k in range(len(FAMS)):
            for reg in (True, False):
                for ty in (["L", "E", "S", "I"] if kind == "ft" else [None]):
                    m = (FAMID == k) & (INOFF == reg) & np.isin(np.arange(561), KEEP)
                    if ty is not None:
                        m &= TYPES == ty
                    idx = np.where(m)[0]
                    if len(idx):
                        gs.append(dict(idx=idx, fam=k, type=ty or "mix", off=reg))
    elif kind == "win":
        for reg in (True, False):
            kc = KEEP[INOFF[KEEP] == reg]
            for s in range(0, len(kc), args.win):
                idx = kc[s:s + args.win]
                if len(idx) < max(5, args.win // 4) and gs and gs[-1]["off"] == reg:
                    gs[-1]["idx"] = np.concatenate([gs[-1]["idx"], idx]); continue
                gs.append(dict(idx=idx, fam=-1, type="mix", off=reg))
    return gs

GROUPS = {k: make_groups(k) for k in ("ft", "fam", "win")}
for k, gs in GROUPS.items():
    sz = np.array([len(g["idx"]) for g in gs])
    log(f"[2] groups '{k}': {len(gs)} groups on {sz.sum()} kept cols; sizes min/median/max {sz.min()}/{int(np.median(sz))}/{sz.max()}; "
        f"{np.sum(sz < 3)} groups with <3 cols")
G_FT_STRESS = [g for g in GROUPS["ft"] if len(g["idx"]) >= 3]   # candidate groups for group-wise stress tests

# --------------------------------------------------------------------------------------------
# 3. per-row preprocessing (each row uses only its own values + training constants)
# --------------------------------------------------------------------------------------------
def row_loc_scale(V, scale):
    med = np.median(V, 1, keepdims=True)
    if scale == "iqr":
        q = np.percentile(V, [25, 75], axis=1)
        s = (q[1] - q[0])[:, None]
    else:
        s = V.std(1, keepdims=True)
    return med, s

class Prep:
    """cfg keys: mode in {center, std, log}; groups in {ft, fam, win}; scale in {std, iqr};
       inv: what to do with I-type groups outside the offset block ('none'|'same')."""
    def __init__(self, mode, groups="ft", scale="std", inv="none"):
        self.mode, self.gk, self.scale, self.inv = mode, groups, scale, inv

    def plan(self):
        out = []
        if self.mode == "center":           # P0: center 15-64 by row median, nothing else
            out.append(("center", OFFB))
            return out
        for g in GROUPS[self.gk]:
            idx, ty, off = g["idx"], g["type"], g["off"]
            if ty == "I" and not off and self.inv == "none":
                continue
            if self.mode == "log" and not off:
                if ty in ("L", "E"):
                    out.append(("logc", idx)) if len(idx) >= 2 else None
                continue                      # S / I outside the offset block untouched in the log pipeline
            if ty == "I" and off:
                out.append(("center", idx)); continue
            out.append(("std" if len(idx) >= 3 else "center", idx))
        return out

    def fit(self, X):
        self.steps = self.plan()
        self.floor = []
        for kind, idx in self.steps:
            if kind == "std":
                _, s = row_loc_scale(X[:, idx], self.scale)
                self.floor.append(0.1 * np.median(s))
            else:
                self.floor.append(None)
        return self

    def transform(self, X):
        Z = X.copy()
        for (kind, idx), fl in zip(self.steps, self.floor):
            V = X[:, idx]
            if kind == "center":
                Z[:, idx] = V - np.median(V, 1, keepdims=True)
            elif kind == "std":
                med, s = row_loc_scale(V, self.scale)
                Z[:, idx] = (V - med) / np.maximum(s, fl)
            elif kind == "logc":
                L = np.log(np.clip(V + 1.0, 1e-3, None))
                Z[:, idx] = L - np.median(L, 1, keepdims=True)
        return Z[:, KEEP]

# --------------------------------------------------------------------------------------------
# 4. training augmentation (random per-group / per-block gains and offsets), seeds disjoint from tests
# --------------------------------------------------------------------------------------------
AUG_SEED = 12345
def augment(X, y, n_copies=2, seed=AUG_SEED):
    rng = np.random.default_rng(seed)
    sd = X[:, KEEP].std(0); sd_full = np.zeros(561); sd_full[KEEP] = sd
    outX, outy = [X], [y]
    for c in range(n_copies):
        Z = X.copy()
        for i in range(len(Z)):
            for _ in range(rng.integers(1, 4)):
                if rng.random() < 0.5:
                    idx = G_FT_STRESS[rng.integers(len(G_FT_STRESS))]["idx"]
                else:
                    L = rng.integers(15, 61); s = rng.integers(0, len(KEEP) - L); idx = KEEP[s:s + L]
                g = np.exp(rng.uniform(np.log(0.67), np.log(1.5)))
                o = rng.uniform(-2, 2) * np.median(sd_full[idx])
                Z[i, idx] = g * Z[i, idx] + o
        outX.append(Z); outy.append(y)
    return np.vstack(outX), np.concatenate(outy)

# --------------------------------------------------------------------------------------------
# 5. stress scenarios, applied to the held-out device (one fixed transform per seed)
# --------------------------------------------------------------------------------------------
DEV_OFF = np.zeros(561)
DEV_OFF[15:136] = XA[:, 15:136].mean(0) - XB[:, 15:136].mean(0)   # generator-side only (to apply physical gain before the injected offset)

def logu(rng, lo, hi):
    return np.exp(rng.uniform(np.log(lo), np.log(hi)))

def stress(X, scen, seed, held_is_A):
    rng = np.random.default_rng([7919, SCEN.index(scen), seed, int(held_is_A)])
    Z = X.copy()
    if scen == "S1_phys":            # per-family gain logU[0.9,1.1] propagated through min-max scaling
        off = DEV_OFF if held_is_A else np.zeros(561)
        T = Z - off
        for k in range(len(FAMS)):
            g = logu(rng, 0.9, 1.1)
            for ty, f in [("L", lambda v: g * (v + 1) - 1), ("E", lambda v: g * g * (v + 1) - 1), ("S", lambda v: g * v)]:
                m = (FAMID == k) & (TYPES == ty)
                T[:, m] = f(T[:, m])
        return T + off
    sd = X.std(0)
    if scen in ("S2_grp", "S3_grp", "S2_win", "S3_win"):
        for _ in range(rng.integers(1, 4)):
            if scen.endswith("grp"):
                idx = G_FT_STRESS[rng.integers(len(G_FT_STRESS))]["idx"]
            else:
                L = rng.integers(10, 121); s = rng.integers(0, len(KEEP) - L); idx = KEEP[s:s + L]
            g = logu(rng, 0.5, 2.0)
            o = rng.uniform(-6, 6) * np.median(sd[idx]) if scen.startswith("S3") else 0.0
            Z[:, idx] = g * Z[:, idx] + o
        return Z
    if scen == "S4_blk":
        Z[:, OFFB] *= logu(rng, 0.5, 2.0)
        return Z
    raise ValueError(scen)

SCEN = ["S1_phys", "S2_grp", "S2_win", "S3_grp", "S3_win", "S4_blk"]
NSEED = 3 if args.quick else args.seeds

# --------------------------------------------------------------------------------------------
# 6. pipelines x models, LODO clean + stress
# --------------------------------------------------------------------------------------------
def clip10(Z):
    return np.clip(Z, -10, 10)

def make_model(name):
    if name.startswith("LR"):
        return LogisticRegression(C=float(name.split("C=")[1]), max_iter=3000)
    if name.startswith("SVM"):
        return SVC(C=float(name.split("C=")[1]), gamma="scale")
    if name == "HGB":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0)

PIPES = {
    "P0  center15-64":                 dict(prep=("center",), aug=False, clip=False),
    "P0c center15-64 +clip":           dict(prep=("center",), aug=False, clip=True),
    "P1a std ft (med/std)":            dict(prep=("std", "ft", "std"), aug=False, clip=True),
    "P1b std ft (med/IQR)":            dict(prep=("std", "ft", "iqr"), aug=False, clip=True),
    "P1c std fam (med/std)":           dict(prep=("std", "fam", "std"), aug=False, clip=True),
    "P1d std win (med/std)":         dict(prep=("std", "win", "std"), aug=False, clip=True),
    "P1e std ft +I groups (med/std)":  dict(prep=("std", "ft", "std", "same"), aug=False, clip=True),
    "P2  log-center ft":               dict(prep=("log", "ft", "std"), aug=False, clip=True),
    "P3a P0c + aug":                   dict(prep=("center",), aug=True, clip=True),
    "P3b P1a + aug":                   dict(prep=("std", "ft", "std"), aug=True, clip=True),
    "P3c P1c + aug":                   dict(prep=("std", "fam", "std"), aug=True, clip=True),
    "P3d P2 + aug":                    dict(prep=("log", "ft", "std"), aug=True, clip=True),
    "P3e P1d + aug":                   dict(prep=("std", "win", "std"), aug=True, clip=True),
    "P3f P1e + aug":                   dict(prep=("std", "ft", "std", "same"), aug=True, clip=True),
}
PIPES = {k: v for k, v in PIPES.items() if k in ("P1d std win (med/std)", "P3e P1d + aug")}
MODELS_ALL = ["LR C=0.1"]
SVM_PIPES = []
HGB_PIPES = ["P1d std win (med/std)", "P3e P1d + aug"]
if args.quick:
    SVM_PIPES = SVM_PIPES[:2]

def svm_sub(y, n=1000):
    rng = np.random.default_rng(2024)
    idx = np.concatenate([rng.choice(np.where(y == c)[0], int(round(n * np.mean(y == c))), replace=False) for c in range(6)])
    return np.sort(idx)

def run_job(pname, mname, direction):
    cfg = PIPES[pname]
    (Xs, ys, Xt, yt, held_A) = (XA, yA, XB, yB, False) if direction == "A->B" else (XB, yB, XA, yA, True)
    if cfg["aug"]:
        Xs, ys = augment(Xs, ys, seed=AUG_SEED + (0 if direction == "A->B" else 1))
    prep = Prep(*cfg["prep"]).fit(Xs)
    sc = StandardScaler().fit(prep.transform(Xs))
    f = (lambda X: clip10(sc.transform(prep.transform(X)))) if cfg["clip"] else (lambda X: sc.transform(prep.transform(X)))
    t = time.time()
    mdl = make_model(mname).fit(f(Xs), ys)
    tfit = time.time() - t
    pc = mdl.predict(f(Xt)); res = {"clean": float(np.mean(pc == yt)), "pred_clean": pc.tolist()}
    # SVM prediction is slow (~4-10 s per 3.6k rows): its stress cells are scored on a fixed stratified
    # 1000-row subsample of the held-out device (the stress transform itself is built on the full device).
    sub = svm_sub(yt) if mname.startswith("SVM") else np.arange(len(yt))
    for scen in SCEN:
        res[scen] = [float(np.mean(mdl.predict(f(stress(Xt, scen, s, held_A)[sub])) == yt[sub])) for s in range(NSEED)]
    return pname, mname, direction, res, tfit

jobs = [(p, m, d) for p in PIPES for m in MODELS_ALL for d in ("A->B", "B->A")]
jobs += [(p, "SVM C=10", d) for p in SVM_PIPES for d in ("A->B", "B->A")]
if not args.quick:
    jobs += [(p, "HGB", d) for p in HGB_PIPES for d in ("A->B", "B->A")]
jobs = sorted(jobs, key=lambda j: (not j[1].startswith("SVM"), not PIPES[j[0]]["aug"]))
log(f"\n[6] running {len(jobs)} jobs ({NSEED} seeds per scenario) ...")
out = Parallel(n_jobs=args.jobs)(delayed(run_job)(*j) for j in jobs)
R = {(p, m, d): r for p, m, d, r, _ in out}
TFIT = {(p, m, d): t for p, m, d, _, t in out}
log(f"    done in {time.time()-T0:.0f}s total")

def fmt(r):
    return f"{100*np.mean(r):5.2f}/{100*np.min(r):5.2f}"

log("    (SVM rows: clean on the full held-out device; stress cells on a fixed stratified 1000-row subsample)")
hdr = "| pipeline | model | dir | clean | " + " | ".join(f"{s} mean/worst" for s in SCEN) + " | all-stress mean | all-stress worst |"
log("\n[6a] Accuracy (%) per direction: clean, and mean/worst over seeds per scenario")
log(hdr); log("|" + "---|" * (hdr.count("|") - 1))
summary = []
for p in PIPES:
    for m in MODELS_ALL + ["SVM C=10", "HGB"]:
        if (p, m, "A->B") not in R:
            continue
        for d in ("A->B", "B->A"):
            r = R[(p, m, d)]
            allv = np.concatenate([r[s] for s in SCEN])
            log(f"| {p} | {m} | {d} | {100*r['clean']:.2f} | " + " | ".join(fmt(r[s]) for s in SCEN) +
                f" | {100*allv.mean():.2f} | {100*allv.min():.2f} |")
        rr = [R[(p, m, d)] for d in ("A->B", "B->A")]
        clean = np.mean([r["clean"] for r in rr])
        per = {s: (np.mean([np.mean(r[s]) for r in rr]), min(np.min(r[s]) for r in rr)) for s in SCEN}
        allm = np.mean([per[s][0] for s in SCEN]); allw = min(per[s][1] for s in SCEN)
        summary.append((p, m, clean, per, allm, allw))

log("\n[6b] Summary averaged over both directions (mean over directions; worst = min over directions and seeds)")
hdr2 = "| pipeline | model | clean | " + " | ".join(f"{s}" for s in SCEN) + " | stress mean | stress worst |"
log(hdr2); log("|" + "---|" * (hdr2.count("|") - 1))
for p, m, clean, per, allm, allw in sorted(summary, key=lambda z: -z[4]):
    log(f"| {p} | {m} | {100*clean:.2f} | " + " | ".join(f"{100*per[s][0]:.2f}/{100*per[s][1]:.2f}" for s in SCEN) +
        f" | {100*allm:.2f} | {100*allw:.2f} |")

# --------------------------------------------------------------------------------------------
# 7. per-sample inference time (numpy path) of the top pipelines; parity check vs sklearn
# --------------------------------------------------------------------------------------------
def numpy_model(pname, mname="LR C=0.1", direction="A->B"):
    cfg = PIPES[pname]
    (Xs, ys, Xt, yt) = (XA, yA, XB, yB) if direction == "A->B" else (XB, yB, XA, yA)
    if cfg["aug"]:
        Xs, ys = augment(Xs, ys, seed=AUG_SEED + (0 if direction == "A->B" else 1))
    prep = Prep(*cfg["prep"]).fit(Xs)
    sc = StandardScaler().fit(prep.transform(Xs))
    lr = make_model(mname).fit(clip10(sc.transform(prep.transform(Xs))), ys)
    steps = [(k, idx, fl) for (k, idx), fl in zip(prep.steps, prep.floor)]
    mu, sd, W, b = sc.mean_, sc.scale_, lr.coef_.T.copy(), lr.intercept_.copy()
    scale_kind = prep.scale
    def predict_row(x):                 # x: raw 561-vector
        z = x.copy()
        for k, idx, fl in steps:
            v = x[idx]
            if k == "center":
                z[idx] = v - np.median(v)
            elif k == "std":
                if scale_kind == "iqr":
                    q1, q3 = np.percentile(v, [25, 75]); s_ = q3 - q1
                else:
                    s_ = v.std()
                z[idx] = (v - np.median(v)) / max(s_, fl)
            else:
                l = np.log(np.maximum(v + 1.0, 1e-3)); z[idx] = l - np.median(l)
        z = np.clip((z[KEEP] - mu) / sd, -10, 10)
        return int(np.argmax(z @ W + b))
    ref = lr.predict(clip10(sc.transform(prep.transform(Xt))))
    return predict_row, ref, Xt

log("\n[7] Per-sample inference (numpy, one row at a time, after warm-up; parity vs sklearn on held-out device)")
for pname in ["P3e P1d + aug"]:
    pr, ref, Xt = numpy_model(pname)
    n = 500 if args.quick else 2000
    for i in range(50):
        pr(Xt[i])
    ts = []
    preds = []
    for i in range(n):
        t = time.perf_counter(); preds.append(pr(Xt[i])); ts.append(time.perf_counter() - t)
    ts = np.array(ts) * 1e6
    par = np.mean(np.array(preds) == ref[:n])
    log(f"  {pname} + LR C=0.1 (A->B model): median {np.median(ts):.0f} us, p95 {np.percentile(ts,95):.0f} us per sample; "
        f"#row-steps {len([1 for _ in Prep(*PIPES[pname]['prep']).plan()])}; parity with sklearn {100*par:.2f}% of {n} rows")

# HGB on the P3e features: single-row latency (prep in numpy + sklearn HGB.predict on a 1-row array)
if not args.quick:
    cfg = PIPES["P3e P1d + aug"]
    Xs_, ys_ = augment(XA, yA, seed=AUG_SEED)
    prep_ = Prep(*cfg["prep"]).fit(Xs_); sc_ = StandardScaler().fit(prep_.transform(Xs_))
    f_ = lambda X: clip10(sc_.transform(prep_.transform(X)))
    hgb = make_model("HGB").fit(f_(Xs_), ys_)
    ref = hgb.predict(f_(XB))
    for i in range(20):
        hgb.predict(f_(XB[i:i+1]))
    ts, ok = [], 0
    for i in range(500):
        t = time.perf_counter(); pz = hgb.predict(f_(XB[i:i+1]))[0]; ts.append(time.perf_counter() - t); ok += pz == ref[i]
    ts = np.array(ts) * 1e6
    log(f"  P3e P1d + aug + HGB (A->B model, sklearn path incl. prep): median {np.median(ts):.0f} us, p95 {np.percentile(ts,95):.0f} us per sample; "
        f"parity row-wise vs batch {100*ok/500:.2f}% of 500; n_iter_ {hgb.n_iter_}")

log("\n[8] Model fit times (s, A->B):")
for (p, m, d), t in sorted(TFIT.items()):
    if d == "A->B" and p in ("P3b P1a + aug", "P3e P1d + aug", "P0c center15-64 +clip"):
        log(f"  {p} | {m}: {t:.1f}")
log(f"\nTotal runtime {time.time()-T0:.0f}s")

import json
if args.out:
    J = {"win": args.win, "noisy": args.noisy, "seeds": NSEED,
         "n_groups_win": len(GROUPS["win"]),
         "group_sizes": [int(len(g["idx"])) for g in GROUPS["win"]],
         "results": [{"pipeline": p, "model": m, "dir": d, **r} for (p, m, d), r in R.items()]}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(J, open(args.out, "w"))
    log(f"saved {args.out}")
