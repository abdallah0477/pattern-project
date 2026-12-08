#!/usr/bin/env python3
"""T2: injected-noise analysis (Goal 1) and drop-vs-denoise comparison (Goal 2).

Run from anywhere:  python3 research/t2_noise/t2_noise_analysis.py
Inputs : data/Student_Release_v2/Device_{A,B}/train_data.csv (paths relative to this file)
Outputs: stdout (all numbers), research/t2_noise/noisy_columns.csv, research/t2_noise/figures/*.png
Rules  : fixed seeds; every feature transform is per-row and uses only training-fitted
         constants (no test-set statistics). Test labels are used ONLY by the leak tests
         (to decide how much extra noise to add to a test row), never by a model.
"""
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from scipy.special import gammaln
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
T0 = time.time()
SEED = 0
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
DATA = os.path.join(ROOT, "data", "Student_Release_v2")
NF = 561
CLASSES = ["walk", "up", "down", "sit", "stand", "lay"]
# Exact duplicate pairs in the UCI-HAR layout: tBodyAccMag-* (200-212) == tGravityAccMag-* (213-225).
DUP = [(200 + i, 213 + i) for i in range(13)]
np.set_printoptions(precision=3, suppress=True, linewidth=200)


def load(dev):
    d = pd.read_csv(os.path.join(DATA, f"Device_{dev}", "train_data.csv"))
    return d[[str(i) for i in range(NF)]].values.astype(float), d["target"].values.astype(int)


DEV = {k: load(k) for k in "AB"}
print(f"Loaded A {DEV['A'][0].shape}, B {DEV['B'][0].shape}")


def dup_diffs(X):
    """(x_i - x_j)/sqrt(2) over the 13 exact duplicate pairs: pure noise, N(0, sigma^2) per cell."""
    return np.stack([X[:, i] - X[:, j] for i, j in DUP], 1) / np.sqrt(2)


def sigma_hat(X):
    """Label-free per-row noise std estimate from the 13 duplicate pairs (13 dof)."""
    return np.sqrt((dup_diffs(X) ** 2).mean(1))


def mean_abs_offdiag(C):
    return np.abs(C[np.triu_indices(C.shape[0], 1)]).mean()


# =====================================================================================
print("\n" + "=" * 90 + "\nGOAL 1: which columns carry injected noise, and the noise model\n" + "=" * 90)
SIG = {}
for dev in "AB":
    X, y = DEV[dev]
    D = dup_diffs(X)
    print(f"\n--- Device {dev}: noise from 13 exact duplicate pairs (cols 200-212 vs 213-225) ---")
    # sanity: the duplicates are exact outside the noise -> check a clean exact pair (16 vs 281)
    sk, mk, sek, ku, sw = [], [], [], [], []
    for k in range(6):
        d = D[y == k]
        sk.append(d.std()); mk.append(d.mean()); sek.append(d.std() / np.sqrt(d.size))
        ku.append(stats.kurtosis(d.ravel())); sw.append(stats.skew(d.ravel()))
    sk = np.array(sk); SIG[dev] = sk
    print("sigma_k (per class)      :", np.round(sk, 3))
    print("noise mean per class     :", np.round(mk, 3), " (SE", np.round(sek, 3), ")")
    print("excess kurtosis per class:", np.round(ku, 3), " (Gaussian 0, diff of 2 uniforms -0.6)")
    print("skewness per class       :", np.round(sw, 3))
    b, a = np.polyfit(np.arange(6), sk, 1)
    print(f"linear fit sigma_k = {a:.3f} + {b:.3f}*k ; residuals {np.round(sk - (a + b * np.arange(6)), 3)}")
    # per-pair sigma (are all 13 pairs at the same level?)
    pp = np.array([[D[y == k][:, p].std() for p in range(13)] for k in range(6)])
    print("per-pair sigma CV across 13 pairs, per class:", np.round(pp.std(1) / pp.mean(1), 3),
          " (sampling CV ~", np.round([1 / np.sqrt(2 * (y == k).sum()) for k in range(6)], 3), ")")
    # fixed sigma per class vs random per row
    sh = sigma_hat(X)
    obs = np.array([sh[y == k].std() for k in range(6)])
    # exact sd of sigma*sqrt(chi2_13/13): E = sqrt(2/13) Gamma(7)/Gamma(6.5)
    m13 = np.sqrt(2 / 13) * np.exp(gammaln(7.0) - gammaln(6.5))
    exp = sk * np.sqrt(1 - m13 ** 2)
    print("per-row sigma_hat sd within class: observed", np.round(obs, 3), " expected if sigma fixed per class",
          np.round(exp, 3), " ratio", np.round(obs / exp, 3))
    # independence across cells: correlations among the 13 diff columns within class
    for k in (3, 5):
        n = (y == k).sum()
        print(f"class {k}: mean |r| among the 13 diff columns = {mean_abs_offdiag(np.corrcoef(D[y == k].T)):.3f}"
              f" (independence: E|r| ~ {np.sqrt(2 / (np.pi * n)):.3f})")
    print(f"corr(sigma_hat, row index) = {np.corrcoef(sh, np.arange(len(sh)))[0, 1]:.3f};"
          f" corr(sigma_hat, label) = {np.corrcoef(sh, y)[0, 1]:.3f}")
    print(f"clean exact pair 16 vs 281 (energy, t vs f domain): sd of difference = {(X[:, 16] - X[:, 281]).std():.4f}")

# ---------------- per-column evidence --------------------------------------------------
print("\n--- Per-column evidence (each device) ---")
cols = {}
for dev in "AB":
    X, y = DEV[dev]
    sk = SIG[dev]
    V = np.array([X[y == k].var(0) for k in range(6)])              # 6 x 561 within-class variances
    Z = np.c_[np.ones(6), sk ** 2]
    coef = np.linalg.lstsq(Z, V, rcond=None)[0]
    pred = Z @ coef
    r2 = 1 - ((V - pred) ** 2).sum(0) / ((V - V.mean(0)) ** 2).sum(0)
    ratio = np.sqrt(V[5] / V[0])
    C5 = np.corrcoef(X[y == 5].T); np.fill_diagonal(C5, 0)
    C0 = np.corrcoef(X[y == 0].T); np.fill_diagonal(C0, 0)
    res5 = X[y == 5] - X[y == 5].mean(0)
    cols[dev] = dict(slope=coef[1], icpt=coef[0], r2=r2, sd_ratio=ratio, maxr5=np.abs(C5).max(1),
                     maxr0=np.abs(C0).max(1), kurt5=stats.kurtosis(res5, axis=0), V=V)

noisy = (cols["A"]["slope"] > 0.5) & (cols["B"]["slope"] > 0.5)
NOISY = np.where(noisy)[0]
CLEAN = np.where(~noisy)[0]
print(f"noisy (ladder slope > 0.5 on BOTH devices): {noisy.sum()} columns, min {NOISY.min()}, max {NOISY.max()},"
      f" contiguous={bool(np.all(np.diff(NOISY) == 1))}")
for dev in "AB":
    c = cols[dev]
    s, oth = c["slope"], ~noisy
    print(f"Device {dev}: slope noisy median {np.median(s[noisy]):.3f} [min {s[noisy].min():.3f}, max {s[noisy].max():.3f}];"
          f" clean max |slope| {np.abs(s[oth]).max():.4f} (median {np.median(np.abs(s[oth])):.4f})")
    print(f"   ladder fit R^2: noisy min {c['r2'][noisy].min():.4f} median {np.median(c['r2'][noisy]):.4f};"
          f" clean median {np.median(c['r2'][oth]):.3f}")
    print(f"   slope at cols 62-68: {np.round(s[62:69], 3)} ; cols 262-268: {np.round(s[262:269], 3)}")
    print(f"   crude check sd(class5)/sd(class0) > 3: {np.sum(c['sd_ratio'] > 3)} columns "
          f"({np.sum((c['sd_ratio'] > 3) & oth)} of them outside the noisy set; those have max slope "
          f"{np.abs(s[(c['sd_ratio'] > 3) & oth]).max() if np.any((c['sd_ratio'] > 3) & oth) else float('nan'):.4f})")
    print(f"   class-5 max|r| with any other col: noisy median {np.median(c['maxr5'][noisy]):.3f} (max {c['maxr5'][noisy].max():.3f});"
          f" clean median {np.median(c['maxr5'][oth]):.3f}")
    print(f"   class-0 max|r| (low noise): noisy median {np.median(c['maxr0'][noisy]):.3f}; clean median {np.median(c['maxr0'][oth]):.3f}")
    print(f"   class-5 excess kurtosis of residuals: noisy median {np.median(c['kurt5'][noisy]):.3f}"
          f" [5%,95%] {np.round(np.percentile(c['kurt5'][noisy], [5, 95]), 3)} (Gaussian 0, uniform -1.2);"
          f" clean median {np.median(c['kurt5'][oth]):.2f}")
print(f"slope agreement A vs B on noisy cols: r = {np.corrcoef(cols['A']['slope'][noisy], cols['B']['slope'][noisy])[0, 1]:.3f}"
      " (near 0 => per-column slope differences are sampling noise, not a column-specific scale)")

# ---------------- absolute vs relative sigma ------------------------------------------
print("\n--- Absolute vs relative noise scale ---")
for dev in "AB":
    X, y = DEV[dev]
    sk = SIG[dev]
    V = cols[dev]["V"]
    p = np.bincount(y, minlength=6) / len(y)
    noise_var = (p * sk ** 2).sum()
    # natural variance of a column, approx: between-class variance of class means (zero-mean noise leaves
    # means intact) + within-class natural variance, using class 0 (sigma0 ~0.15) as the proxy for all classes.
    # (total var - pooled noise var is unusable: its sampling error ~0.4 exceeds the natural variance.)
    M = np.array([X[y == k].mean(0) for k in range(6)])
    between = (p[:, None] * (M - (p[:, None] * M).sum(0)) ** 2).sum(0)
    nat = between + np.clip(V[0] - sk[0] ** 2, 0, None)
    exc = V[5] - V[0]                                # excess variance class 5 over class 0
    n5, n0 = (y == 5).sum(), (y == 0).sum()
    samp_cv = np.sqrt(2 / (n5 - 1))                  # CV of a variance estimate at n5
    print(f"Device {dev}: excess var (class5-class0) on noisy cols mean {exc[noisy].mean():.3f}, CV {exc[noisy].std() / exc[noisy].mean():.3f}"
          f" (pure sampling CV ~{samp_cv:.3f}); expected sigma5^2-sigma0^2 = {sk[5] ** 2 - sk[0] ** 2:.3f}")
    natsd = np.sqrt(np.clip(V[0][noisy] - sk[0] ** 2, 1e-6, None))
    print(f"   natural sd (class-0 var - sigma0^2) of noisy cols: median {np.median(natsd):.3f}, range [{natsd.min():.3f},{natsd.max():.3f}];"
          f" corr(excess var, natural sd) = {np.corrcoef(exc[noisy], natsd)[0, 1]:.3f}")
    cols[dev]["natvar"] = nat
    cols[dev]["noise_var"] = noise_var
    snr = np.where(noisy, np.clip(nat, 0, None) / noise_var, np.nan)
    cols[dev]["snr"] = snr
    print(f"   pooled noise variance sum_k p_k sigma_k^2 = {noise_var:.3f}; approx natural var of noisy cols median {np.median(nat[noisy]):.4f}"
          f" [5%,95%] {np.round(np.percentile(nat[noisy], [5, 95]), 4)}")
    print(f"   SNR (natural var / pooled noise var) on noisy cols: median {np.nanmedian(snr):.4f}, max {np.nanmax(snr):.4f}")
    snrk = np.array([np.median(np.clip(nat[noisy], 0, None) / sk[k] ** 2) for k in range(6)])
    print(f"   per-class median SNR (natural var / sigma_k^2): {np.round(snrk, 4)}")
    print(f"   clean cols for comparison: natural var median {np.median(X[:, ~noisy].var(0)):.4f}")

# ---------------- class means: zero-mean noise? ---------------------------------------
print("\n--- Is the noise zero-mean (class means shifted)? exact clean partners ---")
for dev in "AB":
    X, y = DEV[dev]
    sk = SIG[dev]
    X0 = X[y == 0]
    Zc = (X0[:, CLEAN] - X0[:, CLEAN].mean(0)) / (X0[:, CLEAN].std(0) + 1e-12)
    Zn = (X0[:, NOISY] - X0[:, NOISY].mean(0)) / X0[:, NOISY].std(0)
    R = Zn.T @ Zc / len(X0)
    sel_means = []
    for jj, j in enumerate(NOISY):
        c = CLEAN[np.argmax(np.abs(R[jj]))]
        a, b = np.polyfit(X0[:, c], X0[:, j], 1)
        r = X[:, j] - a * X[:, c] - b
        if r[y == 0].std() <= 1.05 * sk[0]:   # relation exact up to the class-0 noise
            sel_means.append([r[y == k].mean() for k in range(6)])
    sel_means = np.array(sel_means)
    m = len(sel_means)
    se = np.array([sk[k] / np.sqrt((y == k).sum() * m) for k in range(6)])
    print(f"Device {dev}: {m} noisy cols with an exact affine clean partner (class-0 residual sd <= 1.05*sigma0)")
    print("   mean residual per class (= mean noise if relation exact):", np.round(sel_means.mean(0), 3), " SE", np.round(se, 3))
    print("   per-class median over cols:", np.round(np.median(sel_means, 0), 3))
    D = dup_diffs(X)
    rm = X[:, NOISY].mean(1)
    print("   row-mean over noisy block, per class:", np.round([rm[y == k].mean() for k in range(6)], 3),
          "(raw, includes the -12.5 offset on cols 65-135 for A)")

# ---------------- save per-column table -----------------------------------------------
tab = pd.DataFrame({"feature": np.arange(NF), "is_noisy": noisy.astype(int)})
for dev in "AB":
    c = cols[dev]
    for key in ["slope", "r2", "sd_ratio", "maxr5", "maxr0", "kurt5", "natvar", "snr"]:
        tab[f"{key}_{dev}"] = np.round(c[key], 5)
tab.to_csv(os.path.join(HERE, "noisy_columns.csv"), index=False)
print("\nsaved noisy_columns.csv  (slope = fitted s_j^2 in var_k = v0 + s_j^2 sigma_k^2; maxr5/maxr0 = max |r| with any"
      " other col within class 5/0; kurt5 = class-5 residual excess kurtosis; natvar, snr = natural var, natural/pooled noise var)")

# ---------------- figures --------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
                         "axes.labelcolor": "#191919", "xtick.color": GREY, "ytick.color": GREY})
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for dev, col in (("A", BLUE), ("B", ORANGE)):
        ax[0].plot(cols[dev]["slope"], lw=1.2, color=col, label=f"Device {dev}")
        ax[1].plot(cols[dev]["maxr5"], lw=1.0, color=col, label=f"Device {dev}")
    for a in ax:
        a.axvspan(65, 265, color="#efefef", zorder=0)
    ax[0].legend(frameon=False, loc="center right")
    ax[0].set_ylabel("ladder slope $s_j^2$")
    ax[0].set_title("Injected noise: per-column fit var_k = v0 + s^2 sigma_k^2 (shaded: cols 65-265)", loc="left")
    ax[1].set_ylabel("class-5 max |r| with any col")
    ax[1].set_xlabel("feature index")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "t2_noise_per_column.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for dev, col, mk in (("A", BLUE, "o"), ("B", ORANGE, "s")):
        ax[0].plot(range(6), SIG[dev], mk + "-", color=col, lw=2, ms=8, label=f"Device {dev}")
    ax[0].set_xticks(range(6)); ax[0].set_xticklabels(CLASSES)
    ax[0].set_ylabel("noise sigma_k (from duplicate pairs)")
    ax[0].set_title("Noise std per class", loc="left"); ax[0].legend(frameon=False)
    X, y = DEV["A"]
    z = (dup_diffs(X) / SIG["A"][y][:, None]).ravel()
    ax[1].hist(z, bins=80, density=True, color=BLUE, alpha=0.6, label="standardized duplicate diffs (A)")
    g = np.linspace(-4.5, 4.5, 400)
    ax[1].plot(g, stats.norm.pdf(g), color="#191919", lw=2, label="N(0,1)")
    tri = np.clip(1 - np.abs(g) / np.sqrt(6), 0, None) / np.sqrt(6)   # diff of 2 uniforms, unit var
    ax[1].plot(g, tri, color=ORANGE, lw=2, ls="--", label="uniform-noise alternative")
    ax[1].legend(frameon=False, fontsize=8); ax[1].set_title("Noise distribution", loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "t2_noise_model.png"), dpi=130); plt.close(fig)
    print("saved figures/t2_noise_per_column.png, figures/t2_noise_model.png")
except ImportError:
    print("matplotlib not installed: figures skipped")

print(f"[time {time.time() - T0:.1f}s]")

# =====================================================================================
print("\n" + "=" * 90 + "\nGOAL 2: drop vs denoise, LODO + leak tests\n" + "=" * 90)
OFFSET_REF = np.arange(15, 65)       # clean part of the offset block
OFFSET_BLOCK = np.arange(15, 136)    # whole offset block (incl. noisy 65-135)
# UCI-HAR families inside the noisy block (layout from the UCI features list; partly verified by the duplicates)
FAMILIES = [(65, 80), (80, 120), (120, 160), (160, 200), (200, 213), (213, 226), (226, 239), (239, 252), (252, 265), (265, 266)]


def offset_fix(X):
    """Per-row: subtract the row median of the clean offset columns 15-64 from the whole offset block 15-135."""
    X = X.copy()
    X[:, OFFSET_BLOCK] -= np.median(X[:, OFFSET_REF], 1, keepdims=True)
    return X


class Feat:
    """Feature builder: fit(Xtr) on offset-fixed TRAIN rows; transform(X) is per-row."""

    def __init__(self, kind):
        self.kind = kind

    def fit(self, X):
        k = self.kind
        Xc, Xn = X[:, CLEAN], X[:, NOISY]
        self.sh_tr = sigma_hat(X)
        self.noise_var = np.mean(self.sh_tr ** 2)              # label-free pooled noise variance
        if k in ("c1_regfill", "c2_wiener_const", "c3_wiener_row"):
            self.reg = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(Xc, Xn)
            cvp = cross_val_predict(make_pipeline(StandardScaler(), Ridge(alpha=10.0)), Xc, Xn,
                                    cv=KFold(5, shuffle=True, random_state=SEED))
            self.r = np.clip((Xn - cvp).var(0) - self.noise_var, 1e-4, None)  # natural residual var per col
            self.w = self.r / (self.r + self.noise_var)
        if k == "c4_pca_lowrank":
            self.mu = Xn.mean(0)
            self.pca = PCA(random_state=SEED).fit(Xn)
            rng = np.random.default_rng(SEED)
            sim = rng.standard_normal(Xn.shape) * self.sh_tr[:, None]   # pure-noise null with the same row sigmas
            lam_null = PCA(n_components=1).fit(sim).explained_variance_[0]
            self.r_keep = max(1, int(np.sum(self.pca.explained_variance_ > lam_null)))
            self.lam = (self.pca.explained_variance_[:5], lam_null)
        if k == "d_rescale":
            self.med = np.median(Xn, 0)
        if k == "e_aggregates":
            self.zm, self.zs = Xn.mean(0), Xn.std(0)
            Z = (Xn - self.zm) / self.zs
            self.fam_w = []
            for a, b in FAMILIES:
                idx = np.arange(a, b) - NOISY[0]
                if len(idx) == 1:
                    self.fam_w.append((idx, np.ones(1))); continue
                v = PCA(n_components=1).fit(Z[:, idx]).components_[0]
                self.fam_w.append((idx, np.sign(v + 1e-12) / len(idx)))
        if k.startswith("f_"):
            self.smax = np.quantile(self.sh_tr, 0.99)
        return self

    def transform(self, X, train=False, rng=None):
        k = self.kind
        Xc, Xn = X[:, CLEAN], X[:, NOISY]
        if k == "a_drop":
            return Xc
        if k == "b_keep":
            return X
        if k == "c1_regfill":
            return np.c_[Xc, self.reg.predict(Xc)]
        if k == "c2_wiener_const":
            P = self.reg.predict(Xc)
            return np.c_[Xc, P + self.w * (Xn - P)]
        if k == "c3_wiener_row":
            P = self.reg.predict(Xc)
            s2 = sigma_hat(X) ** 2
            W = self.r[None, :] / (self.r[None, :] + s2[:, None])
            return np.c_[Xc, P + W * (Xn - P)]
        if k == "c4_pca_lowrank":
            return np.c_[Xc, (Xn - self.mu) @ self.pca.components_[:self.r_keep].T]
        if k == "d_rescale":
            return np.c_[Xc, (Xn - self.med) / sigma_hat(X)[:, None]]
        if k == "e_aggregates":
            Z = (Xn - self.zm) / self.zs
            dup = np.stack([(X[:, i] + X[:, j]) / 2 for i, j in DUP], 1)
            fam = np.stack([Z[:, idx] @ w for idx, w in self.fam_w], 1)
            return np.c_[Xc, dup, fam]
        if k == "f_equalize_train" or k == "f_equalize_both":
            if train or k == "f_equalize_both":
                rng = rng if rng is not None else np.random.default_rng(SEED + 7)
                add = np.sqrt(np.clip(self.smax ** 2 - sigma_hat(X) ** 2, 0, None))
                X = X.copy()
                X[:, NOISY] += rng.standard_normal(Xn.shape) * add[:, None]
            return X
        if k == "g_sigma_only":
            return np.log(sigma_hat(X))[:, None]
        raise ValueError(k)


METHODS = ["a_drop", "b_keep", "c1_regfill", "c2_wiener_const", "c3_wiener_row", "c4_pca_lowrank",
           "d_rescale", "e_aggregates", "f_equalize_train", "f_equalize_both", "g_sigma_only"]
MODELS = {"LR": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)),
          "SVM": lambda: make_pipeline(StandardScaler(), SVC(C=10, gamma="scale"))}
N_L1 = 5


def derangement(rng):
    while True:
        p = rng.permutation(6)
        if np.all(p != np.arange(6)):
            return p


def leak_sets(Xte, yte, sk):
    """Raw test matrices: clean, L1 (5 wrong-class mappings, upward only), L2 (all rows to the class-5 level)."""
    out = {"clean": (Xte, None)}
    for s in range(N_L1):
        rng = np.random.default_rng(1000 + s)
        p = derangement(rng)
        tgt = sk[p[yte]]
        add = np.sqrt(np.clip(tgt ** 2 - sk[yte] ** 2, 0, None))
        X2 = Xte.copy(); X2[:, NOISY] += rng.standard_normal((len(Xte), len(NOISY))) * add[:, None]
        out[f"L1_{s}"] = (X2, add > 0)
    rng = np.random.default_rng(2000)
    add = np.sqrt(np.clip(sk.max() ** 2 - sk[yte] ** 2, 0, None))
    X2 = Xte.copy(); X2[:, NOISY] += rng.standard_normal((len(Xte), len(NOISY))) * add[:, None]
    out["L2"] = (X2, add > 0)
    return out


def run(method, model, tr, te):
    Xtr, ytr = DEV[tr]; Xte, yte = DEV[te]
    Xtr = offset_fix(Xtr)
    f = Feat(method).fit(Xtr)
    clf = MODELS[model]().fit(f.transform(Xtr, train=True, rng=np.random.default_rng(SEED + 11)), ytr)
    res = {}
    p0 = None
    for name, (Xr, changed) in leak_sets(Xte, yte, SIG[te]).items():
        pred = clf.predict(f.transform(offset_fix(Xr), rng=np.random.default_rng(SEED + 13)))
        if p0 is None:
            p0 = pred
        # (overall acc, acc on up-noised rows, clean acc on the SAME rows, fraction up-noised)
        res[name] = (np.mean(pred == yte), None if changed is None else np.mean(pred[changed] == yte[changed]),
                     None if changed is None else np.mean(p0[changed] == yte[changed]),
                     None if changed is None else changed.mean())
    extra = getattr(f, "r_keep", None), getattr(f, "lam", None)
    return method, model, tr, te, res, extra


jobs = [(m, mo, tr, te) for m in METHODS for mo in MODELS for tr, te in (("A", "B"), ("B", "A"))]
out = Parallel(n_jobs=min(8, os.cpu_count() or 1))(delayed(run)(*j) for j in jobs)
print(f"[time {time.time() - T0:.1f}s]")

R = {}
for m, mo, tr, te, res, extra in out:
    R[(m, mo, tr)] = res
    if m == "c4_pca_lowrank" and mo == "LR":
        print(f"c4 PCA ({tr}-train): top-5 eigenvalues {np.round(extra[1][0], 2)}, pure-noise null top eigenvalue "
              f"{extra[1][1]:.2f} -> kept {extra[0]} components")

print("\nAccuracy (%) per method/model. dir = train->test. clean = plain LODO. L1 = mean over 5 random wrong-class"
      " noise mappings (extra noise added only where the wrong class is noisier). L2 = every row brought to the"
      " class-5 noise level. dL = change vs clean. chg/chg0 = accuracy on the up-noised rows only, after/before"
      " the extra noise (L1: mean over the 5 mappings).")
hdr = (f"{'method':18s} {'model':4s} {'dir':4s} {'clean':>7s} {'L1':>7s} {'dL1':>7s} {'L1chg':>7s} {'chg0':>7s}"
       f" {'L2':>7s} {'dL2':>7s} {'L2chg':>7s} {'chg0':>7s}")
print(hdr)
rows = []
for m in METHODS:
    for mo in MODELS:
        for tr, te in (("A", "B"), ("B", "A")):
            r = R[(m, mo, tr)]
            c = r["clean"][0] * 100
            l1 = np.mean([r[f"L1_{s}"][0] for s in range(N_L1)]) * 100
            l1c = np.mean([r[f"L1_{s}"][1] for s in range(N_L1)]) * 100
            l1c0 = np.mean([r[f"L1_{s}"][2] for s in range(N_L1)]) * 100
            l2, l2c, l2c0 = r["L2"][0] * 100, r["L2"][1] * 100, r["L2"][2] * 100
            rows.append(dict(method=m, model=mo, dir=f"{tr}->{te}", clean=c, L1=l1, dL1=l1 - c, L1_changed=l1c,
                             L1_changed_clean=l1c0, L2=l2, dL2=l2 - c, L2_changed=l2c, L2_changed_clean=l2c0))
            print(f"{m:18s} {mo:4s} {tr}->{te} {c:7.2f} {l1:7.2f} {l1 - c:7.2f} {l1c:7.2f} {l1c0:7.2f}"
                  f" {l2:7.2f} {l2 - c:7.2f} {l2c:7.2f} {l2c0:7.2f}")
frac = np.mean([R[("a_drop", "LR", "A")][f"L1_{s}"][3] for s in range(N_L1)])
print(f"fraction of B rows up-noised under L1 (mean of 5 mappings): {frac:.3f}; under L2: {R[('a_drop', 'LR', 'A')]['L2'][3]:.3f}")
pd.DataFrame(rows).round(2).to_csv(os.path.join(HERE, "t2_method_results.csv"), index=False)
print("saved t2_method_results.csv")

# ---------------- per-sample inference cost --------------------------------------------
print("\nPer-sample inference cost (A-train, one B row at a time, offset fix + features + predict; 300 rows,"
      " after warm-up; single process):")
Xtr, ytr = DEV["A"]; Xte = DEV["B"][0]
Xtrf = offset_fix(Xtr)
rng = np.random.default_rng(SEED)
idx = rng.choice(len(Xte), 300, replace=False)
for m in METHODS:
    f = Feat(m).fit(Xtrf)
    line = f"{m:18s}"
    for mo in MODELS:
        clf = MODELS[mo]().fit(f.transform(Xtrf, train=True, rng=np.random.default_rng(1)), ytr)
        clf.predict(f.transform(offset_fix(Xte[:1])))
        ts = []
        for i in idx:
            t = time.perf_counter()
            clf.predict(f.transform(offset_fix(Xte[i:i + 1])))
            ts.append(time.perf_counter() - t)
        ts = np.array(ts) * 1e6
        line += f"  {mo}: median {np.median(ts):7.0f} us, p95 {np.percentile(ts, 95):7.0f} us"
    print(line)

print(f"\n[total time {time.time() - T0:.1f}s]")
