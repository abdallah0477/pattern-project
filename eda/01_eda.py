"""Phase 1 EDA: data quality, class balance, and device (domain) shift between Device_A and Device_B.

Run:  .venv/bin/python eda/01_eda.py
Writes figures to eda/figures/ and numeric findings to eda/results/eda_summary.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Student_Release_v2"
FIG = ROOT / "eda" / "figures"
RES = ROOT / "eda" / "results"
FIG.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)
CLASSES = ["Walk", "Upstairs", "Downstairs", "Sit", "Stand", "Lay"]

A = pd.read_csv(DATA / "Device_A" / "train_data.csv")
B = pd.read_csv(DATA / "Device_B" / "train_data.csv")
feats = [c for c in A.columns if c != "target"]
XA, yA = A[feats].to_numpy(float), A["target"].to_numpy(int)
XB, yB = B[feats].to_numpy(float), B["target"].to_numpy(int)
S = {}

# ---------- 1. data quality ----------
def quality(X, df):
    return {
        "rows": int(X.shape[0]), "features": int(X.shape[1]),
        "nan_cells": int(np.isnan(X).sum()),
        "rows_with_nan": int(np.isnan(X).any(1).sum()),
        "inf_cells": int(np.isinf(X).sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "constant_features": int((np.nanstd(X, 0) == 0).sum()),
        "global_min": float(np.nanmin(X)), "global_max": float(np.nanmax(X)),
        "frac_cells_outside_[-1,1]": float(np.mean(np.abs(np.nan_to_num(X)) > 1)),
    }
S["quality"] = {"A": quality(XA, A), "B": quality(XB, B)}
S["nan_per_feature_top"] = {
    d: pd.Series(np.isnan(X).sum(0), index=feats).sort_values(ascending=False).head(10).to_dict()
    for d, X in [("A", XA), ("B", XB)]
}

# ---------- 2. class balance ----------
S["class_counts"] = {d: pd.Series(y).value_counts().sort_index().to_dict() for d, y in [("A", yA), ("B", yB)]}
fig, ax = plt.subplots(figsize=(7, 3.5))
w = 0.4
for i, (d, y) in enumerate([("Device A", yA), ("Device B", yB)]):
    c = np.bincount(y, minlength=6)
    ax.bar(np.arange(6) + (i - .5) * w, c, w, label=d)
ax.set_xticks(range(6), CLASSES); ax.set_ylabel("samples"); ax.legend(); ax.set_title("Class distribution per device")
fig.tight_layout(); fig.savefig(FIG / "01_class_balance.png", dpi=130); plt.close(fig)

# ---------- 3. device shift per feature ----------
# Class-conditional comparison so differing class mixes do not masquerade as device shift.
rows = []
for j, f in enumerate(feats):
    a, b = XA[:, j], XB[:, j]
    mA, mB = np.nanmean(a), np.nanmean(b)
    sA, sB = np.nanstd(a), np.nanstd(b)
    ks = stats.ks_2samp(a[~np.isnan(a)], b[~np.isnan(b)]).statistic
    # per-class means -> fit B_mean = gain * A_mean + offset across the 6 classes
    ma = np.array([np.nanmean(a[yA == k]) for k in range(6)])
    mb = np.array([np.nanmean(b[yB == k]) for k in range(6)])
    gain, offset = np.polyfit(ma, mb, 1) if np.ptp(ma) > 1e-9 else (np.nan, np.nan)
    within_sd_ratio = np.nanmean([np.nanstd(b[yB == k]) / (np.nanstd(a[yA == k]) + 1e-12) for k in range(6)])
    ks_cc = np.mean([stats.ks_2samp(a[(yA == k) & ~np.isnan(a)], b[(yB == k) & ~np.isnan(b)]).statistic for k in range(6)])
    rows.append(dict(feature=f, meanA=mA, meanB=mB, sdA=sA, sdB=sB,
                     std_mean_diff=(mB - mA) / (np.sqrt((sA**2 + sB**2) / 2) + 1e-12),
                     sd_ratio=sB / (sA + 1e-12), ks=ks, ks_classcond=ks_cc,
                     gain=gain, offset=offset, within_class_sd_ratio=within_sd_ratio))
shift = pd.DataFrame(rows)
shift.to_csv(RES / "feature_device_shift.csv", index=False)
S["shift_summary"] = {
    "median_ks_classcond": float(shift.ks_classcond.median()),
    "n_features_ks_classcond>0.2": int((shift.ks_classcond > 0.2).sum()),
    "n_features_ks_classcond>0.4": int((shift.ks_classcond > 0.4).sum()),
    "gain_quantiles": shift.gain.quantile([.05, .25, .5, .75, .95]).round(3).to_dict(),
    "offset_quantiles": shift.offset.quantile([.05, .25, .5, .75, .95]).round(3).to_dict(),
    "within_class_sd_ratio_quantiles": shift.within_class_sd_ratio.quantile([.05, .25, .5, .75, .95]).round(3).to_dict(),
    "top15_shifted": shift.nlargest(15, "ks_classcond")[["feature", "ks_classcond", "gain", "offset", "within_class_sd_ratio"]].round(3).to_dict("records"),
}

fig, axs = plt.subplots(1, 3, figsize=(15, 4))
axs[0].scatter(shift.meanA, shift.meanB, s=6); lim = [-1.1, 1.1]
axs[0].plot(lim, lim, "k--", lw=.8); axs[0].set_xlabel("mean A"); axs[0].set_ylabel("mean B"); axs[0].set_title("Feature means: A vs B")
axs[1].scatter(shift.sdA, shift.sdB, s=6); axs[1].plot([0, 1], [0, 1], "k--", lw=.8)
axs[1].set_xlabel("sd A"); axs[1].set_ylabel("sd B"); axs[1].set_title("Feature std: A vs B")
axs[2].hist(shift.ks_classcond, bins=50); axs[2].set_xlabel("class-conditional KS (A vs B)"); axs[2].set_title("Per-feature shift magnitude")
fig.tight_layout(); fig.savefig(FIG / "02_device_shift_overview.png", dpi=130); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(11, 4))
axs[0].hist(shift.gain.clip(-3, 3), bins=60); axs[0].set_title("Per-feature gain  (B ≈ gain·A + offset)")
axs[1].hist(shift.offset.clip(-1, 1), bins=60); axs[1].set_title("Per-feature offset")
fig.tight_layout(); fig.savefig(FIG / "03_gain_offset.png", dpi=130); plt.close(fig)

# shift vs feature index (features are anonymised; contiguous blocks of the original layout show up here)
fig, ax = plt.subplots(figsize=(14, 3.5))
ax.plot(shift.ks_classcond.values, lw=.7); ax.set_xlabel("feature index"); ax.set_ylabel("class-cond KS")
ax.set_title("Device shift along the feature index (block structure = sensor/feature-family groups)")
fig.tight_layout(); fig.savefig(FIG / "04_shift_by_index.png", dpi=130); plt.close(fig)

# distributions of the 6 most shifted features
top = shift.nlargest(6, "ks_classcond").feature.tolist()
fig, axs = plt.subplots(2, 3, figsize=(14, 6.5))
for ax, f in zip(axs.flat, top):
    j = feats.index(f)
    ax.hist(XA[:, j][~np.isnan(XA[:, j])], bins=60, alpha=.55, density=True, label="A")
    ax.hist(XB[:, j][~np.isnan(XB[:, j])], bins=60, alpha=.55, density=True, label="B")
    ax.set_title(f"feature {f}"); ax.legend()
fig.suptitle("Most device-shifted features"); fig.tight_layout(); fig.savefig(FIG / "05_top_shifted_hist.png", dpi=130); plt.close(fig)

# ---------- 4. outliers ----------
def robust_z(X):
    med = np.nanmedian(X, 0); iqr = np.nanpercentile(X, 75, 0) - np.nanpercentile(X, 25, 0)
    return (X - med) / (iqr / 1.349 + 1e-9)
S["outliers"] = {}
for d, X in [("A", XA), ("B", XB)]:
    z = np.abs(robust_z(X))
    S["outliers"][d] = {
        "frac_cells_|rz|>5": float(np.nanmean(z > 5)),
        "frac_cells_|rz|>10": float(np.nanmean(z > 10)),
        "rows_with_any_|rz|>10": int((np.nan_to_num(z) > 10).any(1).sum()),
        "max_|rz|": float(np.nanmax(z)),
    }

# ---------- 5. redundancy ----------
C = np.corrcoef(np.nan_to_num(np.vstack([XA, XB]) - np.nanmean(np.vstack([XA, XB]), 0)), rowvar=False)
iu = np.triu_indices_from(C, 1)
S["redundancy"] = {f"pairs_|r|>{t}": int((np.abs(C[iu]) > t).sum()) for t in (0.9, 0.95, 0.99)}
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1); fig.colorbar(im)
ax.set_title("Feature correlation (A+B)"); fig.tight_layout(); fig.savefig(FIG / "06_correlation.png", dpi=110); plt.close(fig)

# ---------- 6. PCA view of device vs class ----------
from sklearn.decomposition import PCA
Xall = np.nan_to_num(np.vstack([XA, XB])); dev = np.r_[np.zeros(len(XA)), np.ones(len(XB))]; yall = np.r_[yA, yB]
P = PCA(2).fit_transform(Xall)
fig, axs = plt.subplots(1, 2, figsize=(13, 5))
for k in range(6):
    axs[0].scatter(*P[yall == k].T, s=3, label=CLASSES[k])
axs[0].legend(markerscale=4); axs[0].set_title("PCA coloured by class")
axs[1].scatter(*P[dev == 0].T, s=3, label="A", alpha=.5); axs[1].scatter(*P[dev == 1].T, s=3, label="B", alpha=.5)
axs[1].legend(markerscale=4); axs[1].set_title("PCA coloured by device")
fig.tight_layout(); fig.savefig(FIG / "07_pca.png", dpi=130); plt.close(fig)

json.dump(S, open(RES / "eda_summary.json", "w"), indent=2, default=float)
print(json.dumps(S, indent=2, default=float))
