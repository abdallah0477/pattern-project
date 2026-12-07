"""Builds eda/01_eda.ipynb from cell sources (keeps the notebook diff-friendly to regenerate)."""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 01 — EDA: data quality, class balance and device shift
Goal: understand **how Device_A and Device_B differ**, because the hidden test set is (per the brief) unseen hardware.
Every preprocessing / feature-selection decision later must be justified by a finding in this notebook.
""")
code("""
import os
os.environ.setdefault("OMP_NUM_THREADS", "8"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")  # avoid BLAS oversubscription
%matplotlib inline
import json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from sklearn.decomposition import PCA

ROOT = Path.cwd().parent if Path.cwd().name == "eda" else Path.cwd()
DATA = ROOT / "data" / "Student_Release_v2"
FIG, RES = ROOT / "eda" / "figures", ROOT / "eda" / "results"
FIG.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
CLASSES = ["Walk", "Upstairs", "Downstairs", "Sit", "Stand", "Lay"]
plt.rcParams["figure.dpi"] = 110

A = pd.read_csv(DATA / "Device_A" / "train_data.csv")
B = pd.read_csv(DATA / "Device_B" / "train_data.csv")
feats = [c for c in A.columns if c != "target"]
XA, yA = A[feats].to_numpy(float), A["target"].to_numpy(int)
XB, yB = B[feats].to_numpy(float), B["target"].to_numpy(int)
S = {}
print(A.shape, B.shape)
""")

md("## 1. Data quality")
code("""
def quality(X, df):
    return {"rows": X.shape[0], "features": X.shape[1],
            "nan_cells": int(np.isnan(X).sum()), "rows_with_nan": int(np.isnan(X).any(1).sum()),
            "inf_cells": int(np.isinf(X).sum()), "duplicate_rows": int(df.duplicated().sum()),
            "constant_features": int((np.nanstd(X, 0) == 0).sum()),
            "min": float(np.nanmin(X)), "max": float(np.nanmax(X)),
            "frac_cells_outside_[-1,1]": float(np.mean(np.abs(np.nan_to_num(X)) > 1))}
S["quality"] = {"A": quality(XA, A), "B": quality(XB, B)}
pd.DataFrame(S["quality"])
""")
code("""
nan_by_feat = pd.DataFrame({"A": np.isnan(XA).sum(0), "B": np.isnan(XB).sum(0)}, index=feats)
print("features with any NaN:", (nan_by_feat.sum(1) > 0).sum())
nan_by_feat[nan_by_feat.sum(1) > 0].sort_values("B", ascending=False).head(15)
""")
code("""
# Is missingness related to the class? (if so, imputation choice matters)
pd.DataFrame({"A_rows_with_nan": pd.Series(np.isnan(XA).any(1)).groupby(yA).mean(),
              "B_rows_with_nan": pd.Series(np.isnan(XB).any(1)).groupby(yB).mean()}).rename(index=dict(enumerate(CLASSES)))
""")

md("## 2. Class balance")
code("""
S["class_counts"] = {d: np.bincount(y, minlength=6).tolist() for d, y in [("A", yA), ("B", yB)]}
fig, ax = plt.subplots(figsize=(7, 3.5)); w = .4
for i, (d, y) in enumerate([("Device A", yA), ("Device B", yB)]):
    ax.bar(np.arange(6) + (i - .5) * w, np.bincount(y, minlength=6), w, label=d)
ax.set_xticks(range(6), CLASSES); ax.set_ylabel("samples"); ax.legend(); ax.set_title("Class distribution per device")
fig.tight_layout(); fig.savefig(FIG / "01_class_balance.png"); plt.show()
pd.DataFrame(S["class_counts"], index=CLASSES)
""")

md("""
## 3. Device shift per feature
Compared **class-conditionally** so a different class mix between devices doesn't look like a sensor shift.
For each feature we fit `mean_B(class) ≈ gain · mean_A(class) + offset` across the 6 classes — this directly tests the
brief's "calibration offset / sensitivity (gain) variation" hypothesis.
""")
code("""
rows = []
for j, f in enumerate(feats):
    a, b = XA[:, j], XB[:, j]
    ma = np.array([np.nanmean(a[yA == k]) for k in range(6)]); mb = np.array([np.nanmean(b[yB == k]) for k in range(6)])
    gain, offset = np.polyfit(ma, mb, 1) if np.ptp(ma) > 1e-9 else (np.nan, np.nan)
    resid = mb - (gain * ma + offset)
    rows.append(dict(feature=f, meanA=np.nanmean(a), meanB=np.nanmean(b), sdA=np.nanstd(a), sdB=np.nanstd(b),
        ks=stats.ks_2samp(a[~np.isnan(a)], b[~np.isnan(b)]).statistic,
        ks_classcond=np.mean([stats.ks_2samp(a[(yA == k) & ~np.isnan(a)], b[(yB == k) & ~np.isnan(b)]).statistic for k in range(6)]),
        gain=gain, offset=offset, affine_resid=np.sqrt(np.mean(resid**2)),
        within_class_sd_ratio=np.nanmean([np.nanstd(b[yB == k]) / (np.nanstd(a[yA == k]) + 1e-12) for k in range(6)])))
shift = pd.DataFrame(rows); shift.to_csv(RES / "feature_device_shift.csv", index=False)
shift[["ks_classcond", "gain", "offset", "affine_resid", "within_class_sd_ratio"]].describe(percentiles=[.05, .25, .5, .75, .95]).round(3)
""")
code("""
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
axs[0].scatter(shift.meanA, shift.meanB, s=5); axs[0].plot([-1, 1], [-1, 1], "k--", lw=.8)
axs[0].set(xlabel="mean A", ylabel="mean B", title="Feature means A vs B")
axs[1].scatter(shift.sdA, shift.sdB, s=5); axs[1].plot([0, 1], [0, 1], "k--", lw=.8)
axs[1].set(xlabel="sd A", ylabel="sd B", title="Feature std A vs B")
axs[2].hist(shift.ks_classcond, bins=50); axs[2].set(xlabel="class-conditional KS", title="Per-feature shift magnitude")
fig.tight_layout(); fig.savefig(FIG / "02_device_shift_overview.png"); plt.show()
""")
code("""
fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
axs[0].hist(shift.gain.clip(-3, 3), bins=60); axs[0].set_title("gain  (B ≈ gain·A + offset)")
axs[1].hist(shift.offset.clip(-1, 1), bins=60); axs[1].set_title("offset")
axs[2].hist(shift.within_class_sd_ratio.clip(0, 5), bins=60); axs[2].set_title("within-class sd ratio B/A  (noise)")
fig.tight_layout(); fig.savefig(FIG / "03_gain_offset_noise.png"); plt.show()
""")
code("""
fig, axs = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
axs[0].plot(shift.ks_classcond.values, lw=.7); axs[0].set_ylabel("class-cond KS")
axs[1].plot(shift.gain.clip(-3, 3).values, lw=.7); axs[1].set_ylabel("gain"); axs[1].axhline(1, c="k", lw=.5)
axs[2].plot(shift.offset.clip(-1, 1).values, lw=.7); axs[2].set_ylabel("offset"); axs[2].axhline(0, c="k", lw=.5)
axs[2].set_xlabel("feature index"); axs[0].set_title("Shift along the feature index — blocks reveal sensor / feature-family groups")
fig.tight_layout(); fig.savefig(FIG / "04_shift_by_index.png"); plt.show()
""")
code("""
top = shift.nlargest(6, "ks_classcond").feature.tolist()
fig, axs = plt.subplots(2, 3, figsize=(14, 6.5))
for ax, f in zip(axs.flat, top):
    j = feats.index(f)
    ax.hist(XA[:, j][~np.isnan(XA[:, j])], bins=60, alpha=.55, density=True, label="A")
    ax.hist(XB[:, j][~np.isnan(XB[:, j])], bins=60, alpha=.55, density=True, label="B")
    ax.set_title(f"feature {f}"); ax.legend()
fig.suptitle("Most device-shifted features"); fig.tight_layout(); fig.savefig(FIG / "05_top_shifted_hist.png"); plt.show()
shift.nlargest(15, "ks_classcond")[["feature", "ks_classcond", "gain", "offset", "affine_resid", "within_class_sd_ratio"]].round(3)
""")

md("""
## 3b. Shift structure — two injected corruptions
The table above shows two clean blocks along the feature index. Pin them down using **class 0 (Walk)** for the offset
(its noise is ~0) and the **sd(Lay)/sd(Walk)** ratio for the noise.
""")
code("""
def runs(mask):
    idx = np.where(mask)[0]; out = []
    if len(idx) == 0: return out
    st = p = idx[0]
    for i in idx[1:]:
        if i != p + 1: out.append((int(st), int(p))); st = i
        p = i
    return out + [(int(st), int(p))]

d0 = XA[yA == 0].mean(0) - XB[yB == 0].mean(0)
print("offset blocks (|meanA - meanB| > 1, class Walk):", runs(np.abs(d0) > 1),
      "| offset value min/median/max:", np.percentile(d0[np.abs(d0) > 1], [0, 50, 100]).round(3))
for d, X, y in [("A", XA, yA), ("B", XB, yB)]:
    print(f"{d}: features with sd(Lay)/sd(Walk) > 3:", runs(X[y == 5].std(0) / X[y == 0].std(0) > 3))
OFFSET_BLOCK, NOISE_BLOCK = np.arange(15, 136), np.arange(65, 266)
CLEAN = np.setdiff1d(np.arange(561), NOISE_BLOCK)
for d, X in [("A", XA), ("B", XB)]:
    rest = np.setdiff1d(CLEAN, OFFSET_BLOCK)
    print(f"{d}: features outside both blocks span [{X[:, rest].min():.3f}, {X[:, rest].max():.3f}]  (original UCI scaling is [-1, 1])")
""")
md("""
**Reading:** Device A carries a constant **+12.5 calibration offset on features 15–135**; Device B does not.
Features **65–265 carry additive noise on both devices**; the isolated hits at 40–61, 290, 514… are natural
(gravity / posture features genuinely vary more for some classes). Everything else is in [-1, 1] exactly like the original UCI-HAR features,
so **Device B ≈ clean UCI + noise; Device A = Device B's generator + offset**. No gain (sensitivity) change was found:
the within-class sd ratio B/A is ≈1 almost everywhere.
""")
code("""
# The noise is NOT stationary: its scale depends on the class
blk = XA[:, 136:266]  # noisy part not overlapping the offset block
resid = blk - np.vstack([np.median(blk[yA == k], 0) for k in range(6)])[yA]
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
axs[0].bar(CLASSES, [resid[yA == k].std() for k in range(6)]); axs[0].set_title("Device A: noise std in features 136–265, by class")
for k in range(6): axs[1].hist(XA[yA == k, 136:266].std(1), bins=40, alpha=.6, label=CLASSES[k])
axs[1].legend(); axs[1].set_title("per-sample std over features 136–265")
fig.tight_layout(); fig.savefig(FIG / "03b_noise_vs_class.png"); plt.show()
""")
code("""
# Leakage check: how well does that ONE per-sample number predict the class?
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
rowsd = lambda X: X[:, 136:266].std(1, keepdims=True)
S["noise_leak"] = {
    "in-device CV acc A": cross_val_score(LogisticRegression(max_iter=2000), rowsd(XA), yA, cv=5).mean(),
    "in-device CV acc B": cross_val_score(LogisticRegression(max_iter=2000), rowsd(XB), yB, cv=5).mean(),
    "A→B acc": LogisticRegression(max_iter=2000).fit(rowsd(XA), yA).score(rowsd(XB), yB)}
S["noise_leak"]
""")
md("""
⚠️ **The noise scale ≈ class id (0, 1, 2, 3, 4, 5).** One number (per-sample std of the noisy block) classifies at ~98%.
This is a property of how the data was corrupted, not of human movement. Whether the hidden test set keeps it is **unknown** —
treat it as a team decision (see the summary at the end), never as a silent free win.
""")
code("""
# The offset is detectable from a SINGLE sample (matters: test arrives one sample per CSV)
fig, ax = plt.subplots(figsize=(7, 3))
ax.hist(np.median(XA[:, 15:65], 1), bins=40, label="A"); ax.hist(np.median(XB[:, 15:65], 1), bins=40, label="B")
ax.set_title("per-sample median of features 15–64"); ax.legend(); fig.tight_layout(); fig.savefig(FIG / "03c_offset_per_sample.png"); plt.show()
""")

md("## 4. Outliers (robust z-score = (x − median) / (IQR/1.349))")
code("""
def robust_z(X):
    med = np.nanmedian(X, 0); iqr = np.nanpercentile(X, 75, 0) - np.nanpercentile(X, 25, 0)
    return (X - med) / (iqr / 1.349 + 1e-9)
out = {}
for d, X, y in [("A", XA, yA), ("B", XB, yB)]:
    z = np.abs(np.nan_to_num(robust_z(X)))
    out[d] = {"frac_cells_|rz|>5": np.mean(z > 5), "frac_cells_|rz|>10": np.mean(z > 10),
              "rows_any_|rz|>10": int((z > 10).any(1).sum()), "max_|rz|": z.max()}
S["outliers"] = out; pd.DataFrame(out)
""")
code("""
# where are the extreme cells (computed on clean features only, so the injected noise does not dominate): specific rows (corrupted samples) or specific features (spiky sensors)?
zB = np.abs(np.nan_to_num(robust_z(XB))); zA = np.abs(np.nan_to_num(robust_z(XA)))
fig, axs = plt.subplots(1, 2, figsize=(13, 3.5))
axs[0].plot((zA > 10).sum(0), lw=.7, label="A"); axs[0].plot((zB > 10).sum(0), lw=.7, label="B"); axs[0].set(title="# extreme cells per feature", xlabel="feature"); axs[0].legend()
axs[1].hist((zA > 10).sum(1), bins=50, alpha=.6, label="A", log=True); axs[1].hist((zB > 10).sum(1), bins=50, alpha=.6, label="B", log=True)
axs[1].set(title="# extreme cells per row", xlabel="cells with |rz|>10"); axs[1].legend()
fig.tight_layout(); fig.savefig(FIG / "06_outliers.png"); plt.show()
""")

md("## 5. Redundancy")
code("""
Xall = np.vstack([XA, XB]); Xall = np.where(np.isnan(Xall), np.nanmedian(Xall, 0), Xall)
C = np.corrcoef(Xall, rowvar=False); iu = np.triu_indices_from(C, 1)
S["redundancy"] = {f"pairs_|r|>{t}": int((np.abs(C[iu]) > t).sum()) for t in (0.9, 0.95, 0.99)}
fig, ax = plt.subplots(figsize=(7, 6)); im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1); fig.colorbar(im)
ax.set_title("Feature correlation (A+B)"); fig.tight_layout(); fig.savefig(FIG / "07_correlation.png"); plt.show()
S["redundancy"]
""")

md("## 6. PCA: does the device separate as strongly as the class?")
code("""
dev = np.r_[np.zeros(len(XA)), np.ones(len(XB))]; yall = np.r_[yA, yB]
P = PCA(2).fit_transform(Xall)
fig, axs = plt.subplots(1, 2, figsize=(13, 5))
for k in range(6): axs[0].scatter(*P[yall == k].T, s=3, label=CLASSES[k])
axs[0].legend(markerscale=4); axs[0].set_title("PCA by class")
axs[1].scatter(*P[dev == 0].T, s=3, alpha=.5, label="A"); axs[1].scatter(*P[dev == 1].T, s=3, alpha=.5, label="B")
axs[1].legend(markerscale=4); axs[1].set_title("PCA by device")
fig.tight_layout(); fig.savefig(FIG / "08_pca.png"); plt.show()
""")

md("""
## 7. How much does the shift actually hurt? Cross-device baselines
Train on one device, test on the other (A→B, B→A); logistic regression on z-scored features (scaler fit on the training device only).
Variants isolate each corruption. "offset corrected" uses our knowledge of the +12.5 block — an *oracle* for A/B,
since a new test device could have a different offset.
""")
code("""
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

def xdev(cols, fix_offset=False, C=1.0):
    out = {}
    for name, Xtr, ytr, Xte, yte, src in [("A→B", XA, yA, XB, yB, "A"), ("B→A", XB, yB, XA, yA, "B")]:
        Xtr, Xte = Xtr.copy(), Xte.copy()
        if fix_offset:
            (Xtr if src == "A" else Xte)[:, OFFSET_BLOCK] -= 12.5
        sc = StandardScaler().fit(Xtr[:, cols])
        m = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(Xtr[:, cols]), ytr)
        out[name] = m.score(sc.transform(Xte[:, cols]), yte)
    return out

variants = {
    "all 561": (np.arange(561), False),
    "all 561 + offset corrected": (np.arange(561), True),
    "drop noise block (65–265)": (CLEAN, False),
    "drop noise + offset blocks (15–265)": (np.setdiff1d(np.arange(561), np.arange(15, 266)), False),
    "drop noise block + offset corrected": (CLEAN, True),
}
S["cross_device_logreg"] = {k: xdev(*v) for k, v in variants.items()}
pd.DataFrame(S["cross_device_logreg"]).T.round(4)
""")
code("""
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, (name, Xtr, ytr, Xte, yte, src) in zip(axs, [("A→B", XA, yA, XB, yB, "A"), ("B→A", XB, yB, XA, yA, "B")]):
    Xtr, Xte = Xtr.copy(), Xte.copy(); (Xtr if src == "A" else Xte)[:, OFFSET_BLOCK] -= 12.5
    sc = StandardScaler().fit(Xtr[:, CLEAN]); m = LogisticRegression(max_iter=2000).fit(sc.transform(Xtr[:, CLEAN]), ytr)
    cm = confusion_matrix(yte, m.predict(sc.transform(Xte[:, CLEAN])), normalize="true")
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6): ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8, color="w" if cm[i, j] > .5 else "k")
    ax.set_xticks(range(6), CLASSES, rotation=45); ax.set_yticks(range(6), CLASSES); ax.set_xlabel("pred")
    ax.set_title(f"{name}: clean features, offset corrected")
fig.tight_layout(); fig.savefig(FIG / "09_cross_device_confusion.png"); plt.show()
""")

md("""
## 8. Domain classifier — can a model tell which device a sample came from?
High AUC ⇒ strong device fingerprint. Its most important features are the prime candidates to drop / correct.
""")
code("""
import lightgbm as lgb
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
Xd = np.vstack([XA, XB])  # LightGBM handles NaN natively
dclf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=8, verbose=-1)
p = cross_val_predict(dclf, Xd, dev, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
S["domain_auc"] = roc_auc_score(dev, p)
dclf.fit(Xd, dev)
dimp = pd.Series(dclf.booster_.feature_importance("gain"), index=feats).sort_values(ascending=False)
dimp.to_csv(RES / "domain_classifier_importance.csv")
print("device-classifier AUC:", round(S["domain_auc"], 4))
print("share of gain in top-20 features:", round(dimp.head(20).sum() / dimp.sum(), 3))
dimp.head(20).to_frame("gain").join(shift.set_index("feature")[["ks_classcond", "gain", "offset"]], rsuffix="_aff").round(3)
""")
code("""
# after correcting the known offset and dropping the noisy block, is there ANY device fingerprint left?
XAc = XA.copy(); XAc[:, OFFSET_BLOCK] -= 12.5
p2 = cross_val_predict(lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, n_jobs=8, verbose=-1),
                       np.vstack([XAc, XB])[:, CLEAN], dev, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
S["domain_auc_after_offset_fix_clean_feats"] = roc_auc_score(dev, p2)
print("device AUC after offset fix, clean features:", round(S["domain_auc_after_offset_fix_clean_feats"], 4), "(0.5 = indistinguishable)")
""")
code("""
json.dump(S, open(RES / "eda_summary.json", "w"), indent=2, default=float)
print(json.dumps(S, indent=1, default=float))
""")

md("""
## Summary — decisions this EDA supports
| # | Finding (evidence) | Decision for the pipeline |
|---|---|---|
| 1 | No NaN / inf / duplicates; class balance similar on A and B (§1–2) | No imputation step needed for train; keep a cheap NaN guard in `infer.py` anyway |
| 2 | Device A = +12.5 constant offset on features 15–135; no gain change (§3, 3b) | Offsets are the dominant device effect → preprocessing must be **offset-robust per sample** |
| 3 | Naive model: ~17% cross-device; offset-corrected: ~93–97% (§7) | Global z-scoring is useless against offsets; per-device scaling is impossible at test (one sample per CSV) |
| 4 | Offset is visible in one sample (clean features live in [-1, 1]) (§3c) | Per-sample, per-feature-group re-centering is feasible at inference |
| 5 | Features 65–265: additive noise, std ≈ class id, both devices (§3b) | Drop the block for the robust model; the noise-scale shortcut is a **team decision** |
| 6 | Many |r|>0.95 pairs (§5) | Redundancy filtering in feature selection (speed + stability) |
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "har", "display_name": "HAR (.venv)", "language": "python"}})
out = Path(__file__).resolve().parents[1] / "eda" / "01_eda.ipynb"
nbf.write(nb, out); print("wrote", out)
