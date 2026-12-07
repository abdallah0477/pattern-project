"""Builds eda/02_feature_selection.ipynb."""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 02 — Feature selection under device shift
**Selection criterion = leave-one-device-out (LODO) accuracy**: select on one device, evaluate on the other, average A→B and B→A.
In-device CV is reported only for contrast — it rewards features that don't transfer.
Selection is always *fit on the training device only* (no peeking at the target device).

Starting point from 01_eda: the noisy block 65–265 is excluded (360 clean features), and Device A's +12.5 offset on 15–135 is corrected
(the generic, per-sample version of that correction belongs to the preprocessing module).
""")
code("""
import os
os.environ.setdefault("OMP_NUM_THREADS", "8"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
%matplotlib inline
import json, time
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.metrics import confusion_matrix
import lightgbm as lgb

ROOT = Path.cwd().parent if Path.cwd().name == "eda" else Path.cwd()
DATA = ROOT / "data" / "Student_Release_v2"; FIG = ROOT / "eda" / "figures"; RES = ROOT / "eda" / "results"
CLASSES = ["Walk", "Upstairs", "Downstairs", "Sit", "Stand", "Lay"]
plt.rcParams["figure.dpi"] = 110

A = pd.read_csv(DATA / "Device_A" / "train_data.csv"); B = pd.read_csv(DATA / "Device_B" / "train_data.csv")
feats = [str(i) for i in range(561)]
XA, yA = A[feats].to_numpy(float, copy=True), A["target"].to_numpy(int)
XB, yB = B[feats].to_numpy(float, copy=True), B["target"].to_numpy(int)
OFFSET_BLOCK, NOISE_BLOCK = np.arange(15, 136), np.arange(65, 266)
XA[:, OFFSET_BLOCK] -= 12.5
CLEAN = np.setdiff1d(np.arange(561), NOISE_BLOCK)
XA, XB = XA[:, CLEAN], XB[:, CLEAN]          # columns now index into CLEAN
names = np.array(feats)[CLEAN]
SPLITS = [("A→B", XA, yA, XB, yB), ("B→A", XB, yB, XA, yA)]
print(XA.shape, XB.shape)
""")

md("## 1. Filter scores per feature (computed per device, then compared)")
code("""
def scores(X, y):
    F, _ = f_classif(X, y)
    MI = mutual_info_classif(X, y, random_state=0)
    return F, MI
FA, MIA = scores(XA, yA); FB, MIB = scores(XB, yB)
ks = np.array([np.mean([stats.ks_2samp(XA[yA == k, j], XB[yB == k, j]).statistic for k in range(6)]) for j in range(XA.shape[1])])
tab = pd.DataFrame({"feature": names, "F_A": FA, "F_B": FB, "MI_A": MIA, "MI_B": MIB, "ks_classcond_AB": ks})
tab["MI_mean"] = (tab.MI_A + tab.MI_B) / 2
print("rank agreement of MI between devices (Spearman):", round(stats.spearmanr(MIA, MIB).statistic, 3))
print("class-conditional KS A vs B after correction: median", round(np.median(ks), 3), " max", round(ks.max(), 3))
tab.sort_values("MI_mean", ascending=False).head(15).round(3)
""")
code("""
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
axs[0].scatter(MIA, MIB, s=6); axs[0].plot([0, 1.8], [0, 1.8], "k--", lw=.7); axs[0].set(xlabel="MI on A", ylabel="MI on B", title="Feature relevance is device-stable")
axs[1].scatter(tab.MI_mean, tab.ks_classcond_AB, s=6); axs[1].set(xlabel="mean MI (relevance)", ylabel="class-cond KS A vs B (instability)", title="Relevance vs residual device shift")
fig.tight_layout(); fig.savefig(FIG / "fs_01_relevance_stability.png"); plt.show()
""")

md("""
## 2. Redundancy filter
Greedy: walk features by decreasing relevance (MI on the training device), drop any feature with |r| > τ to one already kept.
""")
code("""
def redundancy_filter(X, relevance, tau):
    C = np.abs(np.corrcoef(X, rowvar=False)); kept = []
    for j in np.argsort(-relevance):
        if all(C[j, k] <= tau for k in kept): kept.append(j)
    return np.array(kept)  # ordered by relevance
for tau in (0.99, 0.95, 0.9, 0.8):
    print(f"tau={tau}: keep {len(redundancy_filter(XA, MIA, tau))} of {XA.shape[1]}")
""")

md("## 3. Selection methods, evaluated by LODO accuracy vs number of features")
code("""
def lr_model(): return LogisticRegression(C=1.0, max_iter=2000)
def lgb_model(): return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, n_jobs=8, verbose=-1)

def rank_features(method, X, y):
    if method == "MI":
        return np.argsort(-mutual_info_classif(X, y, random_state=0))
    if method == "ANOVA-F":
        return np.argsort(-f_classif(X, y)[0])
    if method == "MI + redundancy(0.9)":
        mi = mutual_info_classif(X, y, random_state=0); kept = redundancy_filter(X, mi, 0.9)
        rest = np.setdiff1d(np.argsort(-mi), kept, assume_unique=True)
        return np.r_[kept, [r for r in np.argsort(-mi) if r not in set(kept)]]
    if method == "L1-logreg":
        Xs = StandardScaler().fit_transform(X)
        m = LogisticRegression(penalty="l1", solver="saga", C=0.05, max_iter=3000).fit(Xs, y)
        return np.argsort(-np.abs(m.coef_).max(0))
    if method == "LightGBM gain":
        m = lgb_model().fit(X, y); return np.argsort(-m.booster_.feature_importance("gain"))
    raise ValueError(method)

def lodo(model_fn, k, method, cache):
    accs = []
    for name, Xtr, ytr, Xte, yte in SPLITS:
        key = (method, name)
        if key not in cache: cache[key] = rank_features(method, Xtr, ytr)
        cols = cache[key][:k]
        sc = StandardScaler().fit(Xtr[:, cols])
        m = model_fn().fit(sc.transform(Xtr[:, cols]), ytr)
        accs.append(m.score(sc.transform(Xte[:, cols]), yte))
    return np.mean(accs)

KS_ = [10, 20, 30, 50, 75, 100, 150, 200, 360]
METHODS = ["ANOVA-F", "MI", "MI + redundancy(0.9)", "L1-logreg", "LightGBM gain"]
cache, curves = {}, {}
t0 = time.time()
for meth in METHODS:
    curves[meth] = [lodo(lr_model, k, meth, cache) for k in KS_]
    print(f"{meth:22s}", np.round(curves[meth], 4), f"({time.time() - t0:.0f}s)")
""")
code("""
fig, ax = plt.subplots(figsize=(8, 4.5))
for meth, c in curves.items(): ax.plot(KS_, c, marker="o", label=meth)
ax.set_xscale("log"); ax.set_xticks(KS_, KS_); ax.set(xlabel="# features", ylabel="LODO accuracy (mean A→B, B→A)", title="Logistic regression: accuracy vs # selected features")
ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(FIG / "fs_02_lodo_curves_lr.png"); plt.show()
pd.DataFrame(curves, index=KS_).round(4)
""")

md("## 4. Same curves with a non-linear model (LightGBM) for the two best rankers")
code("""
best2 = sorted(curves, key=lambda m: -max(curves[m]))[:2]
curves_gbm = {}
for meth in best2:
    curves_gbm[meth] = [lodo(lgb_model, k, meth, cache) for k in KS_]
    print(f"{meth:22s}", np.round(curves_gbm[meth], 4))
pd.DataFrame(curves_gbm, index=KS_).round(4)
""")

md("## 5. In-device CV vs LODO — does in-device CV mislead?")
code("""
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
meth = max(curves, key=lambda m: max(curves[m]))
rows = []
for k in (20, 50, 100, 360):
    cols = cache[(meth, "A→B")][:k]
    cv = cross_val_score(make_pipeline(StandardScaler(), lr_model()), XA[:, cols], yA, cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()
    rows.append({"k": k, "in-device CV (A)": cv, "LODO": lodo(lr_model, k, meth, cache)})
pd.DataFrame(rows).set_index("k").round(4)
""")

md("## 6. Stability of the selected set across devices")
code("""
for meth in METHODS:
    for k in (20, 50, 100):
        a, b = set(cache[(meth, "A→B")][:k]), set(cache[(meth, "B→A")][:k])
        print(f"{meth:22s} k={k:3d}  Jaccard(A-selected, B-selected) = {len(a & b) / len(a | b):.2f}")
""")

md("## 7. Error analysis of the chosen subset + per-sample latency")
code("""
meth = max(curves, key=lambda m: max(curves[m]))
k_best = KS_[int(np.argmax(curves[meth]))]
# smallest k within 0.3 pp of the best: cheaper inference at ~no accuracy cost
k_small = min(k for k, a in zip(KS_, curves[meth]) if a >= max(curves[meth]) - 0.003)
print(f"best ranker: {meth}; best k={k_best} ({max(curves[meth]):.4f}); smallest near-best k={k_small}")
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, (name, Xtr, ytr, Xte, yte) in zip(axs, SPLITS):
    cols = cache[(meth, name)][:k_small]; sc = StandardScaler().fit(Xtr[:, cols]); m = lr_model().fit(sc.transform(Xtr[:, cols]), ytr)
    cm = confusion_matrix(yte, m.predict(sc.transform(Xte[:, cols])), normalize="true")
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6): ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8, color="w" if cm[i, j] > .5 else "k")
    ax.set_xticks(range(6), CLASSES, rotation=45); ax.set_yticks(range(6), CLASSES); ax.set_title(f"{name}, {meth}, k={k_small}")
fig.tight_layout(); fig.savefig(FIG / "fs_03_confusion_selected.png"); plt.show()

# single-sample latency (the leaderboard times one sample at a time)
x1 = XB[:1]
for k in (k_small, 360):
    cols = cache[(meth, "A→B")][:k]; sc = StandardScaler().fit(XA[:, cols])
    for label, fn in [("logreg", lr_model), ("lightgbm", lgb_model)]:
        m = fn().fit(sc.transform(XA[:, cols]), yA); t = time.perf_counter()
        for _ in range(200): m.predict(sc.transform(x1[:, cols]))
        print(f"k={k:3d} {label:9s} {(time.perf_counter() - t) / 200 * 1e3:.3f} ms / sample")
""")
code("""
sel = {"ranker": meth, "k_small": int(k_small), "k_best": int(k_best),
       "features_selected_on_A_plus_B": None, "lodo_curves_lr": {m: dict(zip(map(str, KS_), map(float, c))) for m, c in curves.items()},
       "lodo_curves_lgbm": {m: dict(zip(map(str, KS_), map(float, c))) for m, c in curves_gbm.items()}}
# final list: rank on both devices pooled (for the production model), original feature ids
pooled = rank_features(meth, np.vstack([XA, XB]), np.r_[yA, yB])
sel["features_selected_on_A_plus_B"] = names[pooled[:k_small]].astype(int).tolist()
json.dump(sel, open(RES / "feature_selection.json", "w"), indent=2)
tab.to_csv(RES / "feature_scores.csv", index=False)
print(json.dumps({k: v for k, v in sel.items() if "curves" not in k}, indent=1))
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "har", "display_name": "HAR (.venv)", "language": "python"}})
out = Path(__file__).resolve().parents[1] / "eda" / "02_feature_selection.ipynb"
nbf.write(nb, out); print("wrote", out)
