#!/usr/bin/env python3
"""T1 Step 1 analysis: verify the device-shift facts on the local Device A / Device B data.

Reproducible (fixed seeds). Run from anywhere:
    python3 research/t1_analysis.py
Outputs:
    stdout                          -> all numbers (copied into research/t1_findings.md)
    research/feature_blocks.csv     -> correlation-cluster id per feature (check 1b)
    research/figures/*.png          -> figures (check 1g), only if matplotlib is installed

Key constraint respected everywhere: every preprocessing step is either per-row
(uses only that row's own values) or fitted on training data only.
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
T0 = time.time()
SEED = 0
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "research")
FIG = os.path.join(RES, "figures")
PATH_A = os.path.join(ROOT, "data/Student_Release_v2/Device_A/train_data.csv")
PATH_B = os.path.join(ROOT, "data/Student_Release_v2/Device_B/train_data.csv")
CLASSES = ["walking", "upstairs", "downstairs", "sitting", "standing", "laying"]
BLK = np.arange(15, 136)  # features 15..135 inclusive (121 columns)
REST = np.setdiff1d(np.arange(561), BLK)
N_JOBS = -1

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False

C_A, C_B = "#257de0", "#f47230"  # categorical slots 1, 2


def hdr(s):
    print("\n" + "=" * 78 + f"\n{s}   [t={time.time() - T0:.0f}s]\n" + "=" * 78, flush=True)


def load(p):
    df = pd.read_csv(p)
    X = df[[str(i) for i in range(561)]].to_numpy(float)
    y = df["target"].to_numpy(int)
    return X, y


# ---------------- per-row preprocessing (no cross-row statistics) ----------------
def center(X):
    Z = X.copy()
    Z[:, BLK] = X[:, BLK] - np.median(X[:, BLK], axis=1, keepdims=True)
    return Z


def standardize_iqr(X):
    Z = X.copy()
    b = X[:, BLK]
    q75, q50, q25 = np.percentile(b, [75, 50, 25], axis=1)
    Z[:, BLK] = (b - q50[:, None]) / (q75 - q25 + 1e-12)[:, None]
    return Z


def standardize_std(X):
    Z = X.copy()
    b = X[:, BLK]
    Z[:, BLK] = (b - np.median(b, axis=1, keepdims=True)) / (b.std(axis=1, keepdims=True) + 1e-12)
    return Z


def drop(X):
    return X[:, REST]


PRE = {"raw": lambda X: X, "centered": center, "dropped": drop}


def lr_pipe(C=1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def hgb():
    # early stopping on an internal 10% split keeps the (many) permutation-null fits cheap
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, early_stopping=True,
                                          validation_fraction=0.1, n_iter_no_change=10, random_state=SEED)


def cv_auc(model_fn, X, d, seed=SEED):
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    p = cross_val_predict(model_fn(), X, d, cv=skf, method="predict_proba")[:, 1]
    return roc_auc_score(d, p)


def main():
    rng_master = np.random.default_rng(SEED)
    XA, yA = load(PATH_A)
    XB, yB = load(PATH_B)
    print(f"A: {XA.shape}, B: {XB.shape}; class counts A={np.bincount(yA).tolist()} B={np.bincount(yB).tolist()}")
    print(f"matplotlib available: {HAVE_MPL}")
    X = np.vstack([XA, XB])
    y = np.concatenate([yA, yB])
    d = np.r_[np.zeros(len(XA), int), np.ones(len(XB), int)]

    # ------------------------------------------------------------------ 1a
    hdr("1a. Adversarial validation: predict device (A=0, B=1), 5-fold ROC-AUC")
    auc_res = {}
    for name, f in PRE.items():
        Xp = f(X)
        a_lr = cv_auc(lr_pipe, Xp, d)
        a_hgb = cv_auc(hgb, Xp, d)
        auc_res[name] = (a_lr, a_hgb)
        print(f"  {name:9s}  LR AUC={a_lr:.4f}   HGB AUC={a_hgb:.4f}", flush=True)

    # Also: device classifier using only the block (after centering) and only the rest
    Xc = center(X)
    print(f"  block-only centered      LR AUC={cv_auc(lr_pipe, Xc[:, BLK], d):.4f}")
    print(f"  rest-only (440 features) LR AUC={cv_auc(lr_pipe, X[:, REST], d):.4f}")

    hdr("1a. Label-permutation null (device labels shuffled)")
    n_perm_lr, n_perm_hgb = 20, 10
    for name, f in PRE.items():
        Xp = f(X)
        seeds = rng_master.integers(0, 2**31 - 1, n_perm_lr)
        null = Parallel(n_jobs=N_JOBS)(
            delayed(cv_auc)(lr_pipe, Xp, np.random.default_rng(s).permutation(d), int(s % 1000)) for s in seeds)
        null = np.array(null)
        p = (1 + np.sum(null >= auc_res[name][0])) / (1 + len(null))
        print(f"  {name:9s}  LR null AUC: mean={null.mean():.4f} sd={null.std():.4f} max={null.max():.4f} "
              f"(n={n_perm_lr}); observed={auc_res[name][0]:.4f}; perm p<={p:.3f}", flush=True)
        seeds = rng_master.integers(0, 2**31 - 1, n_perm_hgb)
        null = np.array([cv_auc(hgb, Xp, np.random.default_rng(s).permutation(d), int(s % 1000)) for s in seeds])
        p = (1 + np.sum(null >= auc_res[name][1])) / (1 + len(null))
        print(f"  {name:9s}  HGB null AUC: mean={null.mean():.4f} sd={null.std():.4f} max={null.max():.4f} "
              f"(n={n_perm_hgb}); observed={auc_res[name][1]:.4f}; perm p<={p:.3f}", flush=True)

    # ------------------------------------------------------------------ 1b
    hdr("1b. Hidden shifts after centering")
    XAc, XBc = center(XA), center(XB)
    pooled = np.sqrt((XAc.var(0, ddof=1) + XBc.var(0, ddof=1)) / 2) + 1e-12
    smd = (XAc.mean(0) - XBc.mean(0)) / pooled
    smd_raw = (XA.mean(0) - XB.mean(0)) / (np.sqrt((XA.var(0, ddof=1) + XB.var(0, ddof=1)) / 2) + 1e-12)
    smd_cls = np.zeros((6, 561))
    for c in range(6):
        a, b = XAc[yA == c], XBc[yB == c]
        ps = np.sqrt((a.var(0, ddof=1) + b.var(0, ddof=1)) / 2) + 1e-12
        smd_cls[c] = (a.mean(0) - b.mean(0)) / ps
    max_cls = np.abs(smd_cls).max(0)
    print(f"  raw |SMD|: block median={np.median(np.abs(smd_raw[BLK])):.3f}, rest median={np.median(np.abs(smd_raw[REST])):.3f}")
    for lab, v in [("centered |SMD| (all classes)", np.abs(smd)), ("centered max-over-classes |SMD|", max_cls)]:
        print(f"  {lab}: median={np.median(v):.3f}, 95th pct={np.percentile(v, 95):.3f}, max={v.max():.3f}; "
              f"#features >0.2: {(v > 0.2).sum()}, >0.5: {(v > 0.5).sum()}, >0.8: {(v > 0.8).sum()}")
    print(f"    in block: median={np.median(np.abs(smd[BLK])):.3f} max={np.abs(smd[BLK]).max():.3f}; "
          f"rest: median={np.median(np.abs(smd[REST])):.3f} max={np.abs(smd[REST]).max():.3f}")
    top = np.argsort(-np.abs(smd))[:15]
    print("  top-15 features by centered |SMD|: " + ", ".join(f"{j}({smd[j]:+.2f})" for j in top))
    topc = np.argsort(-max_cls)[:15]
    print("  top-15 by max class-conditional |SMD|: " + ", ".join(
        f"{j}({max_cls[j]:.2f},{CLASSES[np.abs(smd_cls[:, j]).argmax()]})" for j in topc))
    # rough null for SMD: pseudo-split of A into two halves, same sizes
    perm = np.random.default_rng(SEED).permutation(len(XAc))
    h1, h2 = XAc[perm[:1802]], XAc[perm[1802:]]
    smd_null = (h1.mean(0) - h2.mean(0)) / (np.sqrt((h1.var(0, ddof=1) + h2.var(0, ddof=1)) / 2) + 1e-12)
    print(f"  reference (A split in two random halves) |SMD|: median={np.median(np.abs(smd_null)):.3f}, "
          f"max={np.abs(smd_null).max():.3f}")

    # Device classifier importance (centered data)
    lr = lr_pipe().fit(Xc, d)
    coef = lr[-1].coef_[0]
    topk = np.argsort(-np.abs(coef))[:15]
    print("  top-15 LR |coef| (standardized, centered): " + ", ".join(f"{j}({coef[j]:+.2f})" for j in topk))
    in_blk = np.isin(np.argsort(-np.abs(coef))[:50], BLK).sum()
    print(f"  of the top-50 LR |coef| features, {in_blk} are in block 15-135 (block is {len(BLK)/561:.1%} of features)")
    # HGB permutation importance on one held-out fold
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    tr, te = next(skf.split(Xc, d))
    hg = hgb().fit(Xc[tr], d[tr])
    base_auc = roc_auc_score(d[te], hg.predict_proba(Xc[te])[:, 1])
    pi = permutation_importance(hg, Xc[te], d[te], scoring="roc_auc", n_repeats=3, random_state=SEED, n_jobs=N_JOBS)
    imp = pi.importances_mean
    topi = np.argsort(-imp)[:15]
    print(f"  HGB (one fold) AUC={base_auc:.4f}; top-15 permutation importance (AUC drop): " +
          ", ".join(f"{j}({imp[j]:.4f})" for j in topi))
    print(f"  #features with HGB AUC drop > 0.001: {(imp > 0.001).sum()}, >0.005: {(imp > 0.005).sum()}")
    # univariate device AUC per feature (centered)
    uni = np.array([roc_auc_score(d, Xc[:, j]) for j in range(561)])
    uni = np.maximum(uni, 1 - uni)
    print(f"  univariate device AUC (centered): median={np.median(uni):.3f}, max={uni.max():.3f} (feature {uni.argmax()}); "
          f"#>0.6: {(uni > 0.6).sum()}, #>0.7: {(uni > 0.7).sum()}")

    # Correlation clustering (within-device correlation averaged, so device offset does not create correlation)
    def corr(M):
        s = M.std(0)
        s[s == 0] = 1
        Z = (M - M.mean(0)) / s
        return Z.T @ Z / len(M)
    R = np.abs((corr(XAc) + corr(XBc)) / 2)
    np.fill_diagonal(R, 1)
    D = np.clip(1 - R, 0, None)
    Lk = linkage(squareform(D, checks=False), method="average")
    for thr in [0.3, 0.5]:
        cl = fcluster(Lk, t=thr, criterion="distance")
        sizes = np.bincount(cl)[1:]
        nb = len(np.unique(cl[BLK]))
        print(f"  hierarchical (average, 1-|r|) cut at {thr} (|r|>={1-thr:.1f}): {len(sizes)} clusters, "
              f"{(sizes >= 5).sum()} with >=5 features, largest={sizes.max()}; block 15-135 spans {nb} clusters; "
              f"block clusters also used outside block: {np.isin(np.unique(cl[BLK]), np.unique(cl[REST])).sum()}")
    clus = fcluster(Lk, t=0.5, criterion="distance")
    pd.DataFrame({"feature": np.arange(561), "block_id": clus}).to_csv(os.path.join(RES, "feature_blocks.csv"), index=False)
    print("  saved research/feature_blocks.csv (cut at 1-|r|=0.5)")
    # Contiguous structure: mean |r| between neighbours, and inside vs across block boundary
    print(f"  mean |r| inside block 15-135 = {R[np.ix_(BLK, BLK)][np.triu_indices(len(BLK), 1)].mean():.3f}; "
          f"between block and rest = {R[np.ix_(BLK, REST)].mean():.3f}; inside rest = "
          f"{R[np.ix_(REST, REST)][np.triu_indices(len(REST), 1)].mean():.3f}")
    # contiguous segments of the shift signature (raw mean difference)
    md = XB.mean(0) - XA.mean(0)
    shifted = np.abs(smd_raw) > 1.0
    runs, start = [], None
    for j in range(562):
        if j < 561 and shifted[j] and start is None:
            start = j
        elif (j == 561 or not shifted[j]) and start is not None:
            runs.append((start, j - 1)); start = None
    print(f"  contiguous runs of raw |SMD|>1: {runs}")

    # ------------------------------------------------------------------ 1c
    hdr("1c. Offset vs gain: B_q ~ a * A_q + b on class-matched quantiles (raw data)")
    qs = np.linspace(0.05, 0.95, 19)
    a_all, b_all, r2_all = np.zeros(561), np.zeros(561), np.zeros(561)
    QA = np.stack([np.quantile(XA[yA == c], qs, axis=0) for c in range(6)])  # (6,19,561)
    QB = np.stack([np.quantile(XB[yB == c], qs, axis=0) for c in range(6)])
    stdA = XA.std(0) + 1e-12
    for j in range(561):
        xa, xb = QA[:, :, j].ravel(), QB[:, :, j].ravel()
        A_ = np.c_[xa, np.ones_like(xa)]
        (aa, bb), *_ = np.linalg.lstsq(A_, xb, rcond=None)
        pred = A_ @ [aa, bb]
        ss = ((xb - xb.mean()) ** 2).sum()
        a_all[j], b_all[j] = aa, bb
        r2_all[j] = 1 - ((xb - pred) ** 2).sum() / ss if ss > 0 else np.nan
    b_std = b_all / stdA
    for lab, idx in [("block 15-135", BLK), ("rest", REST)]:
        aa, bb, bs, rr = a_all[idx], b_all[idx], b_std[idx], r2_all[idx]
        print(f"  {lab:12s} a: median={np.median(aa):.3f} IQR=[{np.percentile(aa,25):.3f},{np.percentile(aa,75):.3f}] "
              f"min={aa.min():.3f} max={aa.max():.3f}; frac |a-1|<0.05={np.mean(np.abs(aa-1)<0.05):.2f}, "
              f"<0.10={np.mean(np.abs(aa-1)<0.10):.2f}, <0.20={np.mean(np.abs(aa-1)<0.20):.2f}")
        print(f"  {lab:12s} b: median={np.median(bb):.3f} IQR=[{np.percentile(bb,25):.3f},{np.percentile(bb,75):.3f}] "
              f"min={bb.min():.3f} max={bb.max():.3f}; b/std_A median={np.median(bs):.3f} "
              f"(|b/std|>0.2: {np.mean(np.abs(bs)>0.2):.2f}); fit R^2 median={np.nanmedian(rr):.4f}")
    # Gain test with a fixed a=1 (pure offset) model: how much worse is the fit?
    res1 = np.array([np.mean((QB[:, :, j].ravel() - QA[:, :, j].ravel() - (QB[:, :, j] - QA[:, :, j]).mean()) ** 2)
                     for j in BLK])
    resab = np.array([np.mean((QB[:, :, j].ravel() - a_all[j] * QA[:, :, j].ravel() - b_all[j]) ** 2) for j in BLK])
    print(f"  block: RMSE pure-offset model / RMSE affine model, median over columns = "
          f"{np.median(np.sqrt(res1) / (np.sqrt(resab) + 1e-12)):.3f} (1.0 = gain adds nothing)")
    print(f"  block: RMSE of pure-offset fit in std units, median = {np.median(np.sqrt(res1) / stdA[BLK]):.4f}")
    # Within-A reference: same procedure on A split in halves (what sampling noise alone gives)
    rs = np.random.default_rng(SEED)
    ia = rs.permutation(len(XA)); h1, h2 = ia[:1802], ia[1802:]
    a_ref = np.zeros(561)
    for j in range(561):
        xa = np.concatenate([np.quantile(XA[h1][yA[h1] == c, j], qs) for c in range(6)])
        xb = np.concatenate([np.quantile(XA[h2][yA[h2] == c, j], qs) for c in range(6)])
        a_ref[j] = np.polyfit(xa, xb, 1)[0]
    print(f"  reference A-half vs A-half: a median={np.median(a_ref):.3f}, IQR=[{np.percentile(a_ref,25):.3f},"
          f"{np.percentile(a_ref,75):.3f}], frac |a-1|<0.10={np.mean(np.abs(a_ref-1)<0.10):.2f}")

    # ------------------------------------------------------------------ 1d
    hdr("1d. Uniformity of the offset in block 15-135")
    off = md[BLK]
    print(f"  mean_B - mean_A over the block: mean={off.mean():.4f}, sd={off.std():.4f}, min={off.min():.4f} "
          f"(feat {BLK[off.argmin()]}), max={off.max():.4f} (feat {BLK[off.argmax()]}), range={np.ptp(off):.4f}")
    print(f"  neighbours: 14 -> {md[14]:+.4f}, 136 -> {md[136]:+.4f};  rest |mean diff| max = {np.abs(md[REST]).max():.4f}")
    off_c = np.array([XB[yB == c][:, BLK].mean(0) - XA[yA == c][:, BLK].mean(0) for c in range(6)])
    for c in range(6):
        print(f"    class {c} {CLASSES[c]:10s}: block offset mean={off_c[c].mean():+.4f} sd={off_c[c].std():.4f}")
    medA, medB = np.median(XA[:, BLK], 1), np.median(XB[:, BLK], 1)
    print(f"  per-row block median: A mean={medA.mean():.4f} sd={medA.std():.4f}; B mean={medB.mean():.4f} "
          f"sd={medB.std():.4f}; diff of means={medB.mean()-medA.mean():.4f}")
    sA, sB = XA[:, BLK].std(1), XB[:, BLK].std(1)
    print(f"  per-row block std: A mean={sA.mean():.4f}; B mean={sB.mean():.4f}; ratio B/A={sB.mean()/sA.mean():.4f}")
    # scale sub-structure: column std inside the block (device A), split at the largest jump in log-std
    sdb = XA[:, BLK].std(0)
    kj = int(np.argmax(np.abs(np.diff(np.log(sdb))))) + 1
    print(f"  column std (A) inside block: largest log-std jump between feat {BLK[kj-1]} and {BLK[kj]}; "
          f"15-{BLK[kj-1]}: std median={np.median(sdb[:kj]):.3f} [min {sdb[:kj].min():.3f}, max {sdb[:kj].max():.3f}]; "
          f"{BLK[kj]}-135: std median={np.median(sdb[kj:]):.3f} [min {sdb[kj:].min():.3f}, max {sdb[kj:].max():.3f}]")
    print(f"  per-row block median sd (A) = {medA.std():.3f} -> centering adds this much row-level noise to "
          f"columns whose own std is as low as {sdb.min():.3f}")
    sdr = XA[:, REST].std(0)
    print(f"  for comparison, rest-of-features std (A): median={np.median(sdr):.3f}, #cols with std>2: {(sdr > 2).sum()}")
    # sub-blocks: split the offset sequence into segments by changepoints in the offset; also try 2-means
    dif = np.diff(off)
    print(f"  |consecutive differences| of column offsets: max={np.abs(dif).max():.4f} at feat "
          f"{BLK[np.abs(dif).argmax()]}->{BLK[np.abs(dif).argmax()]+1}; mean={np.abs(dif).mean():.4f}")
    # best single split (piecewise-constant) vs constant
    sse0 = ((off - off.mean()) ** 2).sum()
    best = min(((((off[:k] - off[:k].mean()) ** 2).sum() + ((off[k:] - off[k:].mean()) ** 2).sum(), k)
                for k in range(5, len(off) - 5)))
    print(f"  best 2-segment split at feature {BLK[best[1]]}: SSE {sse0:.4f} -> {best[0]:.4f} "
          f"(segment means {off[:best[1]].mean():.4f} / {off[best[1]:].mean():.4f})")
    # residual after centering: is a per-row centering leaving column-specific offsets?
    resid = XBc[:, BLK].mean(0) - XAc[:, BLK].mean(0)
    print(f"  after per-row centering, column mean diff in block: mean={resid.mean():+.4f}, "
          f"max |.|={np.abs(resid).max():.4f}; in std units max |SMD|={np.abs(smd[BLK]).max():.3f}")
    # rows: is the offset the same per row? check correlation-cluster structure inside block
    labs_blk = clus[BLK]
    segs = []
    s0 = 0
    for k in range(1, len(BLK) + 1):
        if k == len(BLK) or labs_blk[k] != labs_blk[k - 1]:
            segs.append((BLK[s0], BLK[k - 1], int(labs_blk[s0]))); s0 = k
    print(f"  correlation clusters along the block (contiguous runs, cut 0.5): {len(segs)} runs, "
          f"{len(np.unique(labs_blk))} distinct clusters")
    print("    runs (start-end:cluster): " + ", ".join(f"{a}-{b}:{c}" for a, b, c in segs[:40]) +
          (" ..." if len(segs) > 40 else ""))
    # offset by cluster in block
    for c in np.unique(labs_blk):
        m = labs_blk == c
        if m.sum() >= 5:
            print(f"    cluster {c}: {m.sum()} cols, offset mean={off[m].mean():.4f} sd={off[m].std():.4f}")

    # ------------------------------------------------------------------ 1e
    hdr("1e. Cross-device confusion after centering (StandardScaler + LR)")
    cms = {}
    for src, (Xs, ys, Xt, yt) in {"A->B": (XA, yA, XB, yB), "B->A": (XB, yB, XA, yA)}.items():
        m = lr_pipe().fit(center(Xs), ys)
        p = m.predict(center(Xt))
        cm = confusion_matrix(yt, p, labels=range(6))
        cms[src] = cm
        rec = cm.diagonal() / cm.sum(1)
        print(f"  {src}: accuracy={accuracy_score(yt, p):.4f}")
        print("    per-class recall: " + ", ".join(f"{CLASSES[c]}={rec[c]:.3f}" for c in range(6)))
        print("    confusion matrix (rows=true, cols=pred):")
        for c in range(6):
            print("      " + f"{CLASSES[c]:10s} " + " ".join(f"{v:4d}" for v in cm[c]))
        off_ = [(cm[i, j], CLASSES[i], CLASSES[j]) for i in range(6) for j in range(6) if i != j]
        off_.sort(reverse=True)
        tot_err = cm.sum() - cm.trace()
        print("    top confused (true->pred): " + ", ".join(f"{a}->{b}:{n}" for n, a, b in off_[:5]) +
              f"; total errors={tot_err}; sitting<->standing share={(cm[3,4]+cm[4,3])/max(tot_err,1):.2f}")

    # ------------------------------------------------------------------ 1f
    hdr("1f. Stress test with augmentation-disjoint synthetic device C")
    S_TRAIN = 12345           # training augmentation seed set
    TEST_SEEDS = list(range(1000, 1020))  # 20 test seeds, disjoint from S_TRAIN
    N_AUG_COPIES = 2

    def augment(X, std, rng):
        """Train aug: per-row random contiguous blocks (len 20-60, 1-3 per row), offset U(-3,3)*std, gain U(0.8,1.25)."""
        Z = X.copy()
        for i in range(len(Z)):
            for _ in range(rng.integers(1, 4)):
                L = rng.integers(20, 61)
                s = rng.integers(0, 561 - L + 1)
                sl = slice(s, s + L)
                Z[i, sl] = rng.uniform(0.8, 1.25) * Z[i, sl] + rng.uniform(-3, 3) * std[sl]
        return Z

    def device_C(X, std, rng, scenario):
        """Test: one fixed transform for the whole synthetic device (a device = fixed calibration).
        3 random contiguous blocks, length 10-120, gain log-U(0.5,2), offset U(-6,6)*std, + N(0, 0.05*std) noise.
        'block' scenario: the whole block 15-135 gets one gain and one offset (the exact-invariance case)."""
        Z = X.copy()
        if scenario == "block15-135":
            g = np.exp(rng.uniform(np.log(0.5), np.log(2.0)))
            o = rng.uniform(-6, 6) * np.median(std[BLK])
            Z[:, BLK] = g * Z[:, BLK] + o
        else:
            for _ in range(3):
                L = rng.integers(10, 121)
                s = rng.integers(0, 561 - L + 1)
                sl = slice(s, s + L)
                g = np.exp(rng.uniform(np.log(0.5), np.log(2.0))) if scenario in ("full", "gain-only") else 1.0
                o = rng.uniform(-6, 6) if scenario in ("full", "offset-only") else 0.0
                Z[:, sl] = g * Z[:, sl] + o * std[sl]
        Z += rng.normal(0, 1, Z.shape) * (0.05 * std)
        return Z

    methods = {
        "(i) baseline": (lambda X: X, False),
        "(ii) center": (center, False),
        "(iii-a) std(median/IQR)": (standardize_iqr, False),
        "(iii-b) std(median/std)": (standardize_std, False),
        "(iv) center+aug": (center, True),
        "(v-a) std(IQR)+aug": (standardize_iqr, True),
        "(v-b) std(std)+aug": (standardize_std, True),
    }
    scenarios = ["full", "gain-only", "offset-only", "block15-135"]
    stress = {}
    for direction, (Xs, ys, Xt, yt) in {"A->C(B)": (XA, yA, XB, yB), "B->C(A)": (XB, yB, XA, yA)}.items():
        std_s, std_t = Xs.std(0), Xt.std(0)
        Xaug = np.vstack([Xs] + [augment(Xs, std_s, np.random.default_rng(S_TRAIN + k)) for k in range(N_AUG_COPIES)])
        yaug = np.tile(ys, N_AUG_COPIES + 1)
        # pre-build test sets once per (scenario, seed) so every method sees identical device C
        Cs = {sc: [device_C(Xt, std_t, np.random.default_rng(s + 100 * k), sc) for s in TEST_SEEDS]
              for k, sc in enumerate(scenarios)}

        def run(mname):
            f, use_aug = methods[mname]
            Xtr, ytr = (Xaug, yaug) if use_aug else (Xs, ys)
            m = lr_pipe().fit(f(Xtr), ytr)
            out = {"clean": accuracy_score(yt, m.predict(f(Xt)))}
            for sc in scenarios:
                out[sc] = np.array([accuracy_score(yt, m.predict(f(Z))) for Z in Cs[sc]])
            return mname, out
        res = dict(Parallel(n_jobs=len(methods))(delayed(run)(mn) for mn in methods))
        stress[direction] = res
        print(f"  Direction {direction}  (clean = real held-out device; scenario = mean / worst over 20 seeds)")
        print("    " + f"{'method':26s} {'clean':>7s} " + " ".join(f"{sc:>19s}" for sc in scenarios))
        for mn in methods:
            r = res[mn]
            print("    " + f"{mn:26s} {r['clean']:7.4f} " +
                  " ".join(f"{r[sc].mean():8.4f} / {r[sc].min():8.4f}" for sc in scenarios), flush=True)

    # ------------------------------------------------------------------ 1g
    hdr("1g. Figures")
    if not HAVE_MPL:
        print("  matplotlib not installed -> figures skipped")
    else:
        os.makedirs(FIG, exist_ok=True)
        plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                             "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
        # per-feature SMD
        fig, ax = plt.subplots(figsize=(10, 3.6))
        ax.plot(np.arange(561), smd_raw, color=C_A, lw=1.2, label="raw")
        ax.plot(np.arange(561), smd, color=C_B, lw=1.2, label="after per-row centering of 15-135")
        ax.axvspan(15, 135, color="#999999", alpha=0.12, lw=0)
        ax.set_xlabel("feature index"); ax.set_ylabel("(mean_A - mean_B) / pooled std")
        ax.set_title("Per-feature standardized mean difference, Device A vs B (shaded: 15-135)")
        ax.legend(frameon=False); fig.tight_layout()
        fig.savefig(os.path.join(FIG, "t1_smd_per_feature.png"), dpi=150); plt.close(fig)
        # PCA / t-SNE
        from sklearn.manifold import TSNE
        sub = np.random.default_rng(SEED).choice(len(X), 2400, replace=False)
        fig, axes = plt.subplots(2, 2, figsize=(10, 9))
        for col, (nm, Xp) in enumerate([("raw", X), ("centered 15-135", Xc)]):
            Zs = StandardScaler().fit_transform(Xp)
            P = PCA(2, random_state=SEED).fit_transform(Zs)
            T = TSNE(2, init="pca", perplexity=30, random_state=SEED).fit_transform(
                PCA(50, random_state=SEED).fit_transform(Zs[sub]))
            for row, (E, idx, kind) in enumerate([(P, np.arange(len(X)), "PCA"), (T, sub, "t-SNE")]):
                ax = axes[row, col]
                for dv, cc, nmv in [(0, C_A, "Device A"), (1, C_B, "Device B")]:
                    m = d[idx] == dv
                    ax.scatter(E[m, 0], E[m, 1], s=4, alpha=0.5, color=cc, label=nmv, linewidths=0)
                ax.set_title(f"{kind}, {nm}"); ax.set_xticks([]); ax.set_yticks([])
                ax.legend(frameon=False, markerscale=3)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "t1_pca_tsne_device.png"), dpi=150); plt.close(fig)
        # confusion matrices
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
        for ax, (src, cm) in zip(axes, cms.items()):
            cmn = cm / cm.sum(1, keepdims=True)
            ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
            for i in range(6):
                for j in range(6):
                    ax.text(j, i, f"{cm[i,j]}", ha="center", va="center",
                            color="white" if cmn[i, j] > 0.6 else "#191919", fontsize=9)
            ax.set_xticks(range(6)); ax.set_yticks(range(6))
            ax.set_xticklabels(CLASSES, rotation=40, ha="right"); ax.set_yticklabels(CLASSES)
            ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.grid(False)
            ax.set_title(f"{src}, centered, StandardScaler+LR (acc {np.trace(cm)/cm.sum():.3f})")
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "t1_confusion_centered.png"), dpi=150); plt.close(fig)
        # stress test bars (mean with worst-case marker), one panel per direction
        cols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
        conds = ["clean"] + scenarios
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
        w = 0.8 / len(methods)
        for ax, (dirn, res) in zip(axes, stress.items()):
            for k, mn in enumerate(methods):
                means = [res[mn][c] if c == "clean" else res[mn][c].mean() for c in conds]
                worst = [res[mn][c] if c == "clean" else res[mn][c].min() for c in conds]
                xs = np.arange(len(conds)) + (k - len(methods) / 2 + 0.5) * w
                ax.bar(xs, means, width=w * 0.9, color=cols[k], label=mn)
                ax.scatter(xs, worst, marker="_", color="#191919", s=40, zorder=3)
            ax.set_xticks(range(len(conds))); ax.set_xticklabels(conds)
            ax.set_title(f"{dirn}: mean accuracy (bars), worst seed (ticks)"); ax.set_ylim(0, 1)
        axes[0].set_ylabel("accuracy")
        axes[1].legend(frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "t1_stress_test.png"), dpi=150); plt.close(fig)
        print("  saved: t1_smd_per_feature.png, t1_pca_tsne_device.png, t1_confusion_centered.png, t1_stress_test.png")

    print(f"\nTotal runtime: {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
