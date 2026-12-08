"""Report experiments for T2: E5 (stability of the artifact rules), E9 (grouped importance),
E10 (single-row latency per stage). Uses the final P3e pipeline from src/.

Run: python research/t2_fs/report_exp.py
"""
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.data import FEATURE_COLS, load_device, read_sample  # noqa: E402
from src.preprocess import HARPreprocessor, augment  # noqa: E402

warnings.filterwarnings("ignore")
XA, yA = load_device("A")
XB, yB = load_device("B")
L = ["# T2 report experiments (E5, E9, E10)", ""]


# ---------------------------------------------------------------- E5: stability of the artifact rules
def noise_rule(X, y):
    """Flag a column as injected-noise if its class-5 variance exceeds its class-0 variance by > 5."""
    v = np.array([X[y == c].var(0) for c in (0, 5)])
    return (v[1] - v[0]) > 5


def offset_rule(X1, X2):
    """Flag a column as device-offset if |mean difference| > 3 pooled stds."""
    sd = np.sqrt((X1.var(0) + X2.var(0)) / 2) + 1e-12
    return np.abs(X1.mean(0) - X2.mean(0)) / sd > 3


def nogueira(Z):
    """Nogueira et al. (2018) stability of M binary selections over d features."""
    Z = np.asarray(Z, float)
    M, d = Z.shape
    p = Z.mean(0)
    kbar = Z.sum(1).mean()
    s2 = M / (M - 1) * p * (1 - p)
    return 1 - s2.mean() / ((kbar / d) * (1 - kbar / d))


rng = np.random.default_rng(0)
sel_noise = [noise_rule(XA, yA), noise_rule(XB, yB)]
for _ in range(50):
    for X, y in ((XA, yA), (XB, yB)):
        i = rng.integers(0, len(X), len(X))
        sel_noise.append(noise_rule(X[i], y[i]))
sel_off = []
for _ in range(50):
    ia, ib = rng.integers(0, len(XA), len(XA)), rng.integers(0, len(XB), len(XB))
    sel_off.append(offset_rule(XA[ia], XB[ib]))
sn, so = np.array(sel_noise), np.array(sel_off)
fn = np.where(sn[0])[0]
L += ["## E5 stability of the artifact rules", "",
      "Noise rule (class-5 var − class-0 var > 5), per device on its own and on 50 bootstraps of each device; "
      "offset rule (|mean_A − mean_B| > 3 pooled sd) on 50 bootstrap pairs.", "",
      "| rule | runs | columns flagged (min/median/max) | flagged range in run 1 | Nogueira Φ |", "|---|---|---|---|---|",
      f"| noise | {len(sn)} | {sn.sum(1).min()}/{int(np.median(sn.sum(1)))}/{sn.sum(1).max()} | "
      f"{fn.min()}-{fn.max()} (A only); B only flags {sn[1].sum()} cols, identical to A: {bool((sn[0] == sn[1]).all())} | {nogueira(sn):.4f} |",
      f"| offset | {len(so)} | {so.sum(1).min()}/{int(np.median(so.sum(1)))}/{so.sum(1).max()} | "
      f"{np.where(so[0])[0].min()}-{np.where(so[0])[0].max()} | {nogueira(so):.4f} |", ""]
print("E5 done", flush=True)

# ---------------------------------------------------------------- E9: grouped permutation importance
L += ["## E9 grouped permutation importance (HGB, P3e; 19 windows of 20 kept columns)", "",
      "Accuracy drop when one window's columns are permuted jointly across rows (5 repeats), on the held-out "
      "device and, for comparison, on the training device itself (in-sample).", "",
      "| window | columns | drop held-out A->B | drop held-out B->A | drop in-sample (A->B model) |", "|---|---|---|---|---|"]
res = {}
models = {}
for d, (Xs, ys, Xt, yt, seed) in {"A->B": (XA, yA, XB, yB, 12345), "B->A": (XB, yB, XA, yA, 12346)}.items():
    Xa, ya = augment(Xs, ys, seed=seed)
    prep = HARPreprocessor().fit(Xa)
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0).fit(prep.transform(Xa), ya)
    models[d] = (prep, m, Xa, ya)
    Zt, Zs = prep.transform(Xt), prep.transform(Xs)
    base_t, base_s = np.mean(m.predict(Zt) == yt), np.mean(m.predict(Zs) == ys)
    r = np.random.default_rng(1)
    pos = {c: i for i, c in enumerate(prep.keep_)}
    for wi, w in enumerate(prep.windows_):
        cols = [pos[c] for c in w]
        dt, ds = [], []
        for _ in range(5):
            P = Zt.copy(); P[:, cols] = Zt[r.permutation(len(Zt))][:, cols]; dt.append(base_t - np.mean(m.predict(P) == yt))
            if d == "A->B":
                Q = Zs.copy(); Q[:, cols] = Zs[r.permutation(len(Zs))][:, cols]; ds.append(base_s - np.mean(m.predict(Q) == ys))
        res[(d, wi)] = (100 * np.mean(dt), 100 * np.std(dt), 100 * np.mean(ds) if ds else np.nan)
prep = models["A->B"][0]
for wi, w in enumerate(prep.windows_):
    a, b = res[("A->B", wi)], res[("B->A", wi)]
    L.append(f"| {wi} | {w.min()}-{w.max()} | {a[0]:.2f} ± {a[1]:.2f} | {b[0]:.2f} ± {b[1]:.2f} | {a[2]:.2f} |")
L.append("")
print("E9 done", flush=True)

# ---------------------------------------------------------------- E10: latency per stage (single row)
prep, hgb, Xa, ya = models["A->B"]
lr = LogisticRegression(C=0.1, max_iter=3000).fit(prep.transform(Xa), ya)
W, b0 = lr.coef_.T.copy(), lr.intercept_.copy()
N = 1000
with tempfile.TemporaryDirectory() as tmp:
    for i in range(N):
        pd.DataFrame([XB[i]], columns=FEATURE_COLS).to_csv(f"{tmp}/{i + 1}.csv", index=False)

    def timeit(fn, xs):
        for x in xs[:50]:
            fn(x)
        t = []
        for x in xs:
            s = time.perf_counter(); fn(x); t.append(time.perf_counter() - s)
        t = np.array(t) * 1e6
        return np.median(t), np.percentile(t, 95)

    rows = [read_sample(f"{tmp}/{i + 1}.csv") for i in range(N)]
    Zr = [prep.transform_row(x) for x in rows]
    stages = {"read_sample (disk I/O; outside the timer)": (lambda i: read_sample(f"{tmp}/{i + 1}.csv"), list(range(N))),
              "transform_row": (prep.transform_row, rows),
              "LR numpy argmax(z@W+b)": (lambda z: int(np.argmax(z @ W + b0)), Zr),
              "LR sklearn predict": (lambda z: lr.predict(z[None]), Zr)}
    out = []
    for name, (fn, xs) in stages.items():
        out.append((name, "default threads", *timeit(fn, xs)))
    for th in (None, 1):
        with threadpool_limits(limits=th):
            for af in (False, True):
                with config_context(assume_finite=af):
                    md, p95 = timeit(lambda z: hgb.predict(z[None]), Zr)
                out.append(("HGB sklearn predict", f"threads={'default' if th is None else th}, assume_finite={af}", md, p95))
    agree = np.mean([int(np.argmax(z @ W + b0)) == p for z, p in zip(Zr, lr.predict(np.array(Zr)))])
L += ["## E10 single-row latency (µs, 1000 rows of device B, after 50 warm-up calls; A->B models)", "",
      "| stage | setting | median | p95 |", "|---|---|---|---|"]
L += [f"| {n} | {s} | {m:.0f} | {p:.0f} |" for n, s, m, p in out]
L += ["", f"LR numpy path agrees with sklearn predict on {100 * agree:.2f}% of rows. HGB n_iter_ = {hgb.n_iter_}.", ""]
(HERE / "report_results.md").write_text("\n".join(L))
print("\n".join(L))
