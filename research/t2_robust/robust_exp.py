"""T2 robustness experiments: do these preprocessing changes improve accuracy?

  (1) new stress families: S5 non-stationary noise, S6 spikes (outlier cells), S7 missing/NaN cells
  (2) window spread estimator: std (current) vs MAD vs IQR vs max(std, MAD)
  (3) training-row outlier removal with IsolationForest (1% / 5%) vs none

Everything else = P3e from src/preprocess.py (drop 65-265, 20-col windows, StandardScaler, clip 10,
augmentation seeds 12345/12346). Leave-one-device-out, both directions, LR C=0.1 and HGB.
Decision rule (pre-registered in reports/HAR feature selection and preprocessing.md):
  adopt only if clean within 0.3 pt (or McNemar p >= 0.05 vs base), stress mean not lower,
  and stress p5 (5th percentile over seeds x directions) up by >= 1 pt.

Run: OMP_NUM_THREADS=4 python research/t2_robust/robust_exp.py [--seeds 10] [--jobs 4]
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.data import load_device  # noqa: E402
from src.preprocess import HARPreprocessor, augment, kept_columns  # noqa: E402

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--jobs", type=int, default=4)
ap.add_argument("--set", default="scale", choices=["scale", "noiseclip"])
args = ap.parse_args()

XA, yA = load_device("A")
XB, yB = load_device("B")
KEEP = kept_columns()
OFFB = np.arange(15, 65)

CONFIG_SETS = {
    "scale": {
        "base (std)":        dict(prep=dict(scale="std")),
        "MAD":               dict(prep=dict(scale="mad")),
        "IQR":               dict(prep=dict(scale="iqr")),
        "max(std,MAD)":      dict(prep=dict(scale="maxstdmad")),
        "std + IForest 1%":  dict(iforest=0.01),
        "std + IForest 5%":  dict(iforest=0.05),
    },
    "noiseclip": {
        "base (std)":              dict(),
        "noise aug 0.05":          dict(aug=dict(noise_std=0.05)),
        "noise aug 0.2":           dict(aug=dict(noise_std=0.2)),
        "noise aug 0.5":           dict(aug=dict(noise_std=0.5)),
        "win clip k=3":            dict(prep=dict(win_clip=3)),
        "win clip k=5":            dict(prep=dict(win_clip=5)),
        "raw clip q=0.5%":         dict(prep=dict(raw_clip=0.005)),
        "noise 0.2 + win clip 5":  dict(prep=dict(win_clip=5), aug=dict(noise_std=0.2)),
    },
}
CONFIGS = CONFIG_SETS[args.set]
MODELS = {"LR": lambda: LogisticRegression(C=0.1, max_iter=3000),
          "HGB": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0)}


# ---- stress scenarios on the RAW held-out device (seeds disjoint from augmentation) -----------
def logu(rng, lo, hi):
    return np.exp(rng.uniform(np.log(lo), np.log(hi)))


def stress(X, scen, seed, held_is_A):
    rng = np.random.default_rng([4242, SCEN.index(scen), seed, int(held_is_A)])
    Z = X.copy()
    sd = X[:, KEEP].std(0)
    n = len(Z)
    if scen in ("S2 gain", "S3 gain+offset"):
        for _ in range(rng.integers(1, 4)):
            L = rng.integers(10, 121)
            s = rng.integers(0, len(KEEP) - L)
            idx = KEEP[s:s + L]
            g = logu(rng, 0.5, 2.0)
            o = rng.uniform(-6, 6) * np.median(X[:, idx].std(0)) if scen.startswith("S3") else 0.0
            Z[:, idx] = g * Z[:, idx] + o
    elif scen == "S4 block gain":
        Z[:, OFFB] *= logu(rng, 0.5, 2.0)
    elif scen.startswith("S5 noise"):                 # non-stationary: noise level varies per row
        lvl = float(scen.split()[-1])
        s_row = lvl * rng.uniform(0.5, 1.5, size=(n, 1))
        Z[:, KEEP] += rng.standard_normal((n, len(KEEP))) * s_row * sd
    elif scen.startswith("S6 spikes"):                # a fraction of cells get a large spike
        frac = float(scen.split()[-1])
        mask = rng.random((n, len(KEEP))) < frac
        spikes = rng.choice([-1, 1], size=mask.shape) * rng.uniform(5, 20, size=mask.shape) * sd
        Z[:, KEEP] += np.where(mask, spikes, 0.0)
    elif scen.startswith("S7"):                       # missing cells / windows -> NaN (one inf too)
        kind = scen.split(maxsplit=1)[1]
        for i in range(n):
            if kind.endswith("cell") or kind.endswith("cells"):
                k = int(kind.split()[0])
                cols = rng.choice(KEEP, k, replace=False)
            else:
                k = int(kind.split()[0])
                cols = np.concatenate([KEEP[s:s + 20] for s in rng.integers(0, len(KEEP) - 20, k)])
            Z[i, cols] = np.nan
            if i % 10 == 0:
                Z[i, cols[0]] = np.inf
    else:
        raise ValueError(scen)
    return Z


SCEN = ["S2 gain", "S3 gain+offset", "S4 block gain",
        "S5 noise 0.1", "S5 noise 0.3", "S5 noise 0.5", "S5 noise 1.0",
        "S6 spikes 0.01", "S6 spikes 0.05",
        "S7 1 cell", "S7 5 cells", "S7 1 window", "S7 3 windows"]
FAMILY = {s: ("shift" if s[:2] in ("S2", "S3", "S4") else s[:2]) for s in SCEN}


def run(cname, direction):
    cfg = CONFIGS[cname]
    Xs, ys, Xt, yt, seed, held_A = ((XA, yA, XB, yB, 12345, False) if direction == "A->B"
                                    else (XB, yB, XA, yA, 12346, True))
    n_removed = 0
    if cfg.get("iforest", 0) > 0:
        flag = IsolationForest(contamination=cfg["iforest"], random_state=0).fit_predict(Xs[:, KEEP])
        n_removed = int((flag == -1).sum())
        Xs, ys = Xs[flag == 1], ys[flag == 1]
    Xa, ya = augment(Xs, ys, seed=seed, **cfg.get("aug", {}))
    prep = HARPreprocessor(**cfg.get("prep", {})).fit(Xa)
    Za = prep.transform(Xa)
    fitted = {mname: mk().fit(Za, ya) for mname, mk in MODELS.items()}
    Zt = prep.transform(Xt)
    out = {}
    for mname, m in fitted.items():
        pc = m.predict(Zt)
        out[mname] = {"clean": float(np.mean(pc == yt)), "pred": pc.tolist(), "removed": n_removed}
        for sc in SCEN:
            out[mname][sc] = []
    for sc in SCEN:                                   # one stressed copy in memory at a time
        for s in range(args.seeds):
            Zs = prep.transform(stress(Xt, sc, s, held_A))
            for mname, m in fitted.items():
                out[mname][sc].append(float(np.mean(m.predict(Zs) == yt)))
    return cname, direction, out


T0 = time.time()
jobs = [(c, d) for c in CONFIGS for d in ("A->B", "B->A")]
res = Parallel(n_jobs=args.jobs)(delayed(run)(c, d) for c, d in jobs)
R = {(c, d, m): r for c, d, out in res for m, r in out.items()}
print(f"ran {len(jobs)} jobs x {len(MODELS)} models, {args.seeds} seeds per scenario, in {time.time() - T0:.0f}s\n")

TRUE = {"A->B": yB, "B->A": yA}


def summ(c, m):
    rr = {d: R[(c, d, m)] for d in ("A->B", "B->A")}
    pred = np.concatenate([np.array(rr[d]["pred"]) for d in rr])
    clean = 100 * np.mean([rr[d]["clean"] for d in rr])
    fam = {}
    for f in ("shift", "S5", "S6", "S7"):
        v = 100 * np.concatenate([rr[d][s] for d in rr for s in SCEN if FAMILY[s] == f])
        fam[f] = (v.mean(), np.percentile(v, 5), v.min())
    allv = 100 * np.concatenate([rr[d][s] for d in rr for s in SCEN])
    return rr, pred, clean, fam, (allv.mean(), np.percentile(allv, 5), allv.min())


true_all = np.concatenate([TRUE[d] for d in ("A->B", "B->A")])
lines = [f"# T2 robustness experiments: set '{args.set}'", "",
         f"Seeds per scenario: {args.seeds}; both directions. Values in %. p5 = 5th percentile over seeds x directions.",
         "McNemar: exact two-sided vs base (std) on clean predictions, both directions pooled (b = config right & base wrong).", ""]
for m in MODELS:
    base_pred = summ("base (std)", m)[1]
    base_all = summ("base (std)", m)[4]
    lines += [f"## {m}", "",
              "| config | removed rows A->B/B->A | clean A->B | clean B->A | clean avg | McNemar vs base | "
              "shift mean/p5 | S5 noise mean/p5 | S6 spikes mean/p5 | S7 missing mean/p5 | ALL mean | ALL p5 | ALL worst | verdict |",
              "|" + "---|" * 14]
    for c in CONFIGS:
        rr, pred, clean, fam, allm = summ(c, m)
        b = int(np.sum((pred == true_all) & (base_pred != true_all)))
        cc = int(np.sum((pred != true_all) & (base_pred == true_all)))
        p = binomtest(b, b + cc, 0.5).pvalue if b + cc else 1.0
        base_clean = summ("base (std)", m)[2]
        if c == "base (std)":
            verdict = "reference"
        else:
            clean_ok = abs(clean - base_clean) <= 0.3 or p >= 0.05
            v = clean_ok and allm[0] >= base_all[0] and allm[1] >= base_all[1] + 1.0
            verdict = "ADOPT" if v else "reject"
        lines.append(f"| {c} | {rr['A->B']['removed']}/{rr['B->A']['removed']} | {100*rr['A->B']['clean']:.2f} | "
                     f"{100*rr['B->A']['clean']:.2f} | {clean:.2f} | {b}/{cc}, p={p:.3f} | "
                     + " | ".join(f"{fam[f][0]:.2f}/{fam[f][1]:.2f}" for f in ("shift", "S5", "S6", "S7"))
                     + f" | {allm[0]:.2f} | {allm[1]:.2f} | {allm[2]:.2f} | {verdict} |")
    lines += ["", f"### {m}: per-scenario mean (both directions) ", "",
              "| config | " + " | ".join(SCEN) + " |", "|" + "---|" * (len(SCEN) + 1)]
    for c in CONFIGS:
        lines.append(f"| {c} | " + " | ".join(
            f"{100*np.mean(R[(c,'A->B',m)][s] + R[(c,'B->A',m)][s]):.1f}" for s in SCEN) + " |")
    lines += ["", f"### {m}: clean recall per class (both directions pooled)", "",
              "| config | walk | up | down | sit | stand | lay |", "|---|---|---|---|---|---|---|"]
    for c in CONFIGS:
        pred = summ(c, m)[1]
        lines.append(f"| {c} | " + " | ".join(f"{100*np.mean(pred[true_all == k] == k):.1f}" for k in range(6)) + " |")
    lines.append("")

(HERE / f"robust_results_{args.set}.md").write_text("\n".join(lines))
json.dump({f"{c}|{d}|{m}": {k: v for k, v in r.items() if k != "pred"} for (c, d, m), r in R.items()},
          open(HERE / f"robust_results_{args.set}.json", "w"))
print("\n".join(lines))
print(f"\nTotal {time.time() - T0:.0f}s")
