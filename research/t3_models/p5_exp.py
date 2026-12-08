"""T3: can training-noise changes raise stress p5 for the 'balanced' and 'robust' HGB finalists?

p5 is set almost entirely by S5 noise 1.0 (Gaussian, per-row level x column std). Our training
augmentation uses the same Gaussian generator, so gains on S5 could be circular. Guard: three
HELD-OUT noise types that are never used for training or tuning:
  H1 Laplace noise, std 0.5 x column std (per-row level U(0.5, 1.5) as in S5)
  H2 Student-t (3 dof) noise, std 0.5 x column std (heavy tails)
  H3 Gaussian noise 1.0 x column std on a random 30% of the kept columns per row
A variant only counts if the held-out noise metrics do not get worse.

Variants (training data only; everything else = final T2 pipeline):
  base        augment(noise_std=0.05)                     (current)
  noise s     augment(noise_std=s), s in 0.1 / 0.2 / 0.3
  mix s       base + 1 extra copy with gain/offset and Gaussian noise s (s in 0.3 / 0.5 / 1.0)
Seeds 0..N-1: augmentation seeds (12345/12346) + 1000*i, model random_state i (as in seed_check.py).
Rule vs base (same model, same seed), pre-registered: clean within 0.3 or McNemar p >= 0.05, stress mean
not lower, p5 >= base + 1; plus held-out noise mean not lower than base - 0.3.

Run: OMP_NUM_THREADS=8 python research/t3_models/p5_exp.py [--n 3]
"""
import argparse
import time
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

import harness as H
from src.data import load_device
from src.preprocess import HARPreprocessor, augment, kept_columns
from src.stress import SCEN, stress

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=3)
args = ap.parse_args()

TREE = dict(learning_rate=0.2, max_leaf_nodes=7, max_depth=4, min_samples_leaf=100, l2_regularization=0.0,
            early_stopping=False)
MODELS = {"balanced": dict(TREE, max_bins=64, max_iter=100),
          "robust": dict(TREE, max_features=0.3, max_iter=250)}
VARIANTS = {"base (noise 0.05)": ("noise", 0.05),
            "noise 0.1": ("noise", 0.1), "noise 0.2": ("noise", 0.2), "noise 0.3": ("noise", 0.3),
            "mix +1 copy noise 0.3": ("mix", 0.3), "mix +1 copy noise 0.5": ("mix", 0.5),
            "mix +1 copy noise 1.0": ("mix", 1.0)}
HOLD = ["H1 laplace 0.5", "H2 t3 0.5", "H3 noise 1.0 on 30%"]
KEEP = kept_columns()
XA, yA = load_device("A")
XB, yB = load_device("B")


def holdout_noise(X, scen, seed, held_A):
    rng = np.random.default_rng([9191, HOLD.index(scen), seed, int(held_A)])
    Z = X.copy()
    n, k = len(Z), len(KEEP)
    sd = X[:, KEEP].std(0)
    lvl = rng.uniform(0.5, 1.5, size=(n, 1))
    if scen.startswith("H1"):
        E = rng.laplace(0, 1 / np.sqrt(2), (n, k)) * 0.5
    elif scen.startswith("H2"):
        E = rng.standard_t(3, (n, k)) / np.sqrt(3) * 0.5
    else:
        E = rng.standard_normal((n, k)) * (rng.random((n, k)) < 0.3)
    Z[:, KEEP] += E * lvl * sd
    return Z


def train_data(Xs, ys, seed, kind, s):
    if kind == "noise":
        return augment(Xs, ys, seed=seed, noise_std=s)
    Xa, ya = augment(Xs, ys, seed=seed, noise_std=0.05)
    Xe, ye = augment(Xs, ys, n_copies=1, seed=seed + 500, noise_std=s)
    n = len(Xs)
    return np.vstack([Xa, Xe[n:]]), np.concatenate([ya, ye[n:]])


T0 = time.time()
R = {}          # (variant, model, seed) -> summary dict with extra 'hold' metrics
for i in range(args.n):
    for v, (kind, s) in VARIANTS.items():
        rr = {m: {} for m in MODELS}
        hold = {m: [] for m in MODELS}
        for d in H.DIRS:
            Xs, ys, Xt, yt, s0, held_A = ((XA, yA, XB, yB, 12345, False) if d == "A->B" else (XB, yB, XA, yA, 12346, True))
            Xa, ya = train_data(Xs, ys, s0 + 1000 * i, kind, s)
            prep = HARPreprocessor().fit(Xa)
            Za, Zt = prep.transform(Xa), prep.transform(Xt)
            fitted = {m: HistGradientBoostingClassifier(**p, random_state=i).fit(Za, ya) for m, p in MODELS.items()}
            for m, f in fitted.items():
                rr[m][d] = dict(pred=f.predict(Zt), stress={sc: [] for sc in SCEN})
            for sc in SCEN:
                for q in range(H.SEEDS):
                    Zs = prep.transform(stress(Xt, sc, q, held_A))
                    for m, f in fitted.items():
                        rr[m][d]["stress"][sc].append(float(np.mean(f.predict(Zs) == yt)))
            for sc in HOLD:
                for q in range(H.SEEDS):
                    Zs = prep.transform(holdout_noise(Xt, sc, q, held_A))
                    for m, f in fitted.items():
                        hold[m].append((sc, 100 * float(np.mean(f.predict(Zs) == yt))))
        for m in MODELS:
            r = H.summarize(rr[m])
            hv = np.array([a for _, a in hold[m]])
            r["hold_mean"], r["hold_p5"] = float(hv.mean()), float(np.percentile(hv, 5))
            r["hold_per"] = {sc: float(np.mean([a for s2, a in hold[m] if s2 == sc])) for sc in HOLD}
            R[(v, m, i)] = r
        print(f"seed {i} {v} done ({time.time() - T0:.0f}s)", flush=True)

base = "base (noise 0.05)"
L = ["# T3: raising p5 with training noise (balanced / robust HGB)", "",
     f"{args.n} seeds; stress = 13 scenarios x 10 seeds x 2 directions; held-out noise = H1 Laplace 0.5, "
     "H2 Student-t3 0.5, H3 noise 1.0 on 30% of columns (never used in training), 10 seeds x 2 directions each.",
     "Δ = paired difference vs base of the same model and seed (mean over seeds, min..max for p5).", ""]
for m in MODELS:
    L += [f"## {m}", "",
          "| variant | clean | Δclean | stress mean | Δmean | p5 | Δp5 (min..max) | S5 noise 1.0 | held-out noise mean | "
          "Δheld-out | held-out p5 | verdict per seed |", "|" + "---|" * 12]
    for v in VARIANTS:
        rs = [R[(v, m, i)] for i in range(args.n)]
        bs = [R[(base, m, i)] for i in range(args.n)]
        g = lambda k, xs: np.array([x[k] for x in xs])
        dp5 = g("st_p5", rs) - g("st_p5", bs)
        dh = g("hold_mean", rs) - g("hold_mean", bs)
        if v == base:
            verd = "reference"
        else:
            vs = []
            for r, b in zip(rs, bs):
                c = H.compare(r, b)["verdict"]
                if c == "ADOPT" and r["hold_mean"] < b["hold_mean"] - 0.3:
                    c = "ADOPT-but-heldout-worse"
                vs.append(c)
            verd = ", ".join(vs)
        L.append(f"| {v} | {g('clean', rs).mean():.2f} | {(g('clean', rs) - g('clean', bs)).mean():+.2f} | "
                 f"{g('st_mean', rs).mean():.2f} | {(g('st_mean', rs) - g('st_mean', bs)).mean():+.2f} | "
                 f"{g('st_p5', rs).mean():.2f} | {dp5.mean():+.2f} ({dp5.min():+.2f}..{dp5.max():+.2f}) | "
                 f"{np.mean([r['per_scen']['S5 noise 1.0'] for r in rs]):.1f} | {g('hold_mean', rs).mean():.2f} | "
                 f"{dh.mean():+.2f} | {g('hold_p5', rs).mean():.2f} | {verd} |")
    L += ["", f"### {m}: mean accuracy per scenario (over seeds)", "",
          "| variant | " + " | ".join(SCEN + HOLD) + " | sit/stand recall |", "|" + "---|" * (len(SCEN) + len(HOLD) + 2)]
    for v in VARIANTS:
        rs = [R[(v, m, i)] for i in range(args.n)]
        L.append(f"| {v} | " + " | ".join(f"{np.mean([r['per_scen'][sc] for r in rs]):.1f}" for sc in SCEN)
                 + " | " + " | ".join(f"{np.mean([r['hold_per'][sc] for r in rs]):.1f}" for sc in HOLD)
                 + f" | {np.mean([r['recall'][3] for r in rs]):.1f}/{np.mean([r['recall'][4] for r in rs]):.1f} |")
    L.append("")
(H.HERE / "results" / "p5_exp.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
print(f"\nTotal {time.time() - T0:.0f}s")
