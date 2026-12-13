"""PREREG addendum 10, step 0: LG0 (LGBp alone) vs PLG, C_ens, MIX2.  python lg_analyse.py [out.md]"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from analyse import FAMS, NAMES, load, metrics

U = load("confirm")
S = (0, 1, 2)
C = {"LG0 (LightGBM + aug + flag/KNN)": ("LG0", "ens"), "PLG (plain LightGBM)": ("PLG", "lgbm"),
     "C_ens": ("C_ens", "ens"), "MIX2": ("MIX2", "ens")}
M = {n: {s: metrics(U[k], s) for s in S} for n, k in C.items()}
mean = lambda n, k: float(np.mean([M[n][s][k] for s in S]))  # noqa: E731
rows = [("clean", "clean accuracy"), ("sit", "sit recall"), ("stand", "stand recall")] + \
       [("U_" + f, f"{NAMES[f]} ({f})") for f in FAMS] + [("lofo", "**mean F1-F5**"), ("U_F6", "F6 (seen, descriptive)"),
                                                         ("p5", "p5 (worst 5% cells)")]
L = ["| metric | " + " | ".join(C) + " |", "|---" * (len(C) + 1) + "|"]
for k, nm in rows:
    L.append(f"| {nm} | " + " | ".join(f"{mean(n, k):.2f}" for n in C) + " |")


def mcn(a, b):
    out = []
    for s in S:
        x = y = 0
        for d in ("AB", "BA"):
            t = U[a][(d, "full", s)]["yt"]
            ra, rb = U[a][(d, "full", s)]["clean"] == t, U[b][(d, "full", s)]["clean"] == t
            x += int(np.sum(ra & ~rb)); y += int(np.sum(~ra & rb))
        out.append(f"s{s}: {x}/{y}, p={binomtest(y, x + y, 0.5).pvalue:.3g}")
    return "; ".join(out)


L.append("\nMcNemar clean, PLG vs LG0 (only PLG right / only LG0 right): " + mcn(C["PLG (plain LightGBM)"], C["LG0 (LightGBM + aug + flag/KNN)"]))
L.append("McNemar clean, C_ens vs LG0 (only C_ens right / only LG0 right): " + mcn(C["C_ens"], C["LG0 (LightGBM + aug + flag/KNN)"]))
L.append("Per-seed clean LG0: " + ", ".join(f"{M['LG0 (LightGBM + aug + flag/KNN)'][s]['clean']:.2f}" for s in S))
t = "\n".join(L)
print(t)
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(t + "\n")
