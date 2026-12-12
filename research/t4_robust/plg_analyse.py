"""PREREG addendum 7 table: PLG vs C_ens, RF1, K1.  python plg_analyse.py [out.md]"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from analyse import FAMS, NAMES, load, metrics

U = load("confirm")
S = (0, 1, 2)
C = {"C_ens": ("C_ens", "ens"), "RF1": ("RF1", "ens"), "K1": ("K1", "ens"), "PLG (LightGBM)": ("PLG", "lgbm")}
if ("MIX", "mix") in U or ("MIX", "ens") in U:
    C["MIX (C_ens+LGBM)"] = ("MIX", "ens")
M = {n: {s: metrics(U[k], s) for s in S} for n, k in C.items()}
mean = lambda n, k: float(np.mean([M[n][s][k] for s in S]))  # noqa: E731
rows = [("clean", "clean accuracy"), ("sit", "sit recall"), ("stand", "stand recall")] + \
       [("U_" + f, f"unseen {NAMES[f]} ({f})") for f in FAMS] + [("lofo", "**mean F1-F5**"), ("U_F6", "sealed F6"), ("p5", "p5 (worst 5% cells)")]
L = ["| metric | " + " | ".join(C) + " |", "|---" * (len(C) + 1) + "|"]
for k, nm in rows:
    L.append(f"| {nm} | " + " | ".join(f"{mean(n, k):.2f}" for n in C) + " |")
ref = U[C["C_ens"]]
P = U[C["PLG (LightGBM)"]]
mc = []
for s in S:
    b = c = 0
    for d in ("AB", "BA"):
        y = ref[(d, "full", s)]["yt"]
        r, p = ref[(d, "full", s)]["clean"] == y, P[(d, "full", s)]["clean"] == y
        b += int(np.sum(r & ~p)); c += int(np.sum(~r & p))
    mc.append(f"s{s}: {b}/{c}, p={binomtest(c, b + c, 0.5).pvalue:.3g}")
L.append("\nMcNemar clean, C_ens vs PLG per seed (b = only C_ens right / c = only PLG right): " + "; ".join(mc))
L.append("Per-seed clean PLG: " + ", ".join(f"{M['PLG (LightGBM)'][s]['clean']:.2f}" for s in S))
if "MIX (C_ens+LGBM)" in C:
    X = U[C["MIX (C_ens+LGBM)"]]
    chk = all(np.array_equal(X[(d, "full", s)]["chk_ens"], ref[(d, "full", s)]["clean"]) for d in ("AB", "BA") for s in S)
    L.append(f"\nMIX: Ens part reproduces stored C_ens clean predictions: {chk}")
    mm = []
    for s in S:
        b = c = 0
        for d in ("AB", "BA"):
            y = ref[(d, "full", s)]["yt"]
            r, p = ref[(d, "full", s)]["clean"] == y, X[(d, "full", s)]["clean"] == y
            b += int(np.sum(r & ~p)); c += int(np.sum(~r & p))
        mm.append((b, c, binomtest(c, b + c, 0.5).pvalue))
    L.append("McNemar clean, C_ens vs MIX per seed (b = only C_ens right / c = only MIX right): "
             + "; ".join(f"s{s}: {b}/{c}, p={p:.3g}" for s, (b, c, p) in zip(S, mm)))
    n = "MIX (C_ens+LGBM)"
    d = lambda k: mean(n, k) - mean("C_ens", k)  # noqa: E731
    rule = {"m1": d("clean") >= -0.2 and sum(p < 0.05 and b > c for b, c, p in mm) <= 1,
            "m2": d("sit") >= -1 and d("stand") >= -1,
            "m3": d("lofo") >= 0.5 and min(d("U_" + f) for f in FAMS) >= -1,
            "m4": d("U_F6") >= -0.3}
    fails = [k for k, v in rule.items() if not v]
    L.append(f"\n**Addendum-8 verdict: {'ADOPT (m5 latency to check)' if not fails else 'not adopted'}**"
             + (f" (fails {', '.join(fails)})" if fails else ""))
t = "\n".join(L)
print(t)
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(t + "\n")
