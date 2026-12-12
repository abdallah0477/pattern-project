"""PREREG addenda 4 + 5: ridge rebuild (RF1) and keeping cols 65-265 (K1) vs C_ens ens.
python rf_analyse.py [out.md]"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from analyse import FAMS, NAMES, load, metrics

U = load("confirm")
REF = U[("C_ens", "ens")]
SEEDS = (0, 1, 2)
mean = lambda D, k: float(np.mean([D[s][k] for s in SEEDS]))  # noqa: E731

# 0. the C_ens re-run after the code change must reproduce the stored C_ens predictions
if ("Cchk2", "ens") in U:
    chk = U[("Cchk2", "ens")]
    same = all(np.array_equal(chk[k][f], REF[k][f]) for k in chk for f in chk[k] if f not in ("t_all", "t_fit"))
    print(f"Cchk2 reproduces C_ens ens exactly: {same}")


def mcnemar(units, s):
    """exact McNemar vs C_ens on clean rows, both directions pooled. b = ref right / cand wrong, c = ref wrong / cand right."""
    b = c = 0
    for d in ("AB", "BA"):
        y = REF[(d, "full", s)]["yt"]
        r, p = REF[(d, "full", s)]["clean"] == y, units[(d, "full", s)]["clean"] == y
        b += int(np.sum(r & ~p))
        c += int(np.sum(~r & p))
    return b, c, binomtest(c, b + c, 0.5).pvalue if b + c else 1.0


def sscm(units, s):
    return sum(int(np.sum((units[(d, "full", s)]["yt"] == 3) & (units[(d, "full", s)]["clean"] == 4))
                   + np.sum((units[(d, "full", s)]["yt"] == 4) & (units[(d, "full", s)]["clean"] == 3))) for d in ("AB", "BA"))


def acc_keys(units, s, prefix, held=None):
    """mean accuracy over keys starting with prefix, from the LOFO unit if it exists, else the full model."""
    out = []
    for d in ("AB", "BA"):
        src = units.get((d, held, s), units[(d, "full", s)]) if held else units[(d, "full", s)]
        y = src["yt"]
        out += [100 * np.mean(v == y) for k, v in src.items() if k.startswith(prefix)]
    return float(np.mean(out)) if out else float("nan")


R = {s: metrics(REF, s) for s in SEEDS}
lines = []
for cand in ("RF1", "K1"):
    if (cand, "ens") not in U:
        continue
    V = U[(cand, "ens")]
    M = {s: metrics(V, s) for s in SEEDS}
    if any(m is None for m in M.values()):
        print(f"{cand}: incomplete")
        continue
    mc = [mcnemar(V, s) for s in SEEDS]
    d = lambda k: mean(M, k) - mean(R, k)  # noqa: E731
    lines.append(f"\n### {cand} vs C_ens (ens, 3 aug seeds, both directions)\n")
    lines.append("| metric | C_ens | " + cand + " | diff |\n|---|---|---|---|")
    for k, nm in [("clean", "clean"), ("sit", "sit recall"), ("stand", "stand recall")] + \
                 [("U_" + f, f"U {NAMES[f]}") for f in FAMS + ["F6"]] + [("lofo", "LOFO mean"), ("p5", "p5")]:
        lines.append(f"| {nm} | {mean(R, k):.2f} | {mean(M, k):.2f} | {d(k):+.2f} |")
    lines.append(f"| sit<->stand errors (seeds) | {'/'.join(str(sscm(REF, s)) for s in SEEDS)} | "
                 f"{'/'.join(str(sscm(V, s)) for s in SEEDS)} | |")
    lines.append("\nMcNemar per seed (b = only C_ens right, c = only " + cand + " right): "
                 + "; ".join(f"s{s}: {b}/{c}, p={p:.3g}" for s, (b, c, p) in zip(SEEDS, mc)))
    lines.append("Per-seed clean: " + ", ".join(f"{M[s]['clean']:.2f} (ref {R[s]['clean']:.2f})" for s in SEEDS))
    if cand == "RF1":
        r1 = d("clean") >= 0.2 and sum(p < 0.05 and c > b for b, c, p in mc) >= 2
        r2 = d("sit") >= -1 and d("stand") >= -1
        r3 = d("lofo") >= -0.3 and min(d("U_" + f) for f in FAMS) >= -1
        r4 = d("U_F6") >= -0.3
        fails = "".join(k for k, ok in zip(("r1", "r2", "r3", "r4"), (r1, r2, r3, r4)) if not ok)
        lines.append(f"\n**Addendum-4 verdict: {'ADOPT (latency r5 to check)' if not fails else 'not adopted'}**"
                     + (f" (fails {fails})" if fails else ""))
    if cand == "K1":
        lines.append("\nShortcut-break tests on the clean held-out device (full model):\n")
        lines.append("| test | C_ens (never reads 65-265) | K1 | K1 drop vs its clean |\n|---|---|---|---|")
        kc = mean(M, "clean")
        for t, nm in (("L1_", "L1: wrong class's noise level (5 derangements)"), ("L2", "L2: all rows at class-5 level")):
            v = float(np.mean([acc_keys(V, s, t) for s in SEEDS]))
            lines.append(f"| {nm} | {mean(R, 'clean'):.2f} | {v:.2f} | {v - kc:+.2f} |")
        lines.append("\nCorruption also applied to cols 65-265 (K1 only; C_ens is unaffected by those columns):\n")
        lines.append("| family | C_ens U | K1 U, block untouched | K1 U, block corrupted too |\n|---|---|---|---|")
        for f in ("F3", "F4", "F5"):
            xb = float(np.mean([acc_keys(V, s, "X" + f + "_", f) for s in SEEDS]))
            lines.append(f"| {NAMES[f]} | {mean(R, 'U_' + f):.2f} | {mean(M, 'U_' + f):.2f} | {xb:.2f} |")
        # LOFO mean with the corrupted-block variants substituted for F3-F5
        alt = [mean(M, "U_F1"), mean(M, "U_F2")] + [float(np.mean([acc_keys(V, s, "X" + f + "_", f) for s in SEEDS]))
                                                      for f in ("F3", "F4", "F5")]
        lines.append(f"\nK1 LOFO mean with F3-F5 hitting the block too: {np.mean(alt):.2f} (C_ens {mean(R, 'lofo'):.2f})")
txt = "\n".join(lines)
print(txt)
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(txt + "\n")
