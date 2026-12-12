"""PREREG addendum 3 analysis: sit/stand specialist variants vs C_ens ens.  python ss_analyse.py [out.md]"""
import sys
from pathlib import Path

import numpy as np

from analyse import FAMS, NAMES, load, metrics

U = load("confirm")
REF = U[("C_ens", "ens")]
SEEDS = (0, 1, 2)


def sscm(units, s):
    """sit<->stand confusions on clean, both directions."""
    n = 0
    for d in ("AB", "BA"):
        z = units[(d, "full", s)]
        y, p = z["yt"], z["clean"]
        n += int(np.sum((y == 3) & (p == 4)) + np.sum((y == 4) & (p == 3)))
    return n


# sanity: re-run of the base ensemble must reproduce the stored C_ens predictions
chk = U[("Cchk", "ens")]
same = all(np.array_equal(chk[k][f], REF[k][f]) for k in chk for f in chk[k] if f != "t_all")
print(f"Cchk reproduces C_ens ens exactly: {same}")

R = {s: metrics(REF, s) for s in SEEDS}
rows = []
for v in ("SS1", "SS1h", "SS2", "SS3"):
    M = {s: metrics(U[(v, "ens")], s) for s in SEEDS}
    mean = lambda D, k: float(np.mean([D[s][k] for s in SEEDS]))  # noqa: E731
    cm_v, cm_r = [sscm(U[(v, "ens")], s) for s in SEEDS], [sscm(REF, s) for s in SEEDS]
    s1 = mean(M, "clean") >= mean(R, "clean") + 0.2 and all(a < b for a, b in zip(cm_v, cm_r))
    s2 = mean(M, "sit") >= mean(R, "sit") - 1 and mean(M, "stand") >= mean(R, "stand") - 1
    s3 = mean(M, "lofo") >= mean(R, "lofo") - 0.3 and min(mean(M, "U_" + f) - mean(R, "U_" + f) for f in FAMS) >= -1
    s4 = mean(M, "U_F6") >= mean(R, "U_F6") - 0.3
    fails = "".join(k for k, ok in zip(("s1", "s2", "s3", "s4"), (s1, s2, s3, s4)) if not ok)
    verdict = ("ADOPT (latency pending)" if not fails else "not adopted") if v == "SS1" else "exploratory"
    us = " | ".join(f"{mean(M, 'U_' + f):.1f} ({mean(M, 'U_' + f) - mean(R, 'U_' + f):+.1f})" for f in FAMS + ["F6"])
    rows.append(f"| {v} | {mean(M, 'clean'):.2f} ({mean(M, 'clean') - mean(R, 'clean'):+.2f}) | "
                f"{'/'.join(map(str, cm_v))} vs {'/'.join(map(str, cm_r))} | {mean(M, 'sit'):.1f}/{mean(M, 'stand'):.1f} | "
                f"{us} | {mean(M, 'lofo'):.2f} ({mean(M, 'lofo') - mean(R, 'lofo'):+.2f}) | {verdict} | {fails} |")
ref_us = " | ".join(f"{np.mean([R[s]['U_' + f] for s in SEEDS]):.1f}" for f in FAMS + ["F6"])
hdr = ("| variant | clean | sit<->stand errors (seeds 0/1/2) | sit/stand recall | "
       + " | ".join(f"U {NAMES[f]}" for f in FAMS + ["F6"]) + " | LOFO mean | verdict | fails |")
ref = (f"| C_ens (ref) | {np.mean([R[s]['clean'] for s in SEEDS]):.2f} | {'/'.join(str(sscm(REF, s)) for s in SEEDS)} | "
       f"{np.mean([R[s]['sit'] for s in SEEDS]):.1f}/{np.mean([R[s]['stand'] for s in SEEDS]):.1f} | {ref_us} | "
       f"{np.mean([R[s]['lofo'] for s in SEEDS]):.2f} | ref | |")
txt = "\n".join([hdr, "|" + "---|" * (hdr.count("|") - 1), ref] + rows)
print(txt)
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(txt + "\n")
