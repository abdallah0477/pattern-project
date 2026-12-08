"""Compare window widths for the P3e preprocessing (results from t2_width_run.py).

Run: python research/t2_width/compare_widths.py
Reads research/t2_width/w{10,20,30,40}/results.json, writes research/t2_width/width_comparison.md.
McNemar (exact binomial, two-sided) compares each width with width 20 on the clean held-out device.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "Student_Release_v2"
y = {d: pd.read_csv(DATA / f"Device_{d}" / "train_data.csv")["target"].to_numpy(int) for d in "AB"}
TRUE = {"A->B": y["B"], "B->A": y["A"]}
SCEN = ["S1_phys", "S2_grp", "S2_win", "S3_grp", "S3_win", "S4_blk"]
CLS = ["walk", "up", "down", "sit", "stand", "lay"]

R = {}
for w in (10, 20, 30, 40):
    f = HERE / f"w{w}" / "results.json"
    if not f.exists():
        print(f"missing {f}"); continue
    J = json.load(open(f))
    for r in J["results"]:
        R[(w, r["pipeline"], r["model"], r["dir"])] = r
    R[(w, "_groups")] = J["n_groups_win"]

widths = sorted({k[0] for k in R})
lines = ["# Window-width comparison (P3e pipeline)", "",
         "Clean = cross-device accuracy (%), average of A→B and B→A. Stress = mean / worst over 6 scenarios × 20 seeds × 2 directions.",
         "McNemar p = exact two-sided test vs width 20 on clean predictions (both directions pooled).", ""]

def acc(r):
    return 100 * r["clean"]

for pipe in ("P3e P1d + aug", "P1d std win (med/std)"):
    for model in ("HGB", "LR C=0.1"):
        lines += [f"## {pipe} + {model}", "",
                  "| width | windows | clean A→B | clean B→A | clean avg | stress mean | stress worst | McNemar vs 20 (b/c, p) | " + " | ".join(f"recall {c}" for c in CLS) + " |",
                  "|" + "---|" * (8 + len(CLS))]
        for w in widths:
            rr = {d: R.get((w, pipe, model, d)) for d in ("A->B", "B->A")}
            if None in rr.values():
                continue
            allv = np.concatenate([np.concatenate([rr[d][s] for s in SCEN]) for d in rr])
            pred = np.concatenate([np.array(rr[d]["pred_clean"]) for d in ("A->B", "B->A")])
            true = np.concatenate([TRUE[d] for d in ("A->B", "B->A")])
            rec = [100 * np.mean(pred[true == c] == c) for c in range(6)]
            mc = "—"
            ref = {d: R.get((20, pipe, model, d)) for d in ("A->B", "B->A")}
            if w != 20 and None not in ref.values():
                pr = np.concatenate([np.array(ref[d]["pred_clean"]) for d in ("A->B", "B->A")])
                b = int(np.sum((pred == true) & (pr != true)))   # this width right, w20 wrong
                c = int(np.sum((pred != true) & (pr == true)))   # this width wrong, w20 right
                p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
                mc = f"{b}/{c}, p={p:.3f}"
            lines.append(f"| {w} | {R[(w, '_groups')]} | {acc(rr['A->B']):.2f} | {acc(rr['B->A']):.2f} | "
                         f"{(acc(rr['A->B']) + acc(rr['B->A'])) / 2:.2f} | {100 * allv.mean():.2f} | {100 * allv.min():.2f} | {mc} | "
                         + " | ".join(f"{v:.1f}" for v in rec) + " |")
        lines.append("")

out = HERE / "width_comparison.md"
out.write_text("\n".join(lines))
print("\n".join(lines))
