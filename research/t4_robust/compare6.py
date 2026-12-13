"""Comparison table (descriptive): C_ens, C3inv, LGf, MIX2, RF1, K1 on clean, F1-F5' (LOFO), F6, p5, F10, K1 shortcut tests."""
import json
import numpy as np
import w16_analyse as w
from analyse import load, metrics
S = (0, 1, 2)
R = {}
for c in ("C_ens", "LG_m_cv", "MIX2", "RF1", "K1"):
    U, okc, oks = w.merged_ref(c)
    R[c] = ([metrics(U, s) for s in S], okc, oks, U)
W = load("w16")
R["C3inv"] = ([metrics(W[("C3inv", "ens")], s) for s in S], True, True, W[("C3inv", "ens")])
f10 = json.loads((w.RES / "w16_f10.json").read_text())
keys = ["clean", "sit", "stand", "U_F1", "U_F2", "U_F3", "U_F4", "U_F5", "U_F6", "lofo", "p5"]
print("| model | clean | sit | stand | calib F1 | geometry F2 | noise F3 | missing F4 | impulse F5' | F6 | mean F1-F5' | p5 | F10 |")
print("|---|" + "---|" * 12)
name = {"LG_m_cv": "LGf (LightGBM)"}
for c in ("C_ens", "C3inv", "LG_m_cv", "MIX2", "RF1", "K1"):
    M, okc, oks, U = R[c]
    v = [np.mean([m[k] for m in M]) for k in keys]
    print(f"| {name.get(c, c)} | " + " | ".join(f"{x:.2f}" if k in ("clean", "lofo") else f"{x:.1f}" for k, x in zip(keys, v))
          + f" | {f10[c]['F10']:.1f} |" if c in f10 else f"| {name.get(c, c)} | " + " | ".join(f"{x:.2f}" if k in ("clean", "lofo") else f"{x:.1f}" for k, x in zip(keys, v)) + " | n/a |")
    print(f"<!-- {c}: clean reproduces {okc}, spikes reproduce {oks} -->")
# K1 shortcut-broken tests
U = R["K1"][3]
for k in sorted({k for u in U.values() for k in u if k.startswith(("L1", "L2"))}):
    print(k, np.mean([100 * np.mean(u[k] == u["yt"]) for (d, h, s), u in U.items() if h == "full" and k in u]))
