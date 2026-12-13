"""PREREG addendum 13: S7' then F8 opened once.  python lg_f8.py [jobs]"""
import json
import sys

import numpy as np
from joblib import Parallel, delayed

import lg_steps
from analyse import load
from lg_steps import LOG, gate, log, run
from t4h import RES, unit, units_for

J = int(sys.argv[1]) if len(sys.argv) > 1 else 14
lg_steps.JOBS = J
S = (0, 1, 2)
# ---- S7'
ref, cand = "LG_m_cv", "LG_m_cv_c15"
log(f"== S7' colsample 0.15 on the corrected base: {cand} vs {ref}")
run(cand)
ok, row, lat = gate(cand, ref)
LGF = cand if ok else ref
log(f"LGf = {LGF}")
# ---- F8 once
M = {"LG0": "LG0", "PLG": "PLGm", "C_ens": "C_ens", "MIX2": "MIX2", "LGf": LGF}
todo = [u for c in M.values() for u in units_for(c, "ens", "f8", S) if u[3] is None]
todo.sort(key=lambda u: u[0] not in ("C_ens", "MIX2"))           # slow SVM units first
log(f"\n== F8 opened once: {len(todo)} units")
list(Parallel(n_jobs=J)(delayed(unit)(*u) for u in todo))
U8, UC = load("f8"), load("confirm")
CONF = {"LG0": ("LG0", "ens"), "PLG": ("PLG", "lgbm"), "C_ens": ("C_ens", "ens"), "MIX2": ("MIX2", "ens"), "LGf": (LGF, "ens")}
res = {}
for nm, c in M.items():
    u = U8[(c, "ens")]
    chk = all(np.array_equal(u[(d, "full", s)]["clean"], UC[CONF[nm]][(d, "full", s)]["clean"]) for d in ("AB", "BA") for s in S)
    acc = {k: [] for k in ("all", "lowpass", "nonlin", "mixed")}
    cells = []
    for d in ("AB", "BA"):
        for s in S:
            v = u[(d, "full", s)]
            for k, p in v.items():
                if not k.startswith("F8_"):
                    continue
                a = 100 * np.mean(p == v["yt"])
                sd = int(k.split("_s")[1]) + (500 if d == "BA" else 0)
                acc["all"].append(a)
                acc[["lowpass", "nonlin", "mixed"][sd % 3]].append(a)
                cells.append(a)
    res[nm] = {k: float(np.mean(x)) for k, x in acc.items()} | {"p5": float(np.percentile(cells, 5)), "reproduces_confirm": chk}
L = ["| model | F8 overall | low-pass | nonlinearity | mixed windows | F8 p5 | clean reproduces |", "|---|---|---|---|---|---|---|"]
for nm, r in res.items():
    L.append(f"| {nm}{' (' + LGF + ')' if nm == 'LGf' else ''} | {r['all']:.2f} | {r['lowpass']:.2f} | {r['nonlin']:.2f} | "
             f"{r['mixed']:.2f} | {r['p5']:.1f} | {r['reproduces_confirm']} |")
v = res["LGf"]["all"] >= res["LG0"]["all"] - 0.3
L.append(f"\nRule: F8(LGf) {res['LGf']['all']:.2f} >= F8(LG0) {res['LG0']['all']:.2f} - 0.3 -> **{'ADOPT' if v else 'not adopted'}**")
for x in L:
    log(x)
(RES / "lg_f8.json").write_text(json.dumps({"LGf": LGF, "s7p_adopt": bool(ok), "f8": res, "adopt": bool(v)}, indent=1))
(RES / "lg_f8.md").write_text("\n".join(LOG) + "\n")
