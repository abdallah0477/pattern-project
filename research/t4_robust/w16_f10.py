"""PREREG addendum 16 (E): open sealed F10 ONCE for the chosen candidate (both if none passed), C_ens and MIX2.
Requires results/w16.json (written by w16_analyse.py). python w16_f10.py [jobs] -> results/w16_f10.md"""
import hashlib
import json
import os
import sys

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from analyse import load  # noqa: E402
from t4h import HERE, RES, unit  # noqa: E402

J = int(sys.argv[1]) if len(sys.argv) > 1 else 6
S = (0, 1, 2)
W = json.loads((RES / "w16.json").read_text())
cands = [W["choice"]] if W["choice"] else list(W["cands"])
models = cands + ["C_ens", "MIX2"]
LOG = []


def log(*a):
    t = " ".join(str(x) for x in a)
    print(t, flush=True)
    LOG.append(t)


log(f"PREREG sha256 {hashlib.sha256((HERE / 'PREREG.md').read_bytes()).hexdigest()}")
log(f"corrupt.py sha256 {hashlib.sha256((HERE / 'corrupt.py').read_bytes()).hexdigest()}")
todo = [(c, "ens", d, None, i, "f10") for c in models for i in S for d in ("A->B", "B->A")]
list(Parallel(n_jobs=J)(delayed(unit)(*u) for u in todo))
U = load("f10")
KN = ["compound", "single-sensor geometry", "soft compression"]
res = {}
for c in models:
    cells = {}
    clean = []
    for (d, h, s), u in U[(c, "ens")].items():
        yt = u["yt"]
        clean.append(100 * np.mean(u["clean"] == yt))
        for k, v in u.items():
            if k.startswith("F10_"):
                kind = (int(k.split("_s")[1]) + (500 if d == "BA" else 0)) % 3
                cells.setdefault(kind, []).append(100 * np.mean(v == yt))
    allc = [x for v in cells.values() for x in v]
    res[c] = {"F10": float(np.mean(allc)), "p5": float(np.percentile(allc, 5)),
              **{KN[k]: float(np.mean(v)) for k, v in sorted(cells.items())}, "clean": float(np.mean(clean))}
log("\n| model | clean (check) | F10 | " + " | ".join(KN) + " | p5 |\n|---|---|---|---|---|---|---|")
for c in models:
    r = res[c]
    log(f"| {c} | {r['clean']:.2f} | {r['F10']:.2f} | " + " | ".join(f"{r[k]:.1f}" for k in KN) + f" | {r['p5']:.1f} |")
if W["choice"]:
    ok = res[W["choice"]]["F10"] >= res["C_ens"]["F10"] - 0.3
    log(f"\nRule: F10({W['choice']}) {res[W['choice']]['F10']:.2f} >= F10(C_ens) {res['C_ens']['F10']:.2f} - 0.3: {ok} "
        f"-> **{W['choice'] + ' ADOPTED (replaces C_ens)' if ok else 'C_ens stays'}**")
else:
    log("\nNo candidate passed the gate: F10 is report only; C_ens stays.")
(RES / "w16_f10.md").write_text("\n".join(LOG) + "\n")
(RES / "w16_f10.json").write_text(json.dumps(res, indent=1))
