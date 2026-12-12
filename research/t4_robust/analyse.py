"""Apply the PREREG.md metrics and decision rule.  python analyse.py screen|confirm [out.md]"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
FAMS = ["F1", "F2", "F3", "F4", "F5"]
NAMES = {"F1": "calib", "F2": "geometry", "F3": "noise", "F4": "missing", "F5": "impulse", "F6": "sealed"}
PRIMARY = ["E1", "E2", "E3", "E4", "E5", "E6"]


def load(phase):
    U = defaultdict(dict)                         # (cand, kind) -> {(dir, held, seed): npz}
    for p in sorted((HERE / "results" / "units" / phase).glob("*.npz")):
        if ".tmp" in p.name:
            continue
        c, k, d, h, s = p.stem.split("__")
        U[(c, k)][(d, h, int(s[1:]))] = dict(np.load(p))
    return U


def metrics(units, seed=0, lat=None):
    """Return dict of metrics for one (cand, kind) at one aug seed, or None if incomplete."""
    dirs = ("AB", "BA")
    full = {d: units.get((d, "full", seed)) for d in dirs}
    if any(v is None for v in full.values()):
        return None
    m = {}
    yt = {d: full[d]["yt"] for d in dirs}
    m["_clean_ok"] = np.concatenate([full[d]["clean"] == yt[d] for d in dirs])
    m["clean"] = 100 * np.mean([np.mean(full[d]["clean"] == yt[d]) for d in dirs])
    for cls, nm in ((3, "sit"), (4, "stand")):
        m[nm] = 100 * np.mean(np.concatenate([full[d]["clean"][yt[d] == cls] == cls for d in dirs]))
    cells = []
    for f in FAMS + ["F6"]:
        accs_u, accs_s = [], []
        for d in dirs:
            src = units.get((d, f, seed), full[d])
            if f not in ("F6",) and (d, f, seed) not in units and any(h == f for (_, h, _) in units):
                return None                       # LOFO unit still running
            accs_u += [100 * np.mean(v == yt[d]) for k, v in src.items() if k.startswith(f + "_")]
            accs_s += [100 * np.mean(v == yt[d]) for k, v in full[d].items() if k.startswith(f + "_")]
        if not accs_u:
            continue
        m["U_" + f] = float(np.mean(accs_u))
        m["S_" + f] = float(np.mean(accs_s))
        if f != "F6":
            cells += accs_u
    m["lofo"] = float(np.mean([m["U_" + f] for f in FAMS]))
    m["seen"] = float(np.mean([m["S_" + f] for f in FAMS]))
    m["p5"] = float(np.percentile(cells, 5))
    m["lat"] = lat
    return m


def verdict(m, r, confirm=False):
    b = int(np.sum(r["_clean_ok"] & ~m["_clean_ok"]))
    c = int(np.sum(~r["_clean_ok"] & m["_clean_ok"]))
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    A = (m["clean"] >= r["clean"] - 0.3) or p >= 0.05
    B = m["lofo"] >= r["lofo"] + 1.0
    C = min(m["U_" + f] - r["U_" + f] for f in FAMS) >= -1.0
    D = m["sit"] >= r["sit"] - 1.0 and m["stand"] >= r["stand"] - 1.0
    E = m["lat"] is None or m["lat"] <= 10.0
    F = (not confirm) or ("U_F6" not in m) or m["U_F6"] >= r["U_F6"] - 0.3
    seen = m["seen"] >= r["seen"] + 1.0 and m["lofo"] >= r["lofo"] - 0.3
    if A and B and C and D and E and F:
        v = "ADOPT"
    elif A and C and D and E and F and seen:
        v = "ADOPT-S"
    elif A and C and D:
        v = "EQUIV"
    else:
        v = "WORSE"
    fails = "".join(k for k, ok in zip("abcdef", (A, B, C, D, E, F)) if not ok)
    return v, f"{b}/{c}, p={p:.3f}", fails


def table(phase, seeds=(0,)):
    U = load(phase)
    lat = json.loads((HERE / "results" / "latency.json").read_text()) if (HERE / "results" / "latency.json").exists() else {}
    rows = []
    for (c, k), units in sorted(U.items(), key=lambda t: (t[0][1], t[0][0] != "R0", t[0][0])):
        ref_kind = "svm" if k == "sub" else k
        for s in seeds:
            m = metrics(units, s, lat.get(f"{c}__{k}"))
            r = metrics(U.get(("R0", ref_kind), {}), s, lat.get(f"R0__{ref_kind}"))
            if m is None or r is None:
                continue
            v, mc, fails = ("ref", "—", "") if c == "R0" else verdict(m, r, phase == "confirm")
            rows.append((c, k, s, m, r, v, mc, fails))
    return rows


def fmt(rows, with_f6=False):
    fams = FAMS + (["F6"] if with_f6 else [])
    h = ("| cand | model | seed | clean | McNemar b/c | sit/stand | " + " | ".join(f"U {NAMES[f]}" for f in fams)
         + " | LOFO mean | p5 | seen mean | lat ms | verdict | fails |")
    out = [h, "|" + "---|" * (h.count("|") - 1)]
    for c, k, s, m, r, v, mc, fails in rows:
        us = " | ".join(f"{m['U_' + f]:.1f}" + ("" if c == "R0" else f" ({m['U_' + f] - r['U_' + f]:+.1f})") for f in fams)
        lat = f"{m['lat']:.2f}" if m["lat"] is not None else "–"
        out.append(f"| {c} | {k} | {s} | {m['clean']:.2f} | {mc} | {m['sit']:.1f}/{m['stand']:.1f} | {us} | "
                   f"{m['lofo']:.2f}" + ("" if c == "R0" else f" ({m['lofo'] - r['lofo']:+.2f})") +
                   f" | {m['p5']:.1f} | {m['seen']:.2f} | {lat} | **{v}** | {fails} |")
    return "\n".join(out)


if __name__ == "__main__":
    phase = sys.argv[1]
    seeds = (0,) if phase == "screen" else (0, 1, 2)
    rows = table(phase, seeds)
    txt = fmt(rows, with_f6=phase == "confirm")
    print(txt)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(txt + "\n")
