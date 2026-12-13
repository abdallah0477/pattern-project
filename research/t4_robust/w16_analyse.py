"""PREREG addendum 16: (B) F5'/F7' re-score tables, (D) gate of C3inv / C3spec vs C_ens (F5' for both), (E) choice.
python w16_analyse.py   -> results/w16.md, results/w16.json   (F10 is opened by w16_f10.py, after this)"""
import hashlib
import json
import os
import sys
import time

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

from analyse import FAMS, load, metrics  # noqa: E402
from t4h import HERE, RES, Ens3, build_train, data, spec, svm_proba  # noqa: E402
from prep import Prep  # noqa: E402

sys.path.insert(0, str(HERE.parents[1]))
from src.runtime import NumpyXGBScorer  # noqa: E402

S = (0, 1, 2)
DIRS = ("AB", "BA")
CLS = ["walk", "up", "down", "sit", "stand", "lay"]
LOG = []


def log(*a):
    t = " ".join(str(x) for x in a)
    print(t, flush=True)
    LOG.append(t)


def eff_kind(d, key):
    return (int(key.split("_s")[1]) + (500 if d == "BA" else 0)) % 3


def merged_ref(cand, kind="ens"):
    """confirm units with F5 replaced by the corrected F5' (and F7' added) from phase 'fix'; checks reproduction."""
    C, F = load("confirm")[(cand, kind)], load("fix")[(cand, kind)]
    out, ok_clean, ok_spk = {}, True, True
    for key, u in C.items():
        u = dict(u)
        d, h, s = key
        if h == "full":
            fx = F[key]
            ok_clean &= np.array_equal(fx["clean"], u["clean"])
            for k, v in fx.items():
                if k.startswith("F5_") and eff_kind(d, k) == 0:
                    ok_spk &= np.array_equal(v, u[k])
            u = {k: v for k, v in u.items() if not k.startswith("F5_")}
            u.update({k: v for k, v in fx.items() if k.startswith(("F5_", "F7_"))})
        out[key] = u
    return out, ok_clean, ok_spk


def fam_table(units, fam, label):
    """mean accuracy and per-class recall per (level, kind), full models, all seeds/directions."""
    acc = {}
    for (d, h, s), u in units.items():
        if h != "full":
            continue
        yt = u["yt"]
        for k, v in u.items():
            if k.startswith(fam + "_"):
                lv = int(k.split("_")[1][1:])
                acc.setdefault((lv, eff_kind(d, k)), []).append(
                    [100 * np.mean(v == yt)] + [100 * np.mean(v[yt == c] == c) for c in range(6)])
    return {key: np.mean(v, 0) for key, v in sorted(acc.items())}


def mcnemar(a_ok, b_ok):
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    return b, c, (binomtest(b, b + c).pvalue if b + c else 1.0)


def latency(cand):
    """median ms per row: prep(s) + SVM + numpy-tree XGB(s); fitted on device A (seed 12345), 300 device-B rows."""
    rec, pkw, ex = spec(cand)
    D = data()
    Xs, ys = D["A"]
    Xa, ya = build_train(Xs, ys, rec, None, 12345, False)
    prep = Prep(**pkw).fit(Xa, X_orig=Xs)
    Za = prep.transform(Xa)
    m = Ens3(2.0 ** -8, ex["ens3"]).fit(Za, ya, Xa, Xs) if "ens3" in ex else None
    from t4h import Ens
    ens = m.ens if m else Ens(2.0 ** -8).fit(Za, ya)
    x1 = NumpyXGBScorer(ens.xgb.m.get_booster(), 500, None)
    x3 = NumpyXGBScorer(m.x3.m.get_booster(), 500, None) if m else None
    Xt = D["B"][0][:300]

    def one(x):
        z = prep.transform(x)
        p = 0.5 * svm_proba(ens.svm, z) + 0.5 * x1(z)
        if m:
            p = (2 * p + x3(m.feats(x, z))) / 3
        return p.argmax(1)

    one(Xt[:1])
    ts = []
    for r in range(len(Xt)):
        t0 = time.perf_counter()
        one(Xt[r:r + 1])
        ts.append(1000 * (time.perf_counter() - t0))
    return float(np.median(ts))


def main():
    log(f"PREREG sha256 {hashlib.sha256((HERE / 'PREREG.md').read_bytes()).hexdigest()}")
    log(f"corrupt.py sha256 {hashlib.sha256((HERE / 'corrupt.py').read_bytes()).hexdigest()}")
    # ---------------- (B) re-score
    log("\n## (B) F5' / F7' re-score (corrected generator)\n")
    refs = {}
    for c in ("C_ens", "R0", "MIX2", "LG_m_cv"):
        refs[c], okc, oks = merged_ref(c)
        log(f"{c}: clean reproduces confirm units {okc}; F5 spikes (kind 0) reproduce exactly {oks}")
    KN = {"F5": ["spikes", "stuck", "saturation"], "F7": ["sensor dropout", "quantization", "per-row gain"]}
    for fam in ("F5", "F7"):
        log(f"\n### {fam}' accuracy by level and sub-kind (all seeds, both directions; recall walk/up/down/sit/stand/lay)\n")
        log("| level | kind | " + " | ".join(refs) + " | C_ens recall |\n|---|---|" + "---|" * (len(refs) + 1))
        T = {c: fam_table(refs[c], fam, c) for c in refs}
        for key in T["C_ens"]:
            log(f"| {key[0]} | {KN[fam][key[1]]} | " + " | ".join(f"{T[c][key][0]:.1f}" for c in refs)
                + " | " + "/".join(f"{x:.0f}" for x in T["C_ens"][key][1:]) + " |")
        log(f"| mean | | " + " | ".join(f"{np.mean([v[0] for v in T[c].values()]):.1f}" for c in refs) + " | |")
    # ---------------- (D) gate
    log("\n## (D) gate vs C_ens (F5' for both; LOFO F1/F3)\n")
    W = load("w16")
    R = {s: metrics(refs["C_ens"], s) for s in S}
    out = {}
    lat_ref = latency("C_ens")
    for cand in ("C3inv", "C3spec"):
        U = W.get((cand, "ens"), {})
        M = {s: metrics(U, s) for s in S}
        if any(v is None for v in M.values()):
            log(f"{cand}: incomplete units")
            continue
        chk = all(np.array_equal(U[(d, "full", s)]["chk_ens"], refs["C_ens"][(d, "full", s)]["clean"]) for d in DIRS for s in S)
        leak = all(np.array_equal(U[(d, "full", s)]["lk_" + nm], U[(d, "full", s)]["clean"])
                   for d in DIRS for s in S for nm in ("flat", "noise", "nan"))
        mc = [mcnemar(R[s]["_clean_ok"], M[s]["_clean_ok"]) for s in S]
        avg = lambda D, k: float(np.mean([D[s][k] for s in S]))  # noqa: E731
        lat = latency(cand)
        famd = {f: avg(M, "U_" + f) - avg(R, "U_" + f) for f in FAMS}
        g = {
            "clean": avg(M, "clean") >= avg(R, "clean") - 0.2 and sum(b > c and p < 0.05 for b, c, p in mc) <= 1,
            "sit/stand": avg(M, "sit") >= avg(R, "sit") - 1 and avg(M, "stand") >= avg(R, "stand") - 1,
            "mean F1-F5'": avg(M, "lofo") >= avg(R, "lofo") + 0.3 and min(famd.values()) >= -1,
            "p5": avg(M, "p5") >= avg(R, "p5"),
            "latency": lat <= 10,
            "leak": leak,
            "members reproduce C_ens": chk,
        }
        log(f"### {cand}\n")
        log("| | clean | sit | stand | " + " | ".join(f"U {f}" for f in FAMS) + " | mean F1-F5' | p5 | F6 | lat ms |")
        log("|---|" + "---|" * (9 + len(FAMS) - 1))
        for nm, D, la in (("C_ens", R, lat_ref), (cand, M, lat)):
            log(f"| {nm} | {avg(D, 'clean'):.2f} | {avg(D, 'sit'):.1f} | {avg(D, 'stand'):.1f} | "
                + " | ".join(f"{avg(D, 'U_' + f):.1f}" for f in FAMS)
                + f" | {avg(D, 'lofo'):.2f} | {avg(D, 'p5'):.1f} | {avg(D, 'U_F6'):.1f} | {la:.2f} |")
        f7 = {nm: np.mean([v[0] for v in fam_table(D, "F7", nm).values()]) for nm, D in (("C_ens", refs["C_ens"]), (cand, U))}
        log(f"\nMcNemar C_ens-only / {cand}-only per seed: " + "; ".join(f"{b}/{c} p={p:.3f}" for b, c, p in mc))
        log(f"F7' (descriptive): C_ens {f7['C_ens']:.2f}, {cand} {f7[cand]:.2f}")
        log("Gate: " + ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in g.items()))
        passed = all(g.values())
        log(f"**{cand}: {'PASSES' if passed else 'FAILS'} the gate**\n")
        out[cand] = {"pass": passed, "gate": g, "lofo": avg(M, "lofo"), "lat": lat}
    ps = [c for c in out if out[c]["pass"]]
    choice = max(ps, key=lambda c: out[c]["lofo"]) if ps else None
    log(f"(E) choice: {choice or 'none passes; F10 opened for both as report only'}")
    (RES / "w16.md").write_text("\n".join(LOG) + "\n")
    (RES / "w16.json").write_text(json.dumps({"choice": choice, "cands": {c: {"pass": bool(v["pass"]), "lofo": v["lofo"],
                                   "lat": v["lat"], "gate": {k: bool(x) for k, x in v["gate"].items()}} for c, v in out.items()},
                                   "lat_C_ens": lat_ref}, indent=1))


if __name__ == "__main__":
    main()
