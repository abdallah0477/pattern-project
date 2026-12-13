"""PREREG addendum 15: translator fallback T.  python tr.py [jobs]"""
import hashlib
import json
import os
import sys
import time

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from analyse import load  # noqa: E402
from corrupt import FAMS, KEEP, SEV, corrupt, ref_stats  # noqa: E402
from feat import base_offset  # noqa: E402
from prep import Prep  # noqa: E402
from t4h import HERE, LGX, RES, Custom, build_train, data, lg_spec, spec  # noqa: E402
from translator import NB, SIG, Translator, with_T  # noqa: E402

J = int(sys.argv[1]) if len(sys.argv) > 1 else 6
S = (0, 1, 2)
OUT = RES / "units" / "tr"


def one(direction, i):
    out = OUT / f"{direction.replace('->', '')}_s{i}.json"
    if out.exists():
        return json.loads(out.read_text())
    t0 = time.time()
    D = data()
    (Xs, ys), (Xt, yt) = (D["A"], D["B"]) if direction == "A->B" else (D["B"], D["A"])
    held_is_A = direction == "B->A"
    s0 = 12345 if direction == "A->B" else 12346
    rec, pkw, _ = spec("MIX2")
    Xa, ya = build_train(Xs, ys, rec, None, s0 + 1000 * i, held_is_A)
    prep = Prep(**pkw).fit(Xa, X_orig=Xs)
    Za = prep.transform(Xa)
    mix2 = Custom("MIX2", 2.0 ** -8, 42 + i).fit(Za, ya, Xa, Xs, ys, prep)
    cfg = dict(lg_spec("LG_m")[2]["lgx"])
    ch = json.loads((RES / "lg_cv.json").read_text())["LG_m"][direction.replace("->", "")]
    cfg["params"] = dict(cfg["params"], num_leaves=ch["num_leaves"], colsample_bytree=ch["colsample_bytree"])
    lgf = LGX(**cfg).fit(Xa, ya, Xs, prep, 42 + i)
    P = {"MIX2": lambda X: mix2.predict_raw(X, prep.transform(X)),
         "C_ens": lambda X: mix2.a.predict(prep.transform(X)),
         "LGf": lambda X: lgf.predict_raw(X)}
    ref = ref_stats(Xs)
    tr = Translator().fit(Xs, ys, base_offset(not held_is_A), ref)
    R = {"alpha": tr.alpha, "cv_loss": tr.cv_loss, "chk": {}, "switch": {}, "acc": {}, "r2": {}}
    # checks: clean predictions reproduce stored confirm-phase units
    clean = {m: P[m](Xt) for m in P}
    R["chk"] = {"MIX2": clean["MIX2"].tolist(), "C_ens": clean["C_ens"].tolist(), "LGf": clean["LGf"].tolist()}
    # (a) switch firing rates: clean and every F1-F5 level (all corruption seeds)
    base_t = base_offset(held_is_A)
    R["switch"]["clean"] = float(tr.switch(Xt).mean())
    for f in FAMS:
        for lv in range(len(SEV[f])):
            r = [float(tr.switch(corrupt(Xt, f, lv, sd + (500 if held_is_A else 0), ref, base_t)).mean())
                 for sd in range(100 + 10 * i, 106 + 10 * i)]
            R["switch"][f"{f}_l{lv}"] = max(r)
    # (iv) translator quality: per-class R^2 of reconstructed kept columns (held-out device, delivered cols 65-265)
    ytrue = (Xt - base_t)[:, KEEP] / ref["sd"][KEEP]
    yhat = tr.reconstruct(Xt)[:, KEEP] / ref["sd"][KEEP]
    for c in range(6):
        m = yt == c
        R["r2"][c] = float(1 - ((ytrue[m] - yhat[m]) ** 2).sum() / ((ytrue[m] - ytrue[m].mean(0)) ** 2).sum())
    # scenario Z_kappa
    mu_nb = Xs[:, NB].mean(0)
    for kap in (20, 5):
        rng = np.random.default_rng([2024, kap, i, int(held_is_A)])
        Z = Xt.copy()
        Z[:, KEEP] += kap * ref["sd"][KEEP] * rng.standard_normal((len(Xt), len(KEEP)))
        sets = {"delivered": (np.ones(len(Xt), bool), Z)}
        for k in range(2, 7):
            m = yt <= k - 1
            Zk = Z[m].copy()
            extra = np.sqrt(np.maximum(SIG[k - 1] ** 2 - SIG[yt[m]] ** 2, 0))[:, None]
            Zk[:, NB] += extra * rng.standard_normal((m.sum(), len(NB)))
            Zc = Z[m].copy()
            Zc[:, NB] = mu_nb + SIG[k - 1] * rng.standard_normal((m.sum(), len(NB)))
            sets[f"E{k}"] = (m, Zk)
            sets[f"E{k}ctrl"] = (m, Zc)
        for nm, (m, Xe) in sets.items():
            for mod, fn in P.items():
                p0 = fn(Xe)
                pT, sw = with_T(fn, tr, Xe)
                R["acc"][f"Z{kap}_{nm}_{mod}"] = float(np.mean(p0 == yt[m]) * 100)
                R["acc"][f"Z{kap}_{nm}_{mod}+T"] = float(np.mean(pT == yt[m]) * 100)
                R["acc"][f"Z{kap}_{nm}_sw"] = float(sw.mean())
                if nm == "delivered" and mod == "MIX2":
                    R["acc"][f"Z{kap}_delivered_MIX2+T_percls"] = [float(np.mean(pT[yt == c] == c) * 100) for c in range(6)]
    R["t"] = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(R))
    return R


def main():
    LOG = []

    def log(*a):
        t = " ".join(str(x) for x in a)
        print(t, flush=True)
        LOG.append(t)

    log(f"PREREG sha256 {hashlib.sha256((HERE / 'PREREG.md').read_bytes()).hexdigest()}")
    units = [(d, i) for i in S for d in ("A->B", "B->A")]
    res = dict(zip(units, Parallel(n_jobs=J)(delayed(one)(*u) for u in units)))
    UC = load("confirm")
    key = {"MIX2": ("MIX2", "ens"), "C_ens": ("C_ens", "ens"), "LGf": ("LG_m_cv", "ens")}
    chk = all(np.array_equal(np.array(res[(d, i)]["chk"][m]), UC[key[m]][(d.replace("->", ""), "full", i)]["clean"])
              for (d, i) in units for m in key)
    log(f"clean predictions reproduce stored confirm units (MIX2, C_ens, LGf): {chk}")
    log("alpha chosen: " + ", ".join(f"{d} s{i}: {res[(d, i)]['alpha']:.3g}" for d, i in units))
    sw = {k: max(res[u]["switch"][k] for u in units) for k in res[units[0]]["switch"]}
    log(f"\n(a) switch firing, max over units: clean {100 * sw['clean']:.3f} %; worst F1-F5 level "
        f"{max((v, k) for k, v in sw.items() if k != 'clean')[1]} {100 * max(v for k, v in sw.items() if k != 'clean'):.3f} %")
    log("    per family max: " + ", ".join(f"{f} {100 * max(v for k, v in sw.items() if k.startswith(f)):.2f} %" for f in FAMS))
    r2 = {c: np.mean([{str(k): v for k, v in res[u]["r2"].items()}[str(c)] for u in units]) for c in range(6)}
    log("(iv) translator R^2 by class (walk, up, down, sit, stand, lay; delivered noisy 65-265): "
        + ", ".join(f"{r2[c]:.3f}" for c in range(6)))
    A = lambda k: float(np.mean([res[u]["acc"][k] for u in units]))  # noqa: E731
    for kap in (20, 5):
        log(f"\n### Z_{kap}: kept columns + {kap} x training sd noise\n")
        log("| set | switch % | MIX2 | MIX2+T | C_ens | C_ens+T | LGf | LGf+T |\n|---|---|---|---|---|---|---|---|")
        for nm in ["delivered"] + [f"E{k}{c}" for k in range(2, 7) for c in ("", "ctrl")]:
            log(f"| {nm} | {100 * A(f'Z{kap}_{nm}_sw'):.1f} | " + " | ".join(
                f"{A(f'Z{kap}_{nm}_{m}'):.1f} | {A(f'Z{kap}_{nm}_{m}+T'):.1f}" for m in ("MIX2", "C_ens", "LGf")) + " |")
        pc = np.mean([res[u]["acc"][f"Z{kap}_delivered_MIX2+T_percls"] for u in units], 0)
        log(f"MIX2+T per-class recall, delivered (leak-contaminated): " + ", ".join(f"{x:.1f}" for x in pc))
    ga = 100 * sw["clean"] <= 0.5 and all(100 * v <= 1 for k, v in sw.items() if k != "clean")
    gb = A("Z20_E3_MIX2+T") >= A("Z20_E3_MIX2") + 10
    gc = A("Z20_E3_MIX2+T") >= A("Z20_E3ctrl_MIX2+T") + 10
    adopt = bool(ga and gb and gc)
    log(f"\nRule: (a) switch rates {ga}; (b) E3 MIX2+T {A('Z20_E3_MIX2+T'):.1f} >= MIX2 {A('Z20_E3_MIX2'):.1f} + 10: {gb}; "
        f"(c) >= control {A('Z20_E3ctrl_MIX2+T'):.1f} + 10: {gc} -> **{'MIX2+T ADOPTED' if adopt else 'T stays future work'}**")
    (RES / "tr.md").write_text("\n".join(LOG) + "\n")
    (RES / "tr.json").write_text(json.dumps({"adopt": adopt, "a": bool(ga), "b": bool(gb), "c": bool(gc), "switch": sw,
                                             "r2": r2}, indent=1))


if __name__ == "__main__":
    main()
