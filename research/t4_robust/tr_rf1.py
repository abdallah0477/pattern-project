"""PREREG addendum 15 addition: RF1 with / without T on the same sets (descriptive).  python tr_rf1.py [jobs]"""
import json
import os
import sys

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from analyse import load  # noqa: E402
from corrupt import KEEP, ref_stats  # noqa: E402
from feat import base_offset  # noqa: E402
from prep import Prep  # noqa: E402
from t4h import RES, build_train, data, make_model, spec  # noqa: E402
from translator import NB, SIG, Translator, with_T  # noqa: E402

J = int(sys.argv[1]) if len(sys.argv) > 1 else 6
OUT = RES / "units" / "tr_rf1"


def one(direction, i):
    out = OUT / f"{direction.replace('->', '')}_s{i}.json"
    if out.exists():
        return json.loads(out.read_text())
    D = data()
    (Xs, ys), (Xt, yt) = (D["A"], D["B"]) if direction == "A->B" else (D["B"], D["A"])
    held_is_A = direction == "B->A"
    s0 = 12345 if direction == "A->B" else 12346
    rec, pkw, ex = spec("RF1")
    Xa, ya = build_train(Xs, ys, rec, None, s0 + 1000 * i, held_is_A)
    prep = Prep(**pkw).fit(Xa, X_orig=Xs)
    Za = prep.transform(Xa)
    m = make_model("ens", prep, 2.0 ** -8 * 360 / Za.shape[1]).fit(Za, ya)
    fn = lambda X: m.predict(prep.transform(X))  # noqa: E731
    ref = ref_stats(Xs)
    tr = Translator().fit(Xs, ys, base_offset(not held_is_A), ref)
    R = {"chk": fn(Xt).tolist(), "acc": {}}
    mu_nb = Xs[:, NB].mean(0)
    for kap in (20, 5):                       # identical draws to tr.py
        rng = np.random.default_rng([2024, kap, i, int(held_is_A)])
        Z = Xt.copy()
        Z[:, KEEP] += kap * ref["sd"][KEEP] * rng.standard_normal((len(Xt), len(KEEP)))
        sets = {"delivered": (np.ones(len(Xt), bool), Z)}
        for k in range(2, 7):
            mk = yt <= k - 1
            Zk = Z[mk].copy()
            extra = np.sqrt(np.maximum(SIG[k - 1] ** 2 - SIG[yt[mk]] ** 2, 0))[:, None]
            Zk[:, NB] += extra * rng.standard_normal((mk.sum(), len(NB)))
            Zc = Z[mk].copy()
            Zc[:, NB] = mu_nb + SIG[k - 1] * rng.standard_normal((mk.sum(), len(NB)))
            sets[f"E{k}"] = (mk, Zk)
            sets[f"E{k}ctrl"] = (mk, Zc)
        for nm, (mk, Xe) in sets.items():
            pT, sw = with_T(fn, tr, Xe)
            R["acc"][f"Z{kap}_{nm}_RF1"] = float(np.mean(fn(Xe) == yt[mk]) * 100)
            R["acc"][f"Z{kap}_{nm}_RF1+T"] = float(np.mean(pT == yt[mk]) * 100)
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(R))
    return R


units = [(d, i) for i in (0, 1, 2) for d in ("A->B", "B->A")]
res = dict(zip(units, Parallel(n_jobs=J)(delayed(one)(*u) for u in units)))
UC = load("confirm")[("RF1", "ens")]
chk = all(np.array_equal(np.array(res[(d, i)]["chk"]), UC[(d.replace("->", ""), "full", i)]["clean"]) for d, i in units)
L = [f"RF1 clean predictions reproduce stored confirm units: {chk}"]
A = lambda k: float(np.mean([res[u]["acc"][k] for u in units]))  # noqa: E731
for kap in (20, 5):
    L.append(f"\n### Z_{kap} RF1\n\n| set | RF1 | RF1+T |\n|---|---|---|")
    for nm in ["delivered"] + [f"E{k}{c}" for k in range(2, 7) for c in ("", "ctrl")]:
        L.append(f"| {nm} | {A(f'Z{kap}_{nm}_RF1'):.1f} | {A(f'Z{kap}_{nm}_RF1+T'):.1f} |")
print("\n".join(L))
(RES / "tr_rf1.md").write_text("\n".join(L) + "\n")
