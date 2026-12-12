"""PREREG addendum 7: Pattern-repo LightGBM (cols 266-560) on the T4 confirmation protocol.
python lgbm_bench.py -> results/units/confirm/PLG__lgbm__*.npz, results/plg_extra.json"""
import json
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
import joblib  # noqa: E402
import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from t4h import FAMS, RES, ROOT, SEALED, SEV, base_offset, corrupt, data, ref_stats  # noqa: E402

sys.path.insert(0, str(ROOT / "pattern_lgbm"))
from har.model import build_model  # noqa: E402


def fit(X, y, rs):
    m = build_model()
    m.set_params(lgbm__random_state=rs)
    return m.fit(X, y)


def unit(direction, i):
    out = RES / "units" / "confirm" / f"PLG__lgbm__{direction.replace('->', '')}__full__s{i}.npz"
    D = data()
    (Xs, ys), (Xt, yt) = (D["A"], D["B"]) if direction == "A->B" else (D["B"], D["A"])
    held_is_A = direction == "B->A"
    t0 = time.time()
    m = fit(Xs, ys, 42 + i)
    t_fit = time.time() - t0
    ref, base = ref_stats(Xs), base_offset(held_is_A)
    res = {"clean": m.predict(Xt).astype(np.int8)}
    for f in FAMS + [SEALED]:
        for lv in range(len(SEV[f])):
            for sd in range(100 + 10 * i, 106 + 10 * i):
                Xc = corrupt(Xt, f, lv, sd + (500 if held_is_A else 0), ref, base)
                res[f"{f}_l{lv}_s{sd}"] = m.predict(Xc).astype(np.int8)
    # block checks: class-5 noise everywhere / flat block / whole 0-265 replaced
    rng = np.random.default_rng(7 + i)
    chk = {}
    for nm, fn in (("L2", lambda Z: Z + rng.standard_normal(Z.shape) * 5.0), ("flat", lambda Z: Z * 0 + Z.mean(0))):
        Xm = Xt.copy()
        Xm[:, 65:266] = fn(Xm[:, 65:266])
        chk[nm] = bool(np.array_equal(m.predict(Xm), res["clean"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, yt=yt.astype(np.int8), n_train=len(Xs), t_fit=t_fit, t_all=time.time() - t0, **res)
    return direction, i, chk


if __name__ == "__main__":
    D = data()
    X = np.vstack([D["A"][0], D["B"][0]])
    y = np.concatenate([D["A"][1], D["B"][1]])
    pk = joblib.load(ROOT / "pattern_lgbm" / "har_lgbm.pkl")
    same = bool(np.array_equal(fit(X, y, 42).predict(X), pk.predict(X)))
    print("recipe reproduces pickle:", same, flush=True)
    r = Parallel(n_jobs=6)(delayed(unit)(d, i) for i in (0, 1, 2) for d in ("A->B", "B->A"))
    # latency: single raw row -> predict, 1 thread, A->B model
    m = fit(D["A"][0], D["A"][1], 42)
    Xt = D["B"][0]
    for x in Xt[:20]:
        m.predict(x[None])
    ts = []
    for x in Xt[:300]:
        t = time.perf_counter()
        m.predict(x[None])
        ts.append(time.perf_counter() - t)
    extra = {"recipe_reproduces_pickle": same, "block_checks": {f"{d}_s{i}": c for d, i, c in r},
             "latency_ms": 1000 * float(np.median(ts))}
    print(json.dumps(extra, indent=1))
    (RES / "plg_extra.json").write_text(json.dumps(extra, indent=1))
