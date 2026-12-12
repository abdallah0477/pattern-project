"""PREREG addendum 6: K1 on a block with no class-dependent noise (N0a flat, N0b ridge rebuild).
python nonoise.py  -> results/nonoise.json"""
import json
import os

THREADS = os.environ.get("UNIT_THREADS", "2")
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = THREADS
os.environ["XGB_THREADS"] = THREADS

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from t4h import COMBOS, RES, build_train, data, make_model  # noqa: E402
from prep import Prep  # noqa: E402
from src.preprocess import kept_columns  # noqa: E402

CLEAN = kept_columns()


def ofix(X):
    X = X.copy()
    X[:, 15:136] -= np.median(X[:, 15:65], 1, keepdims=True)
    return X


def with_block(Xt, T):
    """put offset-fixed block values T (n, 201) into raw rows, re-adding the row's offset on cols 65-135."""
    X = Xt.copy()
    X[:, 65:266] = T
    X[:, 65:136] += np.median(Xt[:, 15:65], 1, keepdims=True)
    return X


def run(direction, i):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    D = data()
    (Xs, ys), (Xt, yt) = (D["A"], D["B"]) if direction == "A->B" else (D["B"], D["A"])
    recipe, pkw, extra = COMBOS["K1"]
    s0 = 12345 if direction == "A->B" else 12346
    Xa, ya = build_train(Xs, ys, recipe, None, s0 + 1000 * i, direction == "B->A")
    prep = Prep(**pkw).fit(Xa, X_orig=Xs)
    Za = prep.transform(Xa)
    model = make_model("ens", prep, 2.0 ** -8 * 360 / Za.shape[1]).fit(Za, ya)
    Ts = ofix(Xs)[:, 65:266]
    rid = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(ofix(Xs)[:, CLEAN], Ts)
    sc = {"clean": Xt,
          "N0a_flat": with_block(Xt, np.tile(Ts.mean(0), (len(Xt), 1))),
          "N0b_rebuilt": with_block(Xt, rid.predict(ofix(Xt)[:, CLEAN]))}
    out = {k: model.predict(prep.transform(X)).astype(int) for k, X in sc.items()}
    stored = np.load(RES / "units" / "confirm" / f"K1__ens__{direction.replace('->', '')}__full__s{i}.npz")["clean"]
    return direction, i, yt, out, bool(np.array_equal(out["clean"], stored))


res = Parallel(n_jobs=6)(delayed(run)(d, i) for i in (0, 1, 2) for d in ("A->B", "B->A"))
summary = {"reproduces_stored_K1": all(r[4] for r in res)}
names = ["walk", "up", "down", "sit", "stand", "lay"]
for k in ("clean", "N0a_flat", "N0b_rebuilt"):
    accs = {i: [] for i in (0, 1, 2)}
    pred = np.zeros(6, int)
    for d, i, yt, out, _ in res:
        accs[i].append(100 * np.mean(out[k] == yt))
        pred += np.bincount(out[k], minlength=6)
    seed_means = [float(np.mean(v)) for v in accs.values()]
    summary[k] = {"acc_mean": float(np.mean(seed_means)), "acc_per_seed": seed_means,
                  "pred_share_%": {n: round(100 * c / pred.sum(), 1) for n, c in zip(names, pred)}}
print(json.dumps(summary, indent=1))
(RES / "nonoise.json").write_text(json.dumps(summary, indent=1))
