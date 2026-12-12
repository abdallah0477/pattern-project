"""Single-row latency (raw 561 row -> transform -> predict), 1 thread, median over 300 clean + 100 NaN rows,
for the full A->B model of each candidate.  python latency.py E1,E2,...  (writes results/latency.json)"""
import os

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["XGB_THREADS"] = "1"
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from t4h import CANDS, COMBOS, RES, Subspace, build_train, data, make_model, predict  # noqa: E402
from prep import Prep  # noqa: E402


def main():
    path = RES / "latency.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    D = data()
    (Xs, ys), (Xt, _) = D["A"], D["B"]
    rows = np.vstack([Xt[:300], np.where(np.random.default_rng(0).random((100, 561)) < 0.2, np.nan, Xt[300:400])])
    for tok in sys.argv[1].split(","):
        cand, _, kk = tok.partition(":")
        recipe, pkw, extra = (CANDS | COMBOS)[cand]
        kinds = ["sub"] if extra.get("subspace") else (kk.split("+") if kk else ["svm", "xgb"])
        Xa, ya = build_train(Xs, ys, recipe, None, 12345, False)
        prep = Prep(**pkw).fit(Xa, X_orig=Xs)
        Za = prep.transform(Xa)
        for k in kinds:
            m = make_model(k, prep).fit(Za, ya)
            for x in rows[:20]:
                predict(m, x[None], prep.transform_row(x)[None])
            ts = []
            for x in rows:
                t = time.perf_counter()
                predict(m, x[None], prep.transform_row(x)[None])
                ts.append(time.perf_counter() - t)
            out[f"{cand}__{k}"] = 1000 * float(np.median(ts))
            print(cand, k, f"{out[f'{cand}__{k}']:.2f} ms (NaN rows {1000 * np.median(ts[300:]):.2f})", flush=True)
            path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
