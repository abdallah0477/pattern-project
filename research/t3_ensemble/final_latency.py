"""Re-measure single-row latency of models/final_*.joblib on a quiet machine (1 thread, median of 1000 raw rows)
and update the JSON sidecars + results/final_latency.json. Run with nothing else running."""
import json
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

import ens_core as E

X = np.vstack([E.T.data()["A"][0][:600], E.T.data()["B"][0][:600]])
out = {}
with threadpool_limits(limits=1):
    for f in sorted((E.ROOT / "models").glob("final_*.joblib")):
        m = joblib.load(f)
        for r in X[:100]:
            m.predict_row(r)
        t = []
        for r in X[100:1100]:
            s = time.perf_counter(); m.predict_row(r); t.append(time.perf_counter() - s)
        lat = float(np.median(t) * 1e6)
        js = f.with_suffix(".json"); side = json.load(open(js))
        side["latency_us_predict_row_1thread"] = lat
        side["latency_note"] = "median of 1000 raw rows, 1 thread, quiet machine (final_latency.py)"
        json.dump(side, open(js, "w"), indent=1, default=str)
        out[f.stem] = lat
        print(f"{f.stem}: {lat:.0f} µs (p90 {np.percentile(t, 90) * 1e6:.0f})", flush=True)
json.dump(out, open(E.OUT / "final_latency.json", "w"), indent=1)
