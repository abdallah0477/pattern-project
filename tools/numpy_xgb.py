"""Replace the xgboost booster in a deployed model pickle with its numpy-array export (NumpyXGBScorer).

usage: python tools/numpy_xgb.py [models/model.pkl ...]

For each pickle: every XGBScorer member becomes a NumpyXGBScorer built from the same booster and round count.
Checks before writing: XGB probabilities on all 7,209 labelled rows (and on 500 rows with 10 % missing cells) agree
with booster.inplace_predict to 1e-6, and the full model's labels are identical on all rows. The original pickle
is kept next to it as <name>.xgb.pkl. Prints per-row latency of the XGB member and the whole model, before/after.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import copy  # noqa: E402
import pickle  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_device  # noqa: E402
from src.runtime import NumpyXGBScorer, XGBScorer  # noqa: E402


def per_row_ms(f, rows, reps=3):
    for r in rows[:20]:
        f(r)
    best = np.inf
    for _ in range(reps):
        t = time.perf_counter()
        for r in rows:
            f(r)
        best = min(best, (time.perf_counter() - t) / len(rows) * 1e3)
    return best


def convert(path):
    path = Path(path)
    with open(path, "rb") as fh:
        old = pickle.load(fh)
    old.set_threads(1)
    X = np.vstack([load_device("A")[0], load_device("B")[0]])
    new = copy.copy(old)
    new.members = []
    for key, score, cal in old.members:
        if isinstance(score, XGBScorer):
            ns = NumpyXGBScorer(score.booster, score.n_rounds, score.clip)
            Z = old.preps[key].transform(X)
            Zn = Z[:500].copy()
            Zn[np.random.default_rng(0).random(Zn.shape) < 0.1] = np.nan
            for nm, ZZ in (("all rows", Z), ("10 % missing", Zn)):
                d = np.abs(score(ZZ) - ns(ZZ)).max()
                print(f"  {path.name} XGB member, {nm}: max |prob diff| {d:.2e}")
                assert d < 1e-6, d
            rows = Z[:300]
            print(f"  XGB member per row: xgboost {per_row_ms(lambda r: score(r[None]), rows):.3f} ms, "
                  f"numpy {per_row_ms(lambda r: ns(r[None]), rows):.3f} ms")
            score = ns
        new.members.append((key, score, cal))
    a, b = old.predict(X), new.predict(X)
    assert np.array_equal(a, b), (a != b).sum()
    print(f"  full model labels identical on {len(X)} rows")
    rows = X[:300]
    print(f"  whole model predict_row: before {per_row_ms(old.predict_row, rows):.3f} ms, "
          f"after {per_row_ms(new.predict_row, rows):.3f} ms")
    bak = path.with_suffix(".xgb.pkl")
    if not bak.exists():
        shutil.copy2(path, bak)
    with open(path, "wb") as fh:
        pickle.dump(new, fh)
    print(f"  wrote {path} (original kept as {bak.name})")


if __name__ == "__main__":
    for p in sys.argv[1:] or [ROOT / "models" / "model.pkl"]:
        convert(p)
