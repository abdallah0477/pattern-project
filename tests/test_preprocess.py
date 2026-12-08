"""Checks for src/preprocess.py.

Run:  python -m pytest tests/test_preprocess.py -q     (or)     python tests/test_preprocess.py
The reproduction test retrains LR/HGB and must match research/t2_width/w20 (P3e, width 20):
  LR C=0.1  A->B 97.25  B->A 96.84
  HGB       A->B 97.84  B->A 98.09
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from src.data import load_device  # noqa: E402
from src.preprocess import HARPreprocessor, augment  # noqa: E402

XA, yA = load_device("A")
XB, yB = load_device("B")
EXPECTED = {("LR", "A->B"): 97.25, ("LR", "B->A"): 96.84, ("HGB", "A->B"): 97.84, ("HGB", "B->A"): 98.09}


def test_shapes_and_windows():
    p = HARPreprocessor().fit(XA)
    assert len(p.keep_) == 360 and not np.isin(np.arange(65, 266), p.keep_).any()
    assert len(p.windows_) == 19
    assert sorted(np.concatenate(p.windows_).tolist()) == p.keep_.tolist()
    assert p.transform(XB).shape == (len(XB), 360)


def test_offset_and_gain_invariance():
    """A shared offset/positive gain on one window must not change that row's output."""
    p = HARPreprocessor().fit(XA)
    w = p.windows_[3]
    X2 = XB.copy()
    X2[:, w] = 1.7 * X2[:, w] - 12.5
    d = np.abs(p.transform(X2) - p.transform(XB))
    rowstd = XB[:, w].std(1)
    ok = rowstd * 1.7 > p.floors_[3]          # invariance is exact only above the std floor
    assert d[ok].max() < 1e-9


def test_row_path_matches_batch():
    p = HARPreprocessor().fit(XA)
    Z = p.transform(XB[:200])
    Zr = np.vstack([p.transform_row(x) for x in XB[:200]])
    assert np.abs(Z - Zr).max() < 1e-9


def test_nan_inf_cells_are_contained():
    """A NaN/inf cell must only affect itself (set to the training mean), not its window."""
    p = HARPreprocessor().fit(XA)
    x = XB[0].copy()
    ref = p.transform_row(x)
    for bad in (np.nan, np.inf, -np.inf):
        x2 = x.copy()
        x2[300] = bad
        for z in (p.transform_row(x2), p.transform(x2[None])[0]):
            assert np.isfinite(z).all()
            j = int(np.where(p.keep_ == 300)[0][0])
            assert z[j] == 0.0
            w = next(i for i, win in enumerate(p.windows_) if 300 in win)
            others = [int(np.where(p.keep_ == c)[0][0]) for c in p.windows_[w] if c != 300]
            outside = np.setdiff1d(np.arange(len(z)), others + [j])
            assert np.abs(z[outside] - ref[outside]).max() < 1e-12      # other windows untouched
    xa = x.copy()
    xa[p.windows_[2]] = np.nan                                           # whole window missing
    assert np.isfinite(p.transform_row(xa)).all()


def test_read_sample_formats():
    """Header / no header / extra 'target' column / one value per line all give the same row."""
    import tempfile
    import pandas as pd
    from src.data import FEATURE_COLS, read_sample
    x = XB[0]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        pd.DataFrame([x], columns=FEATURE_COLS).to_csv(d / "h.csv", index=False)
        pd.DataFrame([x]).to_csv(d / "nh.csv", index=False, header=False)
        t = pd.DataFrame([x], columns=FEATURE_COLS)
        t["target"] = yB[0]
        t.to_csv(d / "ht.csv", index=False)
        pd.DataFrame(x).to_csv(d / "col.csv", index=False, header=False)
        for f in ["h", "nh", "ht", "col"]:
            assert np.array_equal(read_sample(d / f"{f}.csv"), x), f


def test_reproduces_research_numbers():
    for direction, (Xs, ys, Xt, yt, seed) in {"A->B": (XA, yA, XB, yB, 12345),
                                              "B->A": (XB, yB, XA, yA, 12346)}.items():
        Xa, ya = augment(Xs, ys, seed=seed)
        p = HARPreprocessor().fit(Xa)
        Za, Zt = p.transform(Xa), p.transform(Xt)
        models = {"LR": LogisticRegression(C=0.1, max_iter=3000),
                  "HGB": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0)}
        for name, m in models.items():
            acc = round(100 * np.mean(m.fit(Za, ya).predict(Zt) == yt), 2)
            print(f"{name} {direction}: {acc:.2f} (expected {EXPECTED[(name, direction)]:.2f})")
            assert abs(acc - EXPECTED[(name, direction)]) <= 0.1, (name, direction, acc)


if __name__ == "__main__":
    for f in [test_shapes_and_windows, test_offset_and_gain_invariance, test_row_path_matches_batch,
              test_nan_inf_cells_are_contained, test_read_sample_formats, test_reproduces_research_numbers]:
        f()
        print("PASS", f.__name__)
