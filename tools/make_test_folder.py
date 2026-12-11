"""Build a fake test folder (1.csv .. N.csv, one row each, no target) plus labels.txt, to test infer.py end to end.

python tools/make_test_folder.py --out /tmp/har_test --n 300 [--stress "S3 gain+offset"] [--header]
Rows are drawn from devices A+B (the model was trained on them, so accuracy here only checks the plumbing).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_device  # noqa: E402
from src.stress import SCEN, stress  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--stress", choices=SCEN, default=None)
ap.add_argument("--header", action="store_true", help="write a 0..560 header row in every file")
a = ap.parse_args()

XA, yA = load_device("A")
XB, yB = load_device("B")
X, y = np.vstack([XA, XB]), np.concatenate([yA, yB])
idx = np.random.default_rng(a.seed).choice(len(X), a.n, replace=False)
X, y = X[idx], y[idx]
if a.stress:
    X = stress(X, a.stress, a.seed, False)

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
head = ",".join(str(i) for i in range(X.shape[1])) + "\n" if a.header else ""
for i, row in enumerate(X, 1):
    (out / f"{i}.csv").write_text(head + ",".join("" if not np.isfinite(v) else repr(float(v)) for v in row) + "\n")
(out.parent / f"{out.name}_labels.txt").write_text("".join(f"{v}\n" for v in y))
print(f"wrote {a.n} files to {out}, labels to {out.parent / (out.name + '_labels.txt')}")
