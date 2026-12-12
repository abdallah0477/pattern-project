"""Robust HAR inference: python infer.py <data_dir>

Reads <data_dir>/1.csv .. N.csv in increasing numerical order (one sample per file), predicts each with the
selected model, and writes to the current working directory:
  results.txt  one integer label 0..5 per line
  time.txt     seconds per sample (3 decimals), timed from after the CSV is loaded to after the prediction

Model: environment variable HAR_MODEL (default "base"):
  base    models/model.pkl         T3 soft-vote ensemble (SVM + XGB + noise SVM)
  robust  models/model_robust.pkl  T4 ensemble (SVM + XGB, calibration augmentation, flag -> KNN impute)
  or a path to a .pkl file
"""
import os

# single-threaded BLAS / XGBoost: per-row work is small, and thread start-up costs more than it saves
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pickle  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # model.pkl references src.preprocess and src.runtime

MODELS = {"base": ROOT / "models" / "model.pkl", "robust": ROOT / "models" / "model_robust.pkl"}
_choice = os.environ.get("HAR_MODEL", "base")
MODEL_PATH = MODELS.get(_choice, Path(_choice))
N_FEATURES = 561
FEATURE_NAMES = [str(i) for i in range(N_FEATURES)]


def _is_number(tok):
    try:
        float(tok)
        return True
    except ValueError:
        return False


FALLBACK_LABEL = 5          # training-majority class (laying), used only for unreadable or dead rows
ABSURD = 1e3                # training values lie within about +-15; larger magnitudes are treated as missing


def _tok(t):
    t = t.strip().strip('"').strip("'")
    if not t or t.lower() in ("nan", "na", "null", "none"):
        return np.nan
    return float(t)


def parse_sample(path):
    """One test CSV -> (values list, header or None). Tolerates ',', ';' or tab delimiters, quotes,
    a header row, several data rows (the first is used) and one value per line."""
    return parse_text(Path(path).read_text(errors="replace"), path)


def parse_text(text, path=""):
    """parse_sample on the CSV text itself (also used by the HTTP API for uploads)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    delim = max([",", ";", "\t"], key=lambda d: sum(ln.count(d) for ln in lines[:2]))
    rows = [ln.split(delim) for ln in lines]
    if rows and all(len(r) == 1 for r in rows) and len(rows) >= N_FEATURES:      # one value per line
        rows = [[r[0] for r in rows]]
    header = None
    if rows and (len(rows) > 1 or not all(_is_number(t.strip().strip('"')) or not t.strip() for t in rows[0])):
        header = [t.strip().strip('"') for t in rows[0]]
        rows = rows[1:]
    if not rows:
        raise ValueError(f"{path}: no data row")
    if len(rows) > 1:
        print(f"warning: {path} has {len(rows)} data rows; using the first", file=sys.stderr)
    return [_tok(t) for t in rows[0]], header


def _n_extreme(prep, x):
    z = prep.transform_row(np.where(np.isfinite(x), x, np.nan))
    return int(np.sum(np.abs(z) > 3.5))


def to_features(vals, header, prep, stem=None, path=""):
    """Map parsed values to the 561 features. With a header naming '0'..'560', columns are matched by name.
    With 562 values and no usable header, the extra value is either a leading index or a trailing label:
    choose the alignment whose transformed row has fewer extreme cells (training constants only)."""
    if header is not None and len(header) == len(vals) and set(FEATURE_NAMES) <= set(header):
        pos = {h: i for i, h in enumerate(header)}
        return np.array([vals[pos[c]] for c in FEATURE_NAMES], np.float64)
    if len(vals) == N_FEATURES:
        return np.array(vals, np.float64)
    if len(vals) == N_FEATURES + 1:
        lead, trail = np.array(vals[1:], np.float64), np.array(vals[:-1], np.float64)
        if stem is not None and vals[0] == float(stem) and not float(vals[-1]).is_integer():
            return lead
        e_lead, e_trail = _n_extreme(prep, lead), _n_extreme(prep, trail)
        pick = "trailing label" if e_trail < e_lead else "leading index"
        print(f"warning: {path} has 562 values; treating the extra one as a {pick} "
              f"(extreme cells {e_lead} vs {e_trail})", file=sys.stderr)
        return trail if e_trail < e_lead else lead
    raise ValueError(f"{path}: expected {N_FEATURES} features, found {len(vals)}")


def sanitize(x):
    """inf and absurd magnitudes -> NaN (the preprocessor ignores NaN cells)."""
    return np.where(np.isfinite(x) & (np.abs(x) < ABSURD), x, np.nan)


def is_dead(x, keep):
    v = x[keep]
    ok = np.isfinite(v)
    return ok.mean() < 0.2 or np.nanstd(v) < 1e-9


def sorted_csvs(data_dir):
    """N.csv files sorted numerically (1, 2, ..., 10, not 1, 10, 2)."""
    files = [p for p in Path(data_dir).iterdir() if re.fullmatch(r"\d+\.csv", p.name)]
    return sorted(files, key=lambda p: int(p.stem))


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python infer.py <data_dir>")
    files = sorted_csvs(sys.argv[1])
    if not files:
        sys.exit(f"no N.csv files found in {sys.argv[1]}")

    with open(MODEL_PATH, "rb") as fh:
        model = pickle.load(fh)
    print(f"model: {MODEL_PATH.name}", file=sys.stderr)
    model.set_threads(1)
    for _ in range(20):  # warm-up: first calls pay one-off allocation / lazy-init costs
        model.predict_row(model.warmup_row)

    prep = next(iter(model.preps.values()))
    keep = prep.keep_
    preds, times = [], []
    for f in files:
        try:
            vals, header = parse_sample(f)          # disk I/O and parsing: not timed
            x = sanitize(to_features(vals, header, prep, int(f.stem), f))
        except Exception as e:                      # never lose the whole run to one bad file
            print(f"error: {f}: {e}; predicting the fallback label", file=sys.stderr)
            preds.append(FALLBACK_LABEL)
            times.append(0.0)
            continue
        t0 = time.perf_counter()
        if is_dead(x, keep):
            print(f"warning: {f}: row is empty or constant; predicting the fallback label", file=sys.stderr)
            y = FALLBACK_LABEL
        else:
            y = model.predict_row(x)                # preprocessing + inference
        times.append(time.perf_counter() - t0)
        preds.append(y)

    Path("results.txt").write_text("".join(f"{int(p)}\n" for p in preds))
    Path("time.txt").write_text("".join(f"{t:.3f}\n" for t in times))
    print(f"{len(preds)} samples -> results.txt, time.txt (mean {np.mean(times) * 1e3:.2f} ms/sample)")


if __name__ == "__main__":
    main()
