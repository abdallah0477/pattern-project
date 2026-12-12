"""Streamlit demo of the robust HAR model (models/model_robust.pkl, T4 C_ens).

Every row is predicted on its own with the same rules as infer.py: inf / |x| >= 1e3 -> missing, missing or
implausible cells are repaired by the model's preprocessor (flag -> KNN impute), and a row that is empty or
constant gets the fallback label. Uploaded data is only held in memory for the current session.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import infer  # noqa: E402  (shared parsing / sanitizing rules)

MODEL_PATH = ROOT / "models" / "model_robust.pkl"
CLASSES = ["walking", "walking upstairs", "walking downstairs", "sitting", "standing", "laying"]
N = infer.N_FEATURES
MAX_ROWS = 5000
LABEL_COLS = ("target", "label", "y", "activity")

st.set_page_config(page_title="HAR activity classifier", page_icon="🏃", layout="wide")


@st.cache_resource(show_spinner="Loading model…")
def load_model():
    with open(MODEL_PATH, "rb") as fh:
        model = pickle.load(fh)
    model.set_threads(1)
    for _ in range(5):
        model.predict_row(model.warmup_row)
    return model


def predict(model, x):
    """Raw 561-vector -> (label, probabilities or None, fallback flag, ms)."""
    prep = next(iter(model.preps.values()))
    x = infer.sanitize(np.asarray(x, np.float64))
    t0 = time.perf_counter()
    if infer.is_dead(x, prep.keep_):
        return infer.FALLBACK_LABEL, None, True, (time.perf_counter() - t0) * 1e3
    p = model.predict_proba_row(x)
    return int(p.argmax()), p, False, (time.perf_counter() - t0) * 1e3


def split_rows(text):
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("the file is empty")
    delim = max([",", ";", "\t"], key=lambda d: sum(ln.count(d) for ln in lines[:2]))
    return [ln.split(delim) for ln in lines]


def parse_table(text):
    """CSV text with one sample per row -> (X (n, 561), true labels or None, warnings).
    Accepts a header naming '0'..'560' (any column order, optional label column), or no header with
    561 values per row (562: the extra value is an index or a label, resolved as in infer.py)."""
    rows = split_rows(text)
    if all(len(r) == 1 for r in rows) and len(rows) >= N:          # a single sample, one value per line
        rows = [[r[0] for r in rows]]
    header = None
    if not all(infer._is_number(t.strip().strip('"')) or not t.strip() for t in rows[0]):
        header = [t.strip().strip('"') for t in rows[0]]
        rows = rows[1:]
    if not rows:
        raise ValueError("no data rows")
    if len(rows) > MAX_ROWS:
        raise ValueError(f"{len(rows)} rows; this demo accepts at most {MAX_ROWS}")
    label_col = None
    if header is not None:
        label_col = next((i for i, h in enumerate(header) if h.lower() in LABEL_COLS), None)
    prep = next(iter(load_model().preps.values()))
    X, y, warns = [], [], []
    for i, r in enumerate(rows, 1):
        try:
            vals = [infer._tok(t) for t in r]
            X.append(infer.to_features(vals, header, prep, path=f"row {i}"))
            if label_col is not None and len(vals) == len(header):
                y.append(vals[label_col])
        except ValueError as e:
            warns.append(f"row {i}: {e}; skipped")
            X.append(None)
    y = np.array(y, float) if label_col is not None and len(y) == len(rows) else None
    return X, y, warns


def proba_chart(p):
    st.bar_chart(pd.DataFrame({"probability": p}, index=CLASSES), horizontal=True, height=240)


model = load_model()

with st.sidebar:
    st.header("Model")
    st.markdown(
        "**Robust ensemble**: an SVM and XGBoost, equally weighted, trained on devices A + B "
        "(7,209 labelled rows plus calibration augmentation).\n\n"
        "Values that are missing, infinite or implausible are flagged and filled in from the 10 most "
        "similar training rows before classification.")
    m = model.meta.get("study_metrics", {})
    st.markdown("**Study estimates (leave-one-device-out, mean of 3 seeds)**")
    st.table(pd.DataFrame({"accuracy %": [m.get("clean"), m.get("lofo_unseen_mean"), m.get("sealed_F6")]},
                          index=["clean device", "unseen corruption (mean)", "sealed corruptions"]))
    st.caption("Labels: " + ", ".join(f"{i} = {c}" for i, c in enumerate(CLASSES)))

st.title("Human activity recognition")
st.write("Classify smartphone sensor windows (561 precomputed features each) into one of six activities.")

tab_files, tab_table, tab_paste = st.tabs(["Sample files (1.csv, 2.csv, …)", "One table of rows", "Paste a row"])

with tab_files:
    st.write("Upload one or more sample files, each holding a single 561-feature row, the same format "
             "`infer.py` reads. Results are listed in numerical file order.")
    files = st.file_uploader("Sample CSV files", type=["csv", "txt"], accept_multiple_files=True, key="files")
    if files:
        def order(f):
            stem = Path(f.name).stem
            return (0, int(stem), "") if stem.isdigit() else (1, 0, f.name)
        out = []
        for f in sorted(files, key=order):
            stem = Path(f.name).stem
            try:
                vals, header = infer.parse_text(f.getvalue().decode(errors="replace"), f.name)
                prep = next(iter(model.preps.values()))
                x = infer.to_features(vals, header, prep, int(stem) if stem.isdigit() else None, f.name)
                lab, p, fb, ms = predict(model, x)
                out.append({"file": f.name, "label": lab, "activity": CLASSES[lab],
                            "confidence": None if p is None else float(p[lab]), "note":
                            "empty or constant row: fallback label" if fb else "", "ms": round(ms, 2)})
            except Exception as e:
                out.append({"file": f.name, "label": infer.FALLBACK_LABEL,
                            "activity": CLASSES[infer.FALLBACK_LABEL], "confidence": None,
                            "note": f"unreadable ({e}): fallback label", "ms": 0.0})
        df = pd.DataFrame(out)
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={"confidence": st.column_config.ProgressColumn(min_value=0, max_value=1)})
        st.download_button("Download results.txt", "".join(f"{v}\n" for v in df["label"]), "results.txt")

with tab_table:
    st.write("Upload one CSV with one sample per row: either a header naming the columns `0`…`560` "
             "(an extra `target` or `label` column is used to report accuracy), or no header and 561 values "
             f"per row. Up to {MAX_ROWS:,} rows.")
    c1, c2 = st.columns([3, 1])
    up = c1.file_uploader("CSV table", type=["csv", "txt"], key="table")
    use_example = c2.button("Use example rows", help="12 labelled rows from device B (2 per activity)")
    if use_example:
        st.session_state["table_text"] = (ROOT / "examples" / "examples_device_B.csv").read_text()
    text = up.getvalue().decode(errors="replace") if up else st.session_state.get("table_text")
    if text:
        try:
            X, y, warns = parse_table(text)
            for w in warns:
                st.warning(w)
            res = []
            for i, x in enumerate(X):
                if x is None:
                    res.append((infer.FALLBACK_LABEL, None, True, 0.0))
                else:
                    res.append(predict(model, x))
            labels = np.array([r[0] for r in res])
            df = pd.DataFrame({"row": np.arange(1, len(res) + 1), "label": labels,
                               "activity": [CLASSES[v] for v in labels],
                               "confidence": [None if r[1] is None else float(r[1][r[0]]) for r in res]})
            if y is not None:
                df["true"] = [CLASSES[int(v)] if np.isfinite(v) and 0 <= v < 6 else "?" for v in y]
                ok = np.isfinite(y)
                acc = float((labels[ok] == y[ok]).mean() * 100) if ok.any() else float("nan")
            k1, k2, k3 = st.columns(3)
            k1.metric("rows", len(res))
            k2.metric("mean time per row", f"{np.mean([r[3] for r in res]):.1f} ms")
            if y is not None:
                k3.metric("accuracy vs labels", f"{acc:.1f}%")
            st.dataframe(df, hide_index=True, width="stretch",
                         column_config={"confidence": st.column_config.ProgressColumn(min_value=0, max_value=1)})
            st.download_button("Download results.txt", "".join(f"{v}\n" for v in labels), "results.txt",
                               key="dl_table")
        except Exception as e:
            st.error(f"Could not read the table: {e}")

with tab_paste:
    st.write("Paste the 561 feature values of one sample, separated by commas, semicolons, tabs or new lines. "
             "Empty cells, `nan` or `null` count as missing.")
    raw = st.text_area("Feature values", height=160,
                       placeholder="0.2885, -0.0203, -0.1329, … (561 values)")
    if st.button("Classify", type="primary") and raw.strip():
        try:
            toks = [t for t in raw.replace(";", ",").replace("\t", ",").replace("\n", ",").split(",")]
            toks = toks[:-1] if toks and not toks[-1].strip() else toks
            vals = [infer._tok(t) for t in toks]
            prep = next(iter(model.preps.values()))
            x = infer.to_features(vals, None, prep, path="pasted row")
            lab, p, fb, ms = predict(model, x)
            n_missing = int(np.sum(~np.isfinite(infer.sanitize(x))))
            st.subheader(CLASSES[lab])
            if fb:
                st.info("The row is empty or constant, so the fallback label (laying) was returned.")
            else:
                st.caption(f"{ms:.1f} ms · {n_missing} missing or implausible value(s) filled in")
                proba_chart(p)
        except Exception as e:
            st.error(str(e))
