"""T3 evaluation harness: one place that builds the folds, the stressed test sets and the metrics.

Folds (fixed, same as T2): leave-one-device-out, A->B (augment seed 12345) and B->A (seed 12346).
Training data: augment(noise_std=0.05) -> HARPreprocessor().fit -> transform (final T2 pipeline).
Stress: all 13 scenarios of src/stress.py x SEEDS seeds per direction, transformed once and cached
on disk under data/cache_t3/ (data/ is gitignored), read back with mmap.

evaluate(make_model, checkpoints)  fits one model per direction. If `checkpoints` is given the model
must offer staged_predict (HGB): every checkpoint (number of boosting iterations) becomes its own
candidate, so one fit gives the whole accuracy-vs-trees curve.

Metrics per candidate: clean accuracy per direction and average, stress mean / p5 / worst over
13 scenarios x SEEDS x 2 directions (same definition as T2), per-family means, per-class recall,
pooled clean predictions (for McNemar), and single-row latency (1 thread, A->B model).

Decision rule (pre-registered in T2): vs the reference, a candidate is
  ADOPT  if clean is within 0.3 pt or McNemar p >= 0.05, stress mean >= ref, and p5 >= ref p5 + 1;
  EQUIV  if clean is OK, stress mean >= ref - 0.3 and p5 >= ref p5 - 1 (no robustness loss);
  WORSE  otherwise.
"""
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_device  # noqa: E402
from src.preprocess import HARPreprocessor, augment  # noqa: E402
from src.stress import FAMILY, SCEN, stress  # noqa: E402

SEEDS = 10
CACHE = ROOT / "data" / "cache_t3"
DIRS = ("A->B", "B->A")
_FOLDS = {}


def fold(direction):
    """Return dict with raw/augmented training data, preprocessor, transformed train/test and stressed sets."""
    if direction in _FOLDS:
        return _FOLDS[direction]
    XA, yA = load_device("A")
    XB, yB = load_device("B")
    Xs, ys, Xt, yt, seed, held_A = ((XA, yA, XB, yB, 12345, False) if direction == "A->B"
                                    else (XB, yB, XA, yA, 12346, True))
    Xa, ya = augment(Xs, ys, seed=seed, noise_std=0.05)
    prep = HARPreprocessor().fit(Xa)
    tag = direction.replace("->", "")
    path = CACHE / f"stress_{tag}_s{SEEDS}.npy"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64,
                                       shape=(len(SCEN), SEEDS, len(Xt), prep.n_features_out_))
        for i, sc in enumerate(SCEN):
            for s in range(SEEDS):
                mm[i, s] = prep.transform(stress(Xt, sc, s, held_A))
        mm.flush()
        del mm
        print(f"[harness] cached stress sets {direction} in {time.time() - t0:.0f}s", flush=True)
    F = dict(Xs=Xs, ys=ys, Xa=Xa, ya=ya, n_orig=len(Xs), prep=prep, Za=prep.transform(Xa),
             Zt=prep.transform(Xt), yt=yt, Zst=np.load(path, mmap_mode="r"))
    _FOLDS[direction] = F
    return F


def grouped_val_split(n_orig, n_copies=2, frac=0.1, seed=0):
    """Indices into the augmented array: hold out `frac` of the ORIGINAL rows together with all their copies."""
    rng = np.random.default_rng(seed)
    val_orig = rng.choice(n_orig, int(round(frac * n_orig)), replace=False)
    val = np.concatenate([val_orig + k * n_orig for k in range(n_copies + 1)])
    tr = np.setdiff1d(np.arange(n_orig * (n_copies + 1)), val)
    return tr, val


def _staged_at(model, Z, ckpts):
    """Predictions after each checkpoint number of iterations, via staged_predict (one pass)."""
    out, want = {}, set(ckpts)
    for i, p in enumerate(model.staged_predict(Z), start=1):
        if i in want:
            out[i] = p
    return out


def truncated(model, k):
    """Copy of a fitted HGB that uses only its first k iterations (for latency / saving)."""
    m = copy.copy(model)
    m._predictors = model._predictors[:k]
    return m


def latency_us(model, n=300, warm=30):
    """Median single-row predict time in µs, 1 thread, A->B held-out rows."""
    Zt = fold("A->B")["Zt"]
    with threadpool_limits(limits=1):
        for i in range(warm):
            model.predict(Zt[i:i + 1])
        t = []
        for i in range(n):
            z = Zt[i:i + 1]
            s = time.perf_counter()
            model.predict(z)
            t.append(time.perf_counter() - s)
    return float(np.median(t) * 1e6)


def evaluate(make_model, checkpoints=None, fit=None, measure_latency=True):
    """Fit per direction and score. Returns {candidate_key: result}; key is n_iter (staged) or 'final'.

    make_model(direction) -> unfitted estimator.
    fit(model, F) -> fitted model (default: model.fit(F['Za'], F['ya'])).
    """
    raw = {}
    models = {}
    for d in DIRS:
        F = fold(d)
        m = make_model(d)
        t0 = time.time()
        m = fit(m, F) if fit else m.fit(F["Za"], F["ya"])
        fit_s = time.time() - t0
        models[d] = m
        n_done = getattr(m, "n_iter_", None)
        ck = [c for c in checkpoints if c <= n_done] if checkpoints else None
        if ck:
            clean = _staged_at(m, F["Zt"], ck)
            st = {c: {sc: [] for sc in SCEN} for c in ck}
            for i, sc in enumerate(SCEN):
                for s in range(SEEDS):
                    for c, p in _staged_at(m, np.asarray(F["Zst"][i, s]), ck).items():
                        st[c][sc].append(float(np.mean(p == F["yt"])))
        else:
            ck = ["final"]
            clean = {"final": m.predict(F["Zt"])}
            st = {"final": {sc: [float(np.mean(m.predict(np.asarray(F["Zst"][i, s])) == F["yt"])) for s in range(SEEDS)]
                            for i, sc in enumerate(SCEN)}}
        for c in ck:
            raw.setdefault(c, {})[d] = dict(pred=clean[c], stress=st[c], fit_s=fit_s, n_iter=n_done)
    out = {}
    for c, rr in raw.items():
        if len(rr) < 2:          # checkpoint reached in one direction only
            continue
        r = summarize(rr)
        if measure_latency:
            mm = truncated(models["A->B"], c) if c != "final" else models["A->B"]
            r["latency_us"] = latency_us(mm)
        r["n_iter_fitted"] = {d: rr[d]["n_iter"] for d in DIRS}
        r["fit_s"] = {d: round(rr[d]["fit_s"], 1) for d in DIRS}
        out[c] = r
    return out, models


def summarize(rr):
    yt = {d: fold(d)["yt"] for d in DIRS}
    pred = np.concatenate([rr[d]["pred"] for d in DIRS])
    true = np.concatenate([yt[d] for d in DIRS])
    allv = 100 * np.array([a for d in DIRS for sc in SCEN for a in rr[d]["stress"][sc]])
    fam = {}
    for f in ("shift", "S5", "S6", "S7"):
        v = 100 * np.array([a for d in DIRS for sc in SCEN if FAMILY[sc] == f for a in rr[d]["stress"][sc]])
        fam[f] = [float(v.mean()), float(np.percentile(v, 5))]
    return dict(
        clean_AB=100 * float(np.mean(rr["A->B"]["pred"] == yt["A->B"])),
        clean_BA=100 * float(np.mean(rr["B->A"]["pred"] == yt["B->A"])),
        clean=100 * float(np.mean([np.mean(rr[d]["pred"] == yt[d]) for d in DIRS])),
        st_mean=float(allv.mean()), st_p5=float(np.percentile(allv, 5)), st_worst=float(allv.min()),
        fam=fam,
        recall=[100 * float(np.mean(pred[true == k] == k)) for k in range(6)],
        per_scen={sc: 100 * float(np.mean([a for d in DIRS for a in rr[d]["stress"][sc]])) for sc in SCEN},
        pred=pred.tolist())


TRUE = None


def compare(r, ref):
    """McNemar (exact, pooled directions) + rule verdict of candidate r vs reference ref."""
    global TRUE
    if TRUE is None:
        TRUE = np.concatenate([fold(d)["yt"] for d in DIRS])
    a, b = np.array(r["pred"]), np.array(ref["pred"])
    n10 = int(np.sum((a == TRUE) & (b != TRUE)))
    n01 = int(np.sum((a != TRUE) & (b == TRUE)))
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    clean_ok = abs(r["clean"] - ref["clean"]) <= 0.3 or p >= 0.05
    if clean_ok and r["st_mean"] >= ref["st_mean"] and r["st_p5"] >= ref["st_p5"] + 1.0:
        v = "ADOPT"
    elif clean_ok and r["st_mean"] >= ref["st_mean"] - 0.3 and r["st_p5"] >= ref["st_p5"] - 1.0:
        v = "EQUIV"
    else:
        v = "WORSE"
    return dict(n10=n10, n01=n01, p=float(p), verdict=v)


def select(cands, ref, speedup=0.8):
    """Pre-registered stage selection. cands: {name: result}; ref: result.
    1) any ADOPT -> highest p5 (ties: lower latency);
    2) else the fastest EQUIV if it is >= 20% faster than ref;
    3) else keep the reference. Returns (name or None, reason)."""
    cmp = {k: compare(v, ref) for k, v in cands.items()}
    ad = [k for k in cands if cmp[k]["verdict"] == "ADOPT"]
    if ad:
        k = max(ad, key=lambda k: (round(cands[k]["st_p5"], 2), -cands[k].get("latency_us", 0)))
        return k, "ADOPT: highest p5 among candidates passing the full rule"
    eq = [k for k in cands if cmp[k]["verdict"] == "EQUIV"
          and cands[k].get("latency_us", np.inf) <= speedup * ref.get("latency_us", np.inf)]
    if eq:
        k = min(eq, key=lambda k: cands[k]["latency_us"])
        return k, "EQUIV and >= 20% faster: fastest equivalent candidate"
    return None, "no candidate passes; keep the reference"


def row(name, r, ref=None):
    c = compare(r, ref) if ref is not None else None
    mc = f"{c['n10']}/{c['n01']}, p={c['p']:.3f}" if c else "—"
    return (f"| {name} | {r['clean_AB']:.2f} | {r['clean_BA']:.2f} | {r['clean']:.2f} | {mc} | {r['st_mean']:.2f} | "
            f"{r['st_p5']:.2f} | {r['st_worst']:.2f} | {r['recall'][3]:.1f}/{r['recall'][4]:.1f} | "
            f"{r.get('latency_us', float('nan')):.0f} | {c['verdict'] if c else 'reference'} |")


HEADER = ["| candidate | clean A->B | clean B->A | clean avg | McNemar vs ref (b/c) | stress mean | stress p5 | "
          "stress worst | sit/stand recall | latency µs (1 thr) | verdict |", "|" + "---|" * 11]


def save(results, path):
    json.dump(results, open(path, "w"))


def load(path):
    return json.load(open(path))
