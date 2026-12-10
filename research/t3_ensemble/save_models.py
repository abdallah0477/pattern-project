"""Save finalists to models/ (repo root): one joblib per configuration per outer fold (A->B, B->A), outer seed 0.

Members are REFITTED on the outer training data with the study's seeds (deterministic) and checked against the
cached study scores; the combiner (Platt calibrators, weights, gate threshold, stacking LR) is refitted on the cached
inner OOF scores exactly as in ens_combine.py. Each file has a JSON sidecar (config, seed, training data, metrics,
latency, reproduction check). models/README.md indexes them.

Run: python research/t3_ensemble/save_models.py --names "single:svm_C3_g-8_clip2_mix0.5,soft_platt[SVM+HGB],..."
"""
import argparse
import json
import re
import time

import joblib
import numpy as np

import batches
import ens_combine as C
import ens_core as E
from deploy import DeployedModel
from ensembles import ENS
from src.preprocess import HARPreprocessor

MODELS = E.ROOT / "models"
MODELS.mkdir(exist_ok=True)
ALL = {m.name: m for ms in batches.B.values() for m in ms}


def member_for(out_name):
    if out_name in ALL:
        return ALL[out_name], out_name
    base, k = out_name.rsplit("_n", 1)
    return ALL[base], out_name


def safe(n):
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", n.replace("single:", "")).strip("_")


def save(name, tag="confirm3x10", i=0):
    rule, outs = ENS[name]
    LB = E.lb_load()
    LAT = json.load(open(E.OUT / "latency.json")) if (E.OUT / "latency.json").exists() else {}
    metrics = LB.get(f"{tag}::{name}") or LB.get(f"screen::{name}")
    D = C.Data(outs, i, n_seeds=1)
    written = []
    for d in E.DIRS:
        Xs, ys, Xt, yt, s0, _ = E.source_target(d)
        preps, fitted = {}, []
        for o in outs:
            m, _ = member_for(o)
            key = m.aug if isinstance(m.aug, str) else str(tuple(m.aug))
            Xa, ya, oid = E.aug_with_ids(Xs, ys, s0 + 1000 * i, m.aug if isinstance(m.aug, str) else tuple(m.aug))
            if key not in preps:
                preps[key] = HARPreprocessor().fit(Xa)
            import copy
            mm = copy.deepcopy(m)
            mm.fit(preps[key].transform(Xa), ya, oid, rs=i)
            fitted.append(mm)
        pred_cached, info = C.rule_predict(rule, D, d)
        state = {}
        if rule["kind"] not in ("single",):
            if rule["kind"] == "stack":
                state = dict(lr=info["_lr"], mu=info["_mu"], sd=info["_sd"])
            else:
                state["cals"] = [C.calibrators(D, d, rule.get("cal", "platt"), rule.get("rows", "all"))[o] for o in outs]
                if "w" in info:
                    state["w"] = info["w"]
                if "t" in info:
                    state["t"] = info["t"]
        dm = DeployedModel(preps, fitted, rule, state, dict(member_outputs=outs))
        t0 = time.time()
        p = dm.predict(Xt)
        agree = float(np.mean(p == pred_cached[0]))
        fn = MODELS / f"{safe(name)}_{d.replace('->', '')}.joblib"
        joblib.dump(dm, fn, compress=3)
        side = dict(config=name, rule=rule, members=outs, member_specs=[f.spec() for f in fitted],
                    direction=d, train_device=d[0], test_device=d[-1], outer_seed=i,
                    training_data=f"device {d[0]} (all rows) + augmentation per member spec, aug seed {s0 + 1000 * i}",
                    combiner_fitted_on="inner 5-fold OOF over original rows of the training device (clean + 13 stress)",
                    combiner_state={k: v for k, v in info.items() if not k.startswith("_") and k != "curve"},
                    clean_acc_this_fold=float(np.mean(p == yt) * 100),
                    reproduces_study_predictions=agree,
                    study_metrics={k: metrics[k] for k in ("clean", "clean_AB", "clean_BA", "st_mean", "st_p5", "hold",
                                                           "verdicts", "mcnemar", "prec", "rec", "f1")} if metrics else None,
                    study_tag=tag if metrics and f"{tag}::{name}" in LB else "screen",
                    latency_us=LAT.get(name, {}).get("total_us"),
                    load="joblib.load(path).predict(X_raw)  # needs research/t3_ensemble and research/t3_models on sys.path")
        json.dump(side, open(fn.with_suffix(".json"), "w"), indent=1, default=str)
        written.append((fn.name, agree, side["clean_acc_this_fold"]))
        print(f"{fn.name}: clean {side['clean_acc_this_fold']:.2f}, agreement with study {agree * 100:.2f}% "
              f"({time.time() - t0:.0f}s)", flush=True)
    return written


def readme():
    rows, frows = [], []
    for j in sorted(MODELS.glob("final_*.json")):
        s = json.load(open(j))
        m = s.get("study_metrics") or {}
        g = lambda k: f"{m[k][0]:.2f}" if k in m else ""
        frows.append(f"| `{j.with_suffix('.joblib').name}` | {s['study_config']} | {g('clean')} | {g('st_mean')} | "
                     f"{g('st_p5')} | {g('hold')} | {'reference' if s['study_config'] == 'single:svm_C3_g-8_clip2_mix0.5' else ','.join(m.get('verdicts', []))} | {s['inner_oof_J']:.2f} | "
                     f"{s['latency_us_predict_row_1thread']:.0f} | {100 * s['predict_row_equals_predict']:.0f}% |")
    for j in sorted(MODELS.glob("*.json")):
        if j.name.startswith("final_"):
            continue
        s = json.load(open(j))
        m = s.get("study_metrics") or {}
        g = lambda k: f"{m[k][0]:.2f}" if k in m else ""
        rows.append(f"| `{j.with_suffix('.joblib').name}` | {s['config']} | {s['direction']} | {s['clean_acc_this_fold']:.2f} | "
                    f"{g('clean')} | {g('st_mean')} | {g('st_p5')} | {g('hold')} | "
                    f"{'' if s.get('latency_us') is None else f'{s[chr(108) + 'atency_us']:.0f}'} | "
                    f"{100 * s['reproduces_study_predictions']:.2f}% |")
    F = ["# Saved models (T3 ensemble study)", "",
         "## Deployable final models (fitted on ALL labelled data, devices A + B) — use these",
         "", "Written by `research/t3_ensemble/final_fit.py` (latency re-measured by `final_latency.py`). Members are fitted",
         "on all 7,209 A+B rows + augmentation (seed 2468); the combiner (Platt calibrators + Jrob soft-vote weights, or",
         "the stacking LR) is fitted on inner stratified (class × device) 5-fold OOF over the original A+B rows, clean +",
         "13 stress scenarios, augmentation inside inner-train folds only — the same protocol as the study. There is no",
         "unseen device left, so these files have **no test accuracy of their own**: the expected performance is the",
         "leave-one-device-out study result of the same configuration (columns below, 3 outer seeds × 10 stress seeds).",
         "`predict_row` (one raw 561-vector, single-row path) was checked equal to batch `predict` on 2,000 raw rows",
         "(clean A/B + stressed rows incl. NaN cells).",
         "", "**Recommended**: `final_soft_platt_Jrob_SVM+XGB+SVMnoise1.0.joblib` (passes the",
         "pre-registered ADOPT rule on 3/3 seeds and is the cheapest of the configurations that do). For the best clean / held-out accuracy at lower cost:",
         "`final_stack_lr_SVM+XGB.joblib` (EQUIV). Single-model baseline: `final_svm_ref.joblib`.",
         "", "Latency note: the A+B SVM has ~2× the support vectors of a one-device fold (10.6k vs 5.2k), so its row",
         "latency is ~2× the study's (which also used a float32 kernel). Rebuilding the SVM scorer with",
         "`FastSVC(svc, dtype=np.float32)` gives identical labels on 2,000 rows at ~0.7 ms instead of 1.4 ms.",
         "", "| file | study config | study clean | stress mean | p5 | held-out | verdicts vs SVM | inner-OOF J (A+B) | "
         "latency µs (1 thread) | predict_row == predict |", "|---|---|---|---|---|---|---|---|---|---|"] + frows + [""]
    L = F + ["## Per-fold models (outer seed 0; used to reproduce the study's predictions)", "",
         "Written by `research/t3_ensemble/save_models.py`. One joblib per configuration per outer fold, outer seed 0;",
         "each has a JSON sidecar (config, member specs, seeds, training data, combiner state, metrics, latency).",
         "Load: `sys.path += ['research/t3_ensemble', 'research/t3_models']; m = joblib.load(path); m.predict(X_raw)`",
         "(X_raw = raw (n, 561) features; `predict_row(x)` for one row). Study metrics are the mean over 3 outer seeds",
         "× 10 stress seeds of the configuration (both directions); 'fold clean' is this file's own test-device accuracy.",
         "'reproduces' = agreement of this refitted object with the study's cached predictions on the clean test device.",
         "", "**Recommended** (pre-registered rule, ADOPT on 3/3 seeds vs the SVM): "
         "`soft_platt_Jrob_SVM+xgb_d4_n500+svm_C3_g-8_clip2_noise1.0_{AB,BA}.joblib` (1.8 ms/row). Best single model: "
         "`svm_C3_g-8_clip2_mix0.5_{AB,BA}.joblib`. Best XGB: `xgb_d4_n500_{AB,BA}.joblib`. See "
         "`research/t3_ensemble/results/SUMMARY.md`.",
         "", "| file | config | fold | fold clean | study clean | stress mean | p5 | held-out | latency µs | reproduces |",
         "|---|---|---|---|---|---|---|---|---|---|"] + rows
    (MODELS / "README.md").write_text("\n".join(L) + "\n")


def refresh(tag="confirm3x10"):
    """Update every sidecar's study metrics / latency from the current leaderboard and latency.json."""
    LB = E.lb_load()
    LAT = json.load(open(E.OUT / "latency.json")) if (E.OUT / "latency.json").exists() else {}
    for j in MODELS.glob("*.json"):
        s = json.load(open(j))
        if j.name.startswith("final_"):
            m = LB.get(f"{tag}::{s['study_config']}")
            if m:
                s["study_metrics"] = {k: m[k] for k in ("clean", "clean_AB", "clean_BA", "st_mean", "st_p5", "hold",
                                                        "verdicts", "mcnemar", "prec", "rec", "f1")}
                s["study_tag"] = tag
            json.dump(s, open(j, "w"), indent=1, default=str)
            continue
        m = LB.get(f"{tag}::{s['config']}")
        if m:
            s["study_metrics"] = {k: m[k] for k in ("clean", "clean_AB", "clean_BA", "st_mean", "st_p5", "hold",
                                                    "verdicts", "mcnemar", "prec", "rec", "f1")}
            s["study_tag"] = tag
        s["latency_us"] = LAT.get(s["config"], {}).get("total_us")
        json.dump(s, open(j, "w"), indent=1, default=str)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", default="")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    for n in [x for x in a.names.split(";") if x]:
        save(n)
    if a.refresh:
        refresh()
    readme()
