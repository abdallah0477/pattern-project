"""T3 steps 1-2: early-stopping policy and staged HGB tuning.

Stage 1  how to choose the number of trees
  R0   T2 baseline: max_iter=300, lr=0.1, early_stopping='auto' (ON: 10,812 augmented rows > 10,000;
       sklearn then holds out a random 10% of the augmented rows, so copies of training rows leak
       into its validation set)
  (a)  early stopping OFF, accuracy-vs-trees curve read at checkpoints (one fit, staged_predict)
  (b)  grouped early stopping: 10% of the ORIGINAL rows + all their augmented copies held out
       (patience 10 = sklearn default, and patience 30)
  (c)  = the best checkpoint of (a): the number of trees picked on the other device (model selection)
Stage 2a learning_rate x number of trees     (0.05 / 0.1 / 0.2; checkpoints up to 1000)
Stage 2b tree size: max_leaf_nodes x max_depth (7/15/31/63 x None/4/6)
Stage 2c regularization: min_samples_leaf x l2_regularization (10/20/50/100 x 0/1/10)
Stage 2d max_bins (32/64/128) and max_features (0.5/0.3), one at a time

Stages 2a-2d use early_stopping=False and checkpoints: every (config, number of trees) is a
candidate. Each stage compares its candidates to the reference carried from the stage before
(2a: R0) with harness.select (pre-registered: ADOPT with highest p5, else fastest EQUIV that is
>= 20% faster, else keep the reference). The winner becomes the next reference.

Run (one stage at a time, results chain through the JSON files):
  OMP_NUM_THREADS=8 python research/t3_models/t3_hgb.py --stage 1     # then 2a, 2b, 2c, 2d
"""
import argparse
import itertools
import time
import warnings

from sklearn.ensemble import HistGradientBoostingClassifier

import harness as H

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True, choices=["1", "2a", "2b", "2c", "2d"])
args = ap.parse_args()
OUT = H.HERE / "results"
OUT.mkdir(exist_ok=True)
CKPTS = [25, 50, 75, 100, 150, 200, 250, 300, 400, 500, 600, 800, 1000]
BASE = dict(learning_rate=0.1, max_iter=300, random_state=0)


def hgb(params):
    return lambda d: HistGradientBoostingClassifier(**params)


def run_staged(name, params, cap):
    p = {**params, "max_iter": cap, "early_stopping": False, "random_state": 0}
    t0 = time.time()
    res, _ = H.evaluate(hgb(p), checkpoints=[c for c in CKPTS if c <= cap])
    out = {}
    for k, r in res.items():
        r["params"] = {**p, "max_iter": int(k)}
        out[f"{name} @{k}"] = r
    print(f"  {name}: {len(out)} checkpoints in {time.time() - t0:.0f}s", flush=True)
    return out


def prev_ref(stage):
    order = ["1", "2a", "2b", "2c", "2d"]
    R = H.load(OUT / f"stage{order[order.index(stage) - 1]}.json")
    return R["_ref_next"]


def write_md(stage, title, ref_name, ref, cands, chosen, reason, notes=()):
    L = [f"# T3 stage {stage}: {title}", "",
         f"Reference: **{ref_name}**: clean {ref['clean']:.2f}, stress mean {ref['st_mean']:.2f}, "
         f"p5 {ref['st_p5']:.2f}, latency {ref.get('latency_us', float('nan')):.0f} µs", "",
         f"Stress: 13 scenarios x {H.SEEDS} seeds x 2 directions. Latency: median single-row predict, 1 thread.", "",
         *H.HEADER, H.row(ref_name + " (ref)", ref)]
    L += [H.row(k, v, ref) for k, v in cands.items()]
    L += ["", f"**Selection:** {chosen or 'keep reference'} ({reason})", "", *notes, ""]
    (OUT / f"stage{stage}.md").write_text("\n".join(L))
    print("\n".join(L), flush=True)


T0 = time.time()
if args.stage == "1":
    C = {}
    res, models = H.evaluate(hgb(BASE))
    C["R0 T2 baseline (auto ES)"] = {**res["final"], "params": BASE}
    n_es = res["final"]["n_iter_fitted"]
    print(f"  R0 done, n_iter_ = {n_es}", flush=True)
    C.update(run_staged("(a) no ES", {"learning_rate": 0.1}, 600))

    def grouped_fit(patience):
        def f(m, F):
            tr, va = H.grouped_val_split(F["n_orig"])
            return m.fit(F["Za"][tr], F["ya"][tr], X_val=F["Za"][va], y_val=F["ya"][va])
        return f

    for pat in (10, 30):
        p = dict(learning_rate=0.1, max_iter=1000, early_stopping=True, n_iter_no_change=pat, random_state=0)
        r, _ = H.evaluate(hgb(p), fit=grouped_fit(pat))
        C[f"(b) grouped ES, patience {pat}"] = {**r["final"], "params": p}
        print(f"  (b) patience {pat}: n_iter_ = {r['final']['n_iter_fitted']}", flush=True)
    ref_name = "R0 T2 baseline (auto ES)"
    ref = C.pop(ref_name)
    a_keys = [k for k in C if k.startswith("(a)")]
    best_a = max(a_keys, key=lambda k: (round(C[k]["clean"], 2), C[k]["st_mean"]))
    notes = [f"R0 stopped at n_iter_ = {n_es} (auto early stopping on a random 10% of the augmented rows).",
             f"(c) best checkpoint of (a) by clean accuracy (ties: stress mean): **{best_a}** "
             "(chosen on the held-out device, so it is a model-selection result, not an unbiased estimate).",
             *(f"{k}: stopped at {C[k]['n_iter_fitted']}" for k in C if k.startswith("(b)"))]
    chosen, reason = H.select(C, ref)
    write_md("1", "how many trees (early-stopping policy)", ref_name, ref, C, chosen, reason, notes)
    nxt = (chosen, C[chosen]) if chosen else (ref_name, ref)
    # stage 2 always tunes with fixed trees (curves); the reference stays R0 unless stage 1 found better
    H.save({"ref": {ref_name: ref}, "cands": C, "_ref_next": {"name": nxt[0], "res": nxt[1]}}, OUT / "stage1.json")
else:
    prev = prev_ref(args.stage)
    ref_name, ref = prev["name"], prev["res"]
    rp = {k: v for k, v in ref["params"].items() if k not in ("max_iter", "early_stopping", "random_state",
                                                              "n_iter_no_change")}
    rp.setdefault("learning_rate", 0.1)
    n_ref = ref["params"]["max_iter"] if "@" in ref_name else 300
    C = {}
    if args.stage == "2a":
        title = "learning rate x number of trees"
        for lr in (0.05, 0.1, 0.2):
            C.update(run_staged(f"lr={lr}", {**rp, "learning_rate": lr}, 1000 if lr == 0.05 else 600))
    elif args.stage == "2b":
        title = "tree size (max_leaf_nodes x max_depth)"
        for leaves, depth in itertools.product((7, 15, 31, 63), (None, 4, 6)):
            C.update(run_staged(f"leaves={leaves}, depth={depth}",
                                {**rp, "max_leaf_nodes": leaves, "max_depth": depth}, 1000))
    elif args.stage == "2c":
        title = "regularization (min_samples_leaf x l2_regularization)"
        cap = min(1000, max(300, 2 * n_ref))
        for msl, l2 in itertools.product((10, 20, 50, 100), (0.0, 1.0, 10.0)):
            C.update(run_staged(f"min_leaf={msl}, l2={l2}",
                                {**rp, "min_samples_leaf": msl, "l2_regularization": l2}, cap))
    else:
        title = "max_bins and max_features"
        cap = min(1000, max(300, 2 * n_ref))
        for mb in (32, 64, 128):
            C.update(run_staged(f"max_bins={mb}", {**rp, "max_bins": mb}, cap))
        for mf in (0.5, 0.3):
            C.update(run_staged(f"max_features={mf}", {**rp, "max_features": mf}, cap))
    chosen, reason = H.select(C, ref)
    # compact md: per config, all checkpoints (long but complete); selection line at the end
    write_md(args.stage, title, ref_name, ref, C, chosen, reason)
    nxt = (chosen, C[chosen]) if chosen else (ref_name, ref)
    H.save({"ref": {ref_name: ref}, "cands": C, "_ref_next": {"name": nxt[0], "res": nxt[1]}},
           OUT / f"stage{args.stage}.json")
print(f"\nstage {args.stage} total {time.time() - T0:.0f}s", flush=True)
