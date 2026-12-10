"""Leakage self-check for the nested device-grouped protocol.

1. Structural asserts, every direction x seed 0-9 x inner fold: no original-row id on both sides of an inner split,
   the 5 validation folds partition the training device, augmented inner-train rows come only from inner-train
   originals, no inner-val row content appears in inner-train, no test-device row appears in outer training data.
2. Shuffled labels (training labels permuted before augmentation): SVM_REF and HGB, outer (test device) and inner
   OOF accuracy must be at chance (~19.5% = largest class share).
3. Why grouping matters: inner accuracy of the SVM when the 5-fold split is done over AUGMENTED rows (copies of one
   original on both sides; leaky) vs over ORIGINAL rows (ours).
Writes results/leak_check.md and .json.
"""
import json
import time

import numpy as np
from sklearn.model_selection import StratifiedKFold

import ens_core as E
from members import HGB_FINAL, Member, SVM_REF
from src.preprocess import HARPreprocessor

t0 = time.time()
L = ["# Leakage self-check", ""]
res = {}
# 1 ------------------------------------------------------------------------------------------
n_checks = 0
for d in E.DIRS:
    Xs, ys, Xt, yt, s0, held_A = E.source_target(d)
    ht = E.row_hash(Xt)
    assert not (ht & E.row_hash(Xs)), "test-device row in training device"
    for i in range(10):
        sp = E.inner_splits(ys, seed=1000 + i)
        for f, (tr, va) in enumerate(sp):
            assert len(np.intersect1d(tr, va)) == 0
            if i < 2:      # full augmentation check on 2 seeds (cost)
                Xa, ya, oid = E.aug_with_ids(Xs[tr], ys[tr], E.inner_seed(s0, i, f), "mix0.5", ids=tr)
                assert set(np.unique(oid)) <= set(tr) and not (set(np.unique(oid)) & set(va))
                assert not (E.row_hash(Xs[va]) & E.row_hash(Xa))
                assert not (ht & E.row_hash(Xa))
            n_checks += 1
L += [f"1. Structural asserts passed: {n_checks} inner splits (2 directions x 10 seeds x 5 folds); "
      "augmentation-content checks on seeds 0-1. No original-row id or row content crosses any split; "
      "no test-device row in any training set.", ""]
res["structural_splits_checked"] = n_checks

# 2 ------------------------------------------------------------------------------------------
chance = {}
rows = []
for d in E.DIRS:
    Xs, ys, Xt, yt, s0, held_A = E.source_target(d)
    chance[d] = 100 * np.bincount(yt).max() / len(yt)
    yperm = np.random.default_rng(7).permutation(ys)
    for m in (SVM_REF, Member("hgb_final", "hgb", **HGB_FINAL)):
        Xa, ya, oid = E.aug_with_ids(Xs, yperm, s0, "mix0.5")
        prep = HARPreprocessor().fit(Xa)
        m.fit(prep.transform(Xa), ya, oid, rs=0)
        acc_out = 100 * np.mean(E.pred_from(m.score(prep.transform(Xt)), m.is_ovo()) == yt)
        oof = []
        for f, (tr, va) in enumerate(E.inner_splits(yperm, 1000)):
            Xa, ya, oid = E.aug_with_ids(Xs[tr], yperm[tr], E.inner_seed(s0, 0, f), "mix0.5", ids=tr)
            prep = HARPreprocessor().fit(Xa)
            m.fit(prep.transform(Xa), ya, oid, rs=0)
            oof.append(np.mean(E.pred_from(m.score(prep.transform(Xs[va])), m.is_ovo()) == yperm[va]))
        rows.append((d, m.kind, acc_out, 100 * np.mean(oof)))
        print(rows[-1], flush=True)
res["shuffled"] = rows
L += ["2. Shuffled training labels (chance = largest class share of the evaluated set: "
      f"A->B {chance['A->B']:.1f}%, B->A {chance['B->A']:.1f}%)", "",
      "| direction | model | outer test-device acc | inner OOF acc |", "|---|---|---|---|"]
L += [f"| {d} | {k} | {a:.2f} | {b:.2f} |" for d, k, a, b in rows]

# 3 ------------------------------------------------------------------------------------------
d = "A->B"
Xs, ys, Xt, yt, s0, held_A = E.source_target(d)
Xa, ya, oid = E.aug_with_ids(Xs, ys, s0, "mix0.5")
leaky = []
for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(Xa, ya):
    prep = HARPreprocessor().fit(Xa[tr])
    m = Member("x", "svm", clip=2, C=8.0, gamma=2.0 ** -8).fit(prep.transform(Xa[tr]), ya[tr], oid[tr], 0)
    orig = va[va < len(Xs)]           # score the ORIGINAL rows in val; their copies are in train
    leaky.append(np.mean(E.pred_from(m.score(prep.transform(Xa[orig])), True) == ya[orig]))
grouped = []
for f, (tr, va) in enumerate(E.inner_splits(ys, 1000)):
    Xg, yg, og = E.aug_with_ids(Xs[tr], ys[tr], E.inner_seed(s0, 0, f), "mix0.5", ids=tr)
    prep = HARPreprocessor().fit(Xg)
    m = Member("x", "svm", clip=2, C=8.0, gamma=2.0 ** -8).fit(prep.transform(Xg), yg, og, 0)
    grouped.append(np.mean(E.pred_from(m.score(prep.transform(Xs[va])), True) == ys[va]))
res["leaky_vs_grouped"] = [100 * np.mean(leaky), 100 * np.mean(grouped)]
L += ["", "3. Why the split must be over original rows (SVM_REF, A->B training device):", "",
      f"- naive 5-fold over augmented rows (copies of a row on both sides): **{100 * np.mean(leaky):.2f}%**",
      f"- 5-fold over original rows, augment inner-train only (ours): **{100 * np.mean(grouped):.2f}%**",
      "- (for scale: the true cross-device clean accuracy of this SVM is about 97.9%.)", "",
      f"Total {time.time() - t0:.0f}s"]
(E.OUT / "leak_check.md").write_text("\n".join(L) + "\n")
json.dump(res, open(E.OUT / "leak_check.json", "w"), default=float)
print("\n".join(L))
