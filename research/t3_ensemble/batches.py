"""Named batches of members (score-cache keys = member names; xgb stages add _n<trees>)."""
from members import HGB_FINAL, HGB_REF, LR, SVM_REF, Member, svm

B = {}
B["refs"] = [SVM_REF, HGB_REF, LR]


def xgb(name, stages=(100, 250, 500), aug="mix0.5", st=0, **p):
    if st:
        stages = (100, 250)
    q = dict(max_depth=4, learning_rate=0.2, max_bin=256)
    q.update(p)
    return Member("xgb_" + name, "xgb", aug=aug, stages=list(stages) if stages else None, **q)


# X1 structure: depthwise depth 2..8 (lr 0.2; trees 100/250/500 from one fit), lossguide leaves
B["xgb1"] = ([xgb(f"d{dp}", max_depth=dp) for dp in (2, 3, 4, 5, 6, 8)]
             + [xgb(f"lg{lv}", grow_policy="lossguide", max_depth=0, max_leaves=lv) for lv in (4, 7, 15, 31)])
# X2 learning rate x trees
B["xgb2"] = ([xgb(f"d4_lr{lr:g}", stages=(100, 250, 500, 1000), max_depth=4, learning_rate=lr) for lr in (0.05, 0.1)]
             + [xgb("d4_lr0.3", stages=(50, 100, 250), max_depth=4, learning_rate=0.3)])
# X3 row / column sampling (depth 4, lr 0.2)
B["xgb3"] = ([xgb(st=1, name=f"d4_cst{c:g}", colsample_bytree=c) for c in (0.3, 0.5)]
             + [xgb(st=1, name=f"d4_csl{c:g}", colsample_bylevel=c) for c in (0.3, 0.5)]
             + [xgb(st=1, name=f"d4_csn{c:g}", colsample_bynode=c) for c in (0.1, 0.3, 0.5)]
             + [xgb(st=1, name=f"d4_ss{s:g}", subsample=s) for s in (0.5, 0.8)]
             + [xgb(st=1, name="d4_ss0.8_csn0.3", subsample=0.8, colsample_bynode=0.3)])
# X4 regularisation and binning
B["xgb4"] = ([xgb(st=1, name=f"d4_mcw{w:g}", min_child_weight=w) for w in (5, 20, 50)]
             + [xgb(st=1, name=f"d4_gam{g:g}", gamma=g) for g in (0.5, 2.0)]
             + [xgb(st=1, name=f"d4_lam{l:g}", reg_lambda=l) for l in (5.0, 20.0)]
             + [xgb(st=1, name="d4_alpha1", reg_alpha=1.0)]
             + [xgb(st=1, name=f"d4_bin{b}", max_bin=b) for b in (32, 64)])
# X5 boosters: dart, gblinear
B["xgb5"] = ([xgb(f"d4_dart{r:g}", stages=None, booster="dart", rate_drop=r, skip_drop=0.5, n_estimators=250)
              for r in (0.1, 0.3)]
             + [xgb(f"gblinear_lam{l:g}", stages=None, booster="gblinear", learning_rate=0.5, n_estimators=200,
                    reg_lambda=l, reg_alpha=0.0, max_depth=None, max_bin=None) for l in (0.0, 1.0)])


# S1 SVM diversity / re-tune as an ensemble member (one change at a time from SVM_REF, plus a small C x gamma grid)
B["svmdiv"] = ([svm(3, lg, 2) for lg in (-10, -9, -7)] + [svm(lc, -8, 2) for lc in (1, 5)]
               + [svm(3, -8, c) for c in (1.5, 3)] + [svm(1, -7.5, 1.5), svm(5, -9, 2), svm(1, -9, 2)]
               + [svm(3, -8, 2, aug=a) for a in ("base", ("mix", 1.0), ("mix", 0.3), ("noise", 0.2))])
# S2 bagged SVMs: 80% of the ORIGINAL rows (with their augmented copies), 7 bags
B["svmbag"] = [svm(3, -8, 2, sub=(0.8, b), tag=f"_bag{b}") for b in range(7)]
# S3 Laplacian (L1) kernel SVM, gamma around 1/median L1 distance (~2^-8.3 for clipped 360-dim rows)
B["lap"] = [Member(f"lapsvm_C{lc}_g{lg}_clip2", "lapsvm", clip=2, C=2.0 ** lc, gamma=2.0 ** lg)
            for lc, lg in ((3, -9), (3, -10))]

# E1 extra noise-robust tree members (HGB finalist trained with heavier extra-copy noise)
B["extra"] = [Member("hgb_final_mix1.0", "hgb", aug=("mix", 1.0), **HGB_FINAL),
              Member("hgb_final_mix0.3", "hgb", aug=("mix", 0.3), **HGB_FINAL)]

# E2 noise specialists (both augmented copies carry Gaussian noise 1.0) for gated / stacked ensembles
B["noisespec"] = [svm(3, -8, 2, aug=("noise", 1.0)), svm(3, -9, 2, aug=("noise", 1.0)),
                  Member("hgb_final_noise1.0", "hgb", aug=("noise", 1.0), **HGB_FINAL)]

# confirmation members (3 outer seeds x 10 stress seeds); names identical to screening members -> seed-0 inner reused
_by = {m.name: m for k in ("svmdiv", "extra", "noisespec") for m in B[k]}
B["confirm_misc"] = [_by[n] for n in ("svm_C3_g-8_clip2_mix1.0", "svm_C3_g-8_clip1.5_mix0.5",
                                      "svm_C1_g-7.5_clip1.5_mix0.5", "hgb_final_mix1.0")]
B["confirm_xgb"] = [m for m in B["xgb1"] if m.name in ("xgb_d3", "xgb_d4")]

B["confirm_spec"] = [m for m in B["noisespec"] if m.name in ("svm_C3_g-8_clip2_noise1.0", "hgb_final_noise1.0")]

B["confirm_g"] = [_by[n] for n in ("svm_C3_g-7_clip2_mix0.5", "svm_C3_g-9_clip2_mix0.5")]


def get(name):
    return B[name]

# X3 winners on inner J (beat xgb_d4_n500 96.22): confirm on outer seeds 0,1,2
B["confirm_xgb3"] = [m for m in B["xgb3"] if m.name in ("xgb_d4_csn0.1", "xgb_d4_cst0.3")]

# C1 chi-squared kernel SVM: exp(-gamma * sum (x-y)^2/(x+y)) on the clipped input shifted by +clip (chi2 needs x >= 0).
# One chi2 distance matrix per fold, a (C, gamma) grid of SVMs on it. gamma grid spans gamma * median chi2 distance
# from ~0.2 to ~7 (median ~117 at clip 2, ~81 at clip 3; the RBF reference sits at gamma * median sq. dist ~1.7).
CHI2_GRID = [(lc, lg) for lc in (1, 3, 5, 7) for lg in (-9, -8, -7, -6, -5, -4)]
B["chi2"] = [Member(f"chi2svm_clip{c:g}", "chi2svm", clip=c, grid=CHI2_GRID) for c in (2, 3)]
B["chi2_ref"] = [m for m in B["refs"] if m.name == "svm_C3_g-8_clip2_mix0.5"]
