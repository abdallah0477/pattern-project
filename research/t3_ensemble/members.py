"""Member registry for the T3 ensemble study (names are the score-cache keys)."""
from ens_core import Member

HGB_FINAL = dict(learning_rate=0.2, max_leaf_nodes=7, max_depth=4, min_samples_leaf=100, l2_regularization=0.0,
                 max_features=0.3, max_iter=250, early_stopping=False)


def svm(lc, lg, clip, aug="mix0.5", sub=None, tag=""):
    a = aug if isinstance(aug, str) else f"{aug[0]}{aug[1]}"
    return Member(f"svm_C{lc:g}_g{lg:g}_clip{clip:g}_{a}{tag}", "svm", aug=aug, clip=clip, sub=sub,
                  C=2.0 ** lc, gamma=2.0 ** lg)


SVM_REF = svm(3, -8, 2)
HGB_REF = Member("hgb_final", "hgb", **HGB_FINAL)
LR = Member("lr_C1_clip2", "lr", clip=2, C=1.0)
