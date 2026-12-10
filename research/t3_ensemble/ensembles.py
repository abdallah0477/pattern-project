"""Registry of ensembles: name -> (rule, [member names]). Rules are documented in ens_combine.py.
Every member of batches.py is also available as 'single:<member>' (its own prediction).
"""
import batches

S = "svm_C3_g-8_clip2_mix0.5"
H = "hgb_final"
LRm = "lr_C1_clip2"
ENS = {}


def single_all():
    for ms in batches.B.values():
        for m in ms:
            for n in m.out_names():
                ENS[f"single:{n}"] = (dict(kind="single"), [n])


single_all()


def add_pair_family(tag, other):
    """The standard set of SVM-centred rules for SVM_REF + other member(s)."""
    mem = [S] + (other if isinstance(other, list) else [other])
    ENS[f"soft_platt[{tag}]"] = (dict(kind="soft", cal="platt"), mem)
    ENS[f"soft_lrcal[{tag}]"] = (dict(kind="soft", cal="lrcal"), mem)
    ENS[f"soft_equal[{tag}]"] = (dict(kind="soft", cal="platt", w=[1 / len(mem)] * len(mem)), mem)
    ENS[f"logsoft_platt[{tag}]"] = (dict(kind="logsoft", cal="platt"), mem)
    ENS[f"rank[{tag}]"] = (dict(kind="rank", cal="platt"), mem)
    ENS[f"stack_lr[{tag}]"] = (dict(kind="stack"), mem)
    ENS[f"stack_lr_cleanOOF[{tag}]"] = (dict(kind="stack", rows="clean"), mem)
    ENS[f"gate[{tag}]"] = (dict(kind="gate", cal="platt"), mem)
    ENS[f"soft_platt_cleanOOF[{tag}]"] = (dict(kind="soft", cal="platt", rows="clean"), mem)
    if len(mem) >= 3:
        ENS[f"vote[{tag}]"] = (dict(kind="vote"), mem)


ENS["cal_single:svm_platt"] = (dict(kind="cal_single", cal="platt"), [S])
ENS["cal_single:svm_lrcal"] = (dict(kind="cal_single", cal="lrcal"), [S])
add_pair_family("SVM+HGB", H)
add_pair_family("SVM+LR", LRm)
add_pair_family("SVM+HGB+LR", [H, LRm])


def fam(first, others, tag, rules=("soft_platt", "stack_lr", "gate", "soft_equal")):
    mem = [first] + others
    R = dict(soft_platt=dict(kind="soft", cal="platt"), stack_lr=dict(kind="stack"),
             gate=dict(kind="gate", cal="platt"), soft_equal=dict(kind="soft", cal="platt", w=[1 / len(mem)] * len(mem)),
             logsoft_platt=dict(kind="logsoft", cal="platt"), rank=dict(kind="rank", cal="platt"),
             soft_lrcal=dict(kind="soft", cal="lrcal"), vote=dict(kind="vote"))
    for r in rules:
        ENS[f"{r}[{tag}]"] = (R[r], mem)


# SVM re-tuned as an ensemble member: every svmdiv SVM + HGB
for m in batches.B["svmdiv"]:
    fam(m.name, [H], f"{m.name}+HGB", rules=("soft_platt", "stack_lr"))
    fam(S, [m.name], f"SVM+{m.name}", rules=("soft_platt", "soft_equal"))           # two-SVM diversity pairs
    fam(S, [m.name, H], f"SVM+{m.name}+HGB", rules=("soft_platt", "stack_lr"))
# bagging
BAGS = [m.name for m in batches.B["svmbag"]]
ENS["soft_equal[bag7]"] = (dict(kind="soft", cal="platt", w=[1 / 7] * 7), BAGS)
ENS["vote[bag7]"] = (dict(kind="vote"), BAGS)
ENS["soft_equal[SVM+bag7]"] = (dict(kind="soft", cal="platt", w=[1 / 8] * 8), [S] + BAGS)
ENS["soft_equal[bag7+HGBx7]"] = (dict(kind="soft", cal="platt", w=[0.5 / 7] * 7 + [0.5]), BAGS + [H])
# multi-SVM diversity (gamma / clip / augmentation) with equal weights
DIV = ["svm_C3_g-9_clip2_mix0.5", "svm_C3_g-7_clip2_mix0.5", "svm_C3_g-8_clip1.5_mix0.5", "svm_C3_g-8_clip3_mix0.5",
       "svm_C3_g-8_clip2_base", "svm_C3_g-8_clip2_mix1.0"]
ENS["soft_equal[SVM+div6]"] = (dict(kind="soft", cal="platt", w=[1 / 7] * 7), [S] + DIV)
ENS["vote[SVM+div6]"] = (dict(kind="vote"), [S] + DIV)
ENS["soft_equal[SVM+div6+HGB]"] = (dict(kind="soft", cal="platt", w=[0.5 / 7] * 7 + [0.5]), [S] + DIV + [H])
ENS["stack_lr[SVM+div6+HGB]"] = (dict(kind="stack"), [S] + DIV + [H])
# Laplacian kernel member
for m in batches.B["lap"]:
    ENS[f"single:{m.name}"] = (dict(kind="single"), [m.name])
    fam(S, [m.name], f"SVM+{m.name}", rules=("soft_platt", "soft_equal"))
    fam(S, [m.name, H], f"SVM+{m.name}+HGB", rules=("soft_platt", "stack_lr"))

# robustness-weighted inner objective (Jrob) for the weight / threshold search
for tag, mem in (("SVM+HGB", [S, H]),):
    ENS[f"soft_platt_Jrob[{tag}]"] = (dict(kind="soft", cal="platt", obj="Jrob"), mem)
    ENS[f"gate_Jrob[{tag}]"] = (dict(kind="gate", cal="platt", obj="Jrob"), mem)

# noise-robust members to lift p5 (the ADOPT barrier)
H10 = "hgb_final_mix1.0"
S10 = "svm_C3_g-8_clip2_mix1.0"
for m in batches.B["extra"]:
    ENS[f"single:{m.name}"] = (dict(kind="single"), [m.name])
fam(S, [H10], "SVM+HGBmix1.0", rules=("soft_platt", "stack_lr", "soft_equal"))
fam(S, [H, H10], "SVM+HGB+HGBmix1.0", rules=("soft_platt", "stack_lr"))
fam(S, [S10, H], "SVM+SVMmix1.0+HGB", rules=("soft_platt", "stack_lr", "soft_equal"))
fam(S, [S10, H, H10], "SVM+SVMmix1.0+HGB+HGBmix1.0", rules=("soft_platt", "stack_lr", "soft_equal"))
for r in ("soft_platt",):
    for tag, mem in (("SVM+SVMmix1.0+HGB", [S, S10, H]), ("SVM+SVMmix1.0+HGB+HGBmix1.0", [S, S10, H, H10])):
        ENS[f"{r}_Jrob[{tag}]"] = (dict(ENS[f"{r}[{tag}]"][0], obj="Jrob"), mem)

# noise specialists: margin gate (low SVM margin -> soft vote with the specialist), stacking, soft vote
for m in batches.B["noisespec"]:
    ENS[f"single:{m.name}"] = (dict(kind="single"), [m.name])
NS = [m.name for m in batches.B["noisespec"]]
for sp in NS:
    fam(S, [sp], f"SVM+{sp}", rules=("gate", "soft_platt", "stack_lr"))
    fam(S, [H, sp], f"SVM+HGB+{sp}", rules=("soft_platt", "stack_lr"))
    ENS[f"gate_Jrob[SVM+{sp}]"] = (dict(kind="gate", cal="platt", obj="Jrob"), [S, sp])
    ENS[f"soft_platt_Jrob[SVM+HGB+{sp}]"] = (dict(kind="soft", cal="platt", obj="Jrob"), [S, H, sp])
fam(S, [H] + NS, "SVM+HGB+3spec", rules=("stack_lr", "soft_platt"))

# XGB members
for xg in ("xgb_d3_n500", "xgb_d4_n500", "xgb_lg7_n500"):
    fam(S, [xg], f"SVM+{xg}", rules=("soft_platt", "stack_lr", "gate", "soft_equal", "logsoft_platt"))
    fam(S, [H, xg], f"SVM+HGB+{xg}", rules=("soft_platt", "stack_lr", "gate", "soft_equal", "vote"))
fam(S, [H, "xgb_d4_n500", LRm], "SVM+HGB+xgb_d4_n500+LR", rules=("soft_platt", "stack_lr"))
fam(S, [H, "xgb_d4_n500", "hgb_final_mix1.0"], "SVM+HGB+xgb_d4_n500+HGBmix1.0", rules=("soft_platt", "stack_lr"))
fam(S, ["svm_C3_g-7_clip2_mix0.5", "svm_C3_g-9_clip2_mix0.5", H, "xgb_d4_n500"], "SVM+g-7+g-9+HGB+xgb_d4_n500",
    rules=("stack_lr", "soft_platt"))

# combinations of the noise specialist with XGB; Jrob weight search
SP = "svm_C3_g-8_clip2_noise1.0"
X4 = "xgb_d4_n500"
for tag, mem in ((f"SVM+{X4}+{SP}", [S, X4, SP]), (f"SVM+HGB+{X4}+{SP}", [S, H, X4, SP]),
                 ("SVM+HGB+hgb_final_noise1.0", [S, H, "hgb_final_noise1.0"]), (f"SVM+HGB+{X4}", [S, H, X4]),
                 (f"SVM+{X4}", [S, X4])):
    ENS[f"soft_platt_Jrob[{tag}]"] = (dict(kind="soft", cal="platt", obj="Jrob"), mem)
    if f"stack_lr[{tag}]" not in ENS:
        ENS[f"stack_lr[{tag}]"] = (dict(kind="stack"), mem)

# X3 colsample variants that beat xgb_d4_n500 on inner J at screening: substitute them into the SVM+XGB ensembles
for xc in ("xgb_d4_csn0.1_n250", "xgb_d4_cst0.3_n250", "xgb_d4_ss0.8_csn0.3_n250"):
    ENS[f"soft_platt_Jrob[SVM+{xc}+{SP}]"] = (dict(kind="soft", cal="platt", obj="Jrob"), [S, xc, SP])
    ENS[f"stack_lr[SVM+{xc}]"] = (dict(kind="stack"), [S, xc])
    ENS[f"soft_platt[SVM+{xc}]"] = (dict(kind="soft", cal="platt"), [S, xc])
