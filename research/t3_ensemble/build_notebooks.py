"""Builds research/t3_ensemble/notebooks/0{1,2,3}_*.ipynb (nbformat, same pattern as tools/build_fs_nb.py).
The notebooks only LOAD saved results (results/leaderboard.json, results/scores/, results/latency.json, models/);
they never retrain. Execute with:
  .venv/bin/jupyter nbconvert --execute --to notebook --inplace research/t3_ensemble/notebooks/*.ipynb
"""
from pathlib import Path

import nbformat as nbf

NB = Path(__file__).resolve().parent / "notebooks"
NB.mkdir(exist_ok=True)

SETUP = """
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "2")
from pathlib import Path
HERE = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd() / "research" / "t3_ensemble"
sys.path.insert(0, str(HERE))
%matplotlib inline
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Markdown, display
import nbhelp as NH, ens_core as E
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 60); pd.set_option("display.max_rows", 200)
CONF = "confirm3x10"; SCREEN = "screen"
def show(df, cols):
    display(df[cols].round(2).reset_index(drop=True))
"""

PROTOCOL = """
## Validation protocol (no leakage)
* **Outer loop = leave-one-device-out**: train on device A, test on device B (A→B) and the reverse (B→A). All numbers
  in the tables are outer numbers on the unseen device: clean accuracy, the 13 stress scenarios of `src/stress.py`
  (gain/offset shifts, non-stationary noise, spikes, missing cells), and the held-out noise types H1–H3 (Laplace,
  Student-t, partial Gaussian) that are **never used for training or for any selection**.
* **Inner loop = stratified 5-fold over the ORIGINAL rows of the training device only.** Each inner fold augments only
  its inner-train originals, so augmented copies of one original row never land on both sides; the preprocessor is
  re-fitted inside every inner fold; inner-validation rows are scored clean and under the 13 stress scenarios (stress
  seed 50+fold, disjoint from the outer seeds). **Every hyperparameter choice, Platt calibrator, ensemble weight,
  gate threshold and stacking meta-learner is fitted on these out-of-fold scores only.** The test device is never
  touched while selecting.
* Inner objective **J = 0.5 · clean OOF accuracy + 0.5 · mean stressed OOF accuracy**.
* Leakage self-check (`leak_check.py`): shuffled training labels give chance accuracy, and asserts confirm that no
  original-row id or row content crosses any split.
* Decision rule vs SVM_REF of the same seed (pre-registered, `research/t3_models/harness.py`): **ADOPT** if clean is
  within 0.3 pt or McNemar p ≥ 0.05, stress mean ≥ ref and p5 ≥ ref + 1 (and held-out noise not worse by > 0.3);
  **EQUIV** if clean OK, stress mean ≥ ref − 0.3 and p5 ≥ ref − 1; else **WORSE**. Because the clean check is two-sided, a
  *significantly better* clean accuracy formally fails it; we mark those **EQUIV\\*** / **ADOPT\\***.
* Screening = outer seed 0, 3 stress seeds; confirmation (`confirm3x10`) = 3 outer seeds × 10 stress seeds.
* **Caveat**: hundreds of configurations are evaluated on the same two outer folds. Choices are made on inner J, but
  the best outer numbers are still optimistic; differences of about 0.1 clean or 0.5 p5 are noise.
"""


def nb(name, cells):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(c[1].strip()) if c[0] == "md" else nbf.v4.new_code_cell(c[1].strip())
               for c in cells]
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(n, NB / name)


COLS = ["name", "inner_J", "clean", "clean_sd", "clean_AB", "clean_BA", "st_mean", "st_p5", "hold", "sit_R", "stand_R",
        "latency_us", "verdicts"]

# ------------------------------------------------------------------------------------------------ 01
nb("01_svm_ensembles.ipynb", [
    ("md", """
# 01 — Ensembles built around the RBF-SVM
Goal: can an ensemble centred on the RBF-SVM (C 2³, γ 2⁻⁸, input clip ±2, mix0.5 augmentation; *SVM_REF*) beat it on
the unseen device, under the pre-registered rule? Members: the HGB finalist, logistic regression, XGBoost, SVMs with
other γ / C / clip / augmentation, bagged SVMs, a Laplacian (L1) kernel SVM.

**Combiners** (all fitted on inner OOF only): soft vote of Platt-calibrated probabilities with the weight chosen on
inner J (`soft_platt`), the same with a multinomial-LR calibrator on the 15 OvO decision values (`soft_lrcal`), equal
weights (`soft_equal`), geometric pooling (`logsoft`), rank averaging (`rank`), stacking with an LR meta-learner on
[SVM OvO decisions, log-probabilities of the others] (`stack_lr`), a gate that defers to the soft vote only when the
SVM's calibrated top-2 margin is below a threshold (`gate`), and hard majority vote (`vote`). Suffix `cleanOOF` =
calibrator / meta-learner fitted on clean OOF rows only (default: clean + stressed OOF rows); `Jrob` = weight search on
J_rob = 0.5 clean + 0.25 stress mean + 0.25 S5-noise-1.0.
"""),
    ("md", PROTOCOL),
    ("code", SETUP),
    ("md", "## 1. Leakage self-check"),
    ("code", 'print((E.OUT / "leak_check.md").read_text())'),
    ("md", "## 2. Confirmed leaderboard (3 outer seeds × 10 stress seeds), sorted by clean accuracy"),
    ("code", f"""
df = NH.frame(CONF).sort_values("clean", ascending=False)
show(df, {COLS})
"""),
    ("code", """
p = NH.bar_clean(df.head(30), "ens_leaderboard_clean", "Clean accuracy, confirmed configurations (top 30)")
"""),
    ("code", """
NH.pareto(df, "ens_pareto_clean_p5", "Clean vs stress p5 (confirmed; up-right is better)")
"""),
    ("code", """
NH.pareto(df, "ens_pareto_clean_heldout", "Clean vs held-out noise H1–H3 (never used in training/selection)", y="hold")
"""),
    ("md", "## 3. Screening leaderboard (outer seed 0, 3 stress seeds): every ensemble rule and member tried"),
    ("code", f"""
ds = NH.frame(SCREEN).sort_values("inner_J", ascending=False)
print(len(ds), "screened configurations")
show(ds[~ds.name.str.startswith("single:xgb")], {COLS})
"""),
    ("md", """
### Does inner J predict the outer result?
If the inner CV is a useful selector, configurations with higher inner J should also do better on the unseen device.
"""),
    ("code", """
d = ds.dropna(subset=["inner_J"])
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].scatter(d.inner_J, d.clean, s=12, c=NH.OKABE[0]); ax[0].set_xlabel("inner J (training device only)"); ax[0].set_ylabel("outer clean (%)")
ax[1].scatter(d.inner_J, d.st_mean, s=12, c=NH.OKABE[3]); ax[1].set_xlabel("inner J"); ax[1].set_ylabel("outer stress mean (%)")
from scipy.stats import spearmanr
ax[0].set_title(f"Spearman {spearmanr(d.inner_J, d.clean).statistic:.2f}"); ax[1].set_title(f"Spearman {spearmanr(d.inner_J, d.st_mean).statistic:.2f}")
NH.save(fig, "inner_vs_outer");
"""),
    ("md", """## 3b. Re-tuning the SVM: standalone vs as an ensemble member (screening; sparse C–γ grid, clip ±2, mix0.5)
Each cell is one SVM; left: its own inner J, middle: its own outer p5, right: inner J of `stack_lr[that SVM + HGB]`.
The best member is not necessarily the best standalone model."""),
    ("code", """
import re
L = NH.lb()
lcs, lgs = [1, 3, 5], [-10, -9, -8, -7]
def grid(fn):
    M = np.full((len(lcs), len(lgs)), np.nan)
    for i, lc in enumerate(lcs):
        for j, lg in enumerate(lgs):
            v = fn(lc, lg)
            if v is not None: M[i, j] = v
    return M
nm = lambda lc, lg: f"svm_C{lc}_g{lg}_clip2_mix0.5"
def single(k):
    return lambda lc, lg: (L.get(f"screen::single:{nm(lc, lg)}") or {}).get(k) if k == "inner_J" else ((L.get(f"screen::single:{nm(lc, lg)}") or {}).get(k) or [None])[0]
def member(lc, lg):
    key = f"screen::stack_lr[{nm(lc, lg)}+HGB]" if (lc, lg) != (3, -8) else "screen::stack_lr[SVM+HGB]"
    return (L.get(key) or {}).get("inner_J")
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
for a, (M, t) in zip(ax, ((grid(single("inner_J")), "SVM alone: inner J"), (grid(single("st_p5")), "SVM alone: outer p5"),
                          (grid(member), "stack_lr[SVM+HGB]: inner J"))):
    im = a.imshow(M, cmap="viridis"); a.grid(False); fig.colorbar(im, ax=a)
    a.set_xticks(range(len(lgs)), [f"2^{g}" for g in lgs]); a.set_yticks(range(len(lcs)), [f"2^{c}" for c in lcs])
    a.set_xlabel("gamma"); a.set_ylabel("C"); a.set_title(t)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]): a.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8, color="w")
NH.save(fig, "svm_C_gamma_heatmaps");
"""),
    ("md", "## 4. Ensemble weight sweep (inner OOF, J as a function of the SVM weight in soft_platt[SVM+HGB])"),
    ("code", """
L = NH.lb()
v = L[f"{CONF}::soft_platt[SVM+HGB]"]
fig, ax = plt.subplots(figsize=(7, 4))
for s, cur in enumerate(v["curves"]):
    for d, c in cur.items():
        w = [x[0][0] for x in c]; j = [x[1] for x in c]
        ax.plot(w, j, label=f"seed {s} {d}", color=NH.OKABE[(2 * s + (d == 'B->A')) % 8])
ax.set_xlabel("weight of the SVM (1 − weight of HGB)"); ax.set_ylabel("inner J (%)"); ax.legend(fontsize=7)
ax.set_title("soft vote SVM+HGB: inner-CV weight sweep (chosen weight = argmax)")
NH.save(fig, "weight_sweep_svm_hgb");
print("chosen weights:", [[i[d].get("w") for d in i] for i in v["info"]])
"""),
    ("code", """
k = f"{CONF}::gate[SVM+HGB]"
if k in L and L[k].get("curves"):
    fig, ax = plt.subplots(figsize=(7, 4))
    for s, cur in enumerate(L[k]["curves"]):
        for d, c in cur.items():
            ax.plot([x[0] for x in c], [x[1] for x in c], marker=".", label=f"seed {s} {d}", color=NH.OKABE[(2 * s + (d == 'B->A')) % 8])
    ax.set_xlabel("margin threshold t (defer to soft vote when SVM top-2 calibrated margin < t)"); ax.set_ylabel("inner J (%)")
    ax.set_title("gate[SVM+HGB]: inner-CV threshold sweep"); ax.legend(fontsize=7)
    NH.save(fig, "gate_sweep_svm_hgb")
    print("chosen t / fraction deferred (outer clean):", [[(i[d].get("t"), round(i[d].get("frac_deferred", 0), 3)) for d in i] for i in L[k]["info"]])
"""),
    ("md", "## 5. Per-scenario robustness of the main configurations"),
    ("code", """
main = [n for n in ["single:svm_C3_g-8_clip2_mix0.5", "single:hgb_final", "soft_platt[SVM+HGB]", "stack_lr[SVM+HGB]",
        "gate[SVM+HGB]"] + [n for n in df.name.head(6)] if f"{CONF}::{n}" in L]
main = list(dict.fromkeys(main))
NH.scen_heatmap(main, "ens_scenario_heatmap", "Accuracy per stress scenario (confirmed)", CONF);
NH.noise_curves(main, "ens_noise_curves", "Accuracy vs S5 noise level (confirmed)", CONF);
"""),
    ("md", "## 6. Conclusions"),
    ("code", 'print((E.OUT / "conclusions_ensembles.md").read_text() if (E.OUT / "conclusions_ensembles.md").exists() else "see SUMMARY.md")'),
])

# ------------------------------------------------------------------------------------------------ 02
nb("02_xgboost.ipynb", [
    ("md", """
# 02 — XGBoost: structure sweeps and comparison with the SVM
XGBoost (hist) on the same pipeline and augmentation (mix0.5 unless stated), one factor at a time from a
depth-4, lr-0.2 default, then a combined refinement. Tree counts 100/250/500(/1000) come from one fit
(`predict_proba(iteration_range=(0, k))`), so each checkpoint is its own configuration.

Sweeps: X1 growth policy and size (depthwise max_depth 2–8; lossguide max_leaves 4–31); X2 learning rate × trees;
X3 row/column sampling (subsample, colsample_bytree / bylevel / bynode); X4 regularisation (min_child_weight, gamma,
reg_lambda, reg_alpha) and max_bin; X5 the dart booster and gblinear (contrast); X6 augmentation variants and the
refined combination. Selection by **inner J** (training device only), never by outer numbers.
"""),
    ("md", PROTOCOL),
    ("code", SETUP),
    ("code", f"""
ds = NH.frame(SCREEN)
x = ds[ds.name.str.startswith("single:xgb")].copy()
x["cfg"] = x.name.str.replace("single:xgb_", "")
print(len(x), "XGB configurations screened (outer seed 0, 3 stress seeds)")
ref = ds[ds.name.isin(["single:svm_C3_g-8_clip2_mix0.5", "single:hgb_final"])]
show(pd.concat([ref, x.sort_values("inner_J", ascending=False)]), {COLS})
"""),
    ("md", "## Sweep plots"),
    ("code", """
def get(c):
    r = x[x.cfg == c]
    return None if r.empty else r.iloc[0]
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for k, n in enumerate((100, 250, 500)):
    pts = [(d, get(f"d{d}_n{n}")) for d in (2, 3, 4, 5, 6, 8)]
    pts = [(d, r) for d, r in pts if r is not None]
    ax[0].plot([d for d, _ in pts], [r.clean for _, r in pts], marker="o", label=f"{n} trees", color=NH.OKABE[k])
    ax[1].plot([d for d, _ in pts], [r.st_p5 for _, r in pts], marker="o", label=f"{n} trees", color=NH.OKABE[k])
    ax[2].plot([d for d, _ in pts], [r.inner_J for _, r in pts], marker="o", label=f"{n} trees", color=NH.OKABE[k])
for a, t in zip(ax, ("outer clean (%)", "outer stress p5 (%)", "inner J (%)")):
    a.set_xlabel("max_depth (depthwise, lr 0.2)"); a.set_ylabel(t); a.legend()
fig.suptitle("XGB: tree depth"); NH.save(fig, "xgb_depth");
"""),
    ("code", """
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, lr in enumerate(("0.05", "0.1", "0.2", "0.3")):
    pre = f"d4_lr{lr}_n" if lr != "0.2" else "d4_n"
    s = x[x.cfg.str.startswith(pre)].copy()
    s["n"] = s.cfg.str.split("_n").str[-1].astype(int); s = s.sort_values("n")
    ax[0].plot(s.n, s.clean, marker="o", label=f"lr {lr}", color=NH.OKABE[k]); ax[1].plot(s.n, s.st_p5, marker="o", label=f"lr {lr}", color=NH.OKABE[k])
for a, t in zip(ax, ("outer clean (%)", "outer stress p5 (%)")):
    a.set_xscale("log"); a.set_xlabel("trees (log)"); a.set_ylabel(t); a.legend()
fig.suptitle("XGB depth 4: learning rate × number of trees"); NH.save(fig, "xgb_lr_trees");
"""),
    ("code", """
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, (pre, lab) in enumerate((("d4_cst", "colsample_bytree"), ("d4_csl", "colsample_bylevel"), ("d4_csn", "colsample_bynode"), ("d4_ss", "subsample"))):
    s = x[x.cfg.str.match(rf"^{pre}[0-9.]+_n250$")].copy()
    if s.empty:
        continue
    s["v"] = s.cfg.str[len(pre):].str.replace("_n250", "").astype(float)
    b = get("d4_n250")
    s = pd.concat([s, pd.DataFrame([dict(v=1.0, clean=b.clean, st_p5=b.st_p5)])]).sort_values("v")
    ax[0].plot(s.v, s.clean, marker="o", label=lab, color=NH.OKABE[k]); ax[1].plot(s.v, s.st_p5, marker="o", label=lab, color=NH.OKABE[k])
for a, t in zip(ax, ("outer clean (%)", "outer stress p5 (%)")):
    a.set_xlabel("fraction sampled (1.0 = default)"); a.set_ylabel(t); a.legend()
fig.suptitle("XGB depth 4, 250 trees: row / column sampling"); NH.save(fig, "xgb_colsample");
"""),
    ("code", """
reg = x[x.cfg.str.contains("mcw|gam|lam|alpha|bin|dart|lg|cs|ss") & ~x.cfg.str.contains("gblinear")
        & (x.cfg.str.endswith("_n250") | ~x.cfg.str.contains("_n"))].sort_values("inner_J")
r0 = get("d4_n250")
fig, ax = plt.subplots(1, 2, figsize=(13, 7), sharey=True)
ax[0].barh(reg.cfg, reg.inner_J - r0.inner_J, color=NH.OKABE[0]); ax[0].set_xlabel("Δ inner J vs d4 / lr 0.2 / 250 trees (pt)")
ax[1].barh(reg.cfg, reg.st_p5 - r0.st_p5, color=NH.OKABE[1]); ax[1].set_xlabel("Δ outer stress p5 (pt)")
for a in ax: a.axvline(0, color="k", lw=0.8)
fig.suptitle("XGB X3–X5: sampling, regularisation, binning, dart (250 trees, screening)"); NH.save(fig, "xgb_regularisation");
print("gblinear (linear booster, contrast):"); show(x[x.cfg.str.contains("gblinear")], ["name", "inner_J", "clean", "st_p5", "hold"])
"""),
    ("code", """
top = x.sort_values("inner_J", ascending=False).head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 5.5))
col = [NH.OKABE[3] if c == "d4_n500" else NH.OKABE[0] for c in top.cfg]
ax.barh(top.cfg, top.inner_J, color=col); ax.set_xlim(top.inner_J.min() - 0.15, top.inner_J.max() + 0.05)
ax.set_xlabel("inner J (%) — training device only"); ax.set_title("XGB: top 15 of all screened configurations by inner J (finalist d4_n500 highlighted)")
NH.save(fig, "xgb_innerJ_top15");
"""),
    ("md", "## XGB finalists (confirmed, 3 outer seeds × 10 stress seeds)"),
    ("code", f"""
dc = NH.frame(CONF)
show(dc[dc.name.str.startswith("single:")].sort_values("clean", ascending=False), {COLS})
"""),
    ("md", "## Conclusions"),
    ("code", 'print((E.OUT / "conclusions_xgb.md").read_text() if (E.OUT / "conclusions_xgb.md").exists() else "see SUMMARY.md")'),
])

# ------------------------------------------------------------------------------------------------ 03
nb("03_comparison.ipynb", [
    ("md", """
# 03 — Final comparison: SVM vs XGBoost vs HGB vs ensembles
All finalists on the same 3 outer seeds × 10 stress seeds, same augmented data per seed, same rule. Latency is
single-row, 1 thread, raw 561-vector → `transform_row` → model(s) → combiner.
"""),
    ("md", PROTOCOL),
    ("code", SETUP),
    ("code", """
import json
FIN = json.load(open(E.OUT / "finalists.json"))
df = NH.frame(CONF)
d = df[df.name.isin(FIN["all"])].sort_values("clean", ascending=False)
show(d, %s)
""" % COLS),
    ("code", """
NH.bar_clean(d, "final_leaderboard_clean", "Finalists: clean accuracy (mean ± sd over 3 outer seeds)");
NH.pareto(d, "final_pareto_clean_p5", "Finalists: clean vs stress p5", label_top=20);
NH.latency_plot(d, "final_accuracy_vs_latency", "Finalists: clean accuracy vs single-row latency");
NH.scen_heatmap(list(d.name), "final_scenario_heatmap", "Finalists: accuracy per scenario", CONF);
NH.noise_curves(list(d.name), "final_noise_curves", "Finalists: accuracy vs S5 noise level", CONF);
"""),
    ("md", "## Per-class precision / recall / F1 and confusion matrices"),
    ("code", """
display(NH.prf_table(list(d.name), CONF).round(2))
for n in d.name:
    NH.confusion(n, "cm_" + n.replace("single:", "").replace("[", "_").replace("]", "").replace("+", "_"), CONF)
"""),
    ("md", "## Disagreement analysis (clean outer predictions, seed 0, both directions)"),
    ("code", """
y = E.true_pooled()
M = {k: NH.clean_preds(v) for k, v in FIN["members_for_disagreement"].items()}
names = list(M)
A = np.array([[np.mean(M[a] == M[b]) * 100 for b in names] for a in names])
W = np.array([[int(np.sum((M[a] == y) & (M[b] != y))) for b in names] for a in names])
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for a_, Mx, t in ((ax[0], A, "agreement (%)"), (ax[1], W, "row = right, column = wrong (count)")):
    a_.imshow(Mx, cmap="cividis"); a_.grid(False)
    a_.set_xticks(range(len(names)), names, rotation=30); a_.set_yticks(range(len(names)), names); a_.set_title(t)
    for i in range(len(names)):
        for j in range(len(names)):
            a_.text(j, i, f"{Mx[i, j]:.1f}" if Mx.dtype.kind == "f" else f"{Mx[i, j]}", ha="center", va="center", fontsize=8,
                    color="white" if Mx[i, j] < Mx.max() * 0.6 else "black")
NH.save(fig, "disagreement");
err = {k: v != y for k, v in M.items()}
allwrong = np.logical_and.reduce(list(err.values()))
print("rows all models get wrong:", int(allwrong.sum()), "of", len(y))
cls = pd.Series(y[allwrong]).map(dict(enumerate(NH.CLASSES))).value_counts()
print("their true classes:"); print(cls)
"""),
    ("md", """## Deployable final models (fitted on A + B)
Members are fitted on all labelled rows of both devices (plus augmentation); the combiner state comes from inner
5-fold OOF over the original A+B rows (stratified by class × device), same protocol as the study. No unseen device is
left, so these files have no test accuracy of their own: their expected performance is the leave-one-device-out
result of the same configuration above. Checked: `predict_row` (single-row path) equals batch `predict`."""),
    ("code", """
rows = []
for j in sorted((E.ROOT / "models").glob("final_*.json")):
    s = json.load(open(j))
    rows.append(dict(file=j.with_suffix(".joblib").name, members=" + ".join(s["members"]), rule=s["rule"]["kind"],
                     inner_OOF_J=s.get("inner_oof_J"), combiner=str(s.get("combiner_state"))[:80],
                     predict_row_eq_predict=s["predict_row_equals_predict"], rows_checked=s["rows_checked"],
                     latency_us=round(s["latency_us_predict_row_1thread"])))
display(pd.DataFrame(rows))
"""),
    ("md", "## Final verdict"),
    ("code", 'print((E.OUT / "conclusions_final.md").read_text() if (E.OUT / "conclusions_final.md").exists() else "see SUMMARY.md")'),
])
print("notebooks written to", NB)
