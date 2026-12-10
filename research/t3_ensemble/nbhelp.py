"""Plotting / loading helpers for the T3 ensemble notebooks. Reads saved results only (no training).
Colours: Okabe-Ito (colourblind-safe)."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ens_core as E

FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(exist_ok=True)
OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
CLASSES = ["Walk", "Upstairs", "Downstairs", "Sit", "Stand", "Lay"]
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.prop_cycle": plt.cycler(color=OKABE)})


def lb():
    return E.lb_load()


def lat():
    p = E.OUT / "latency.json"
    return json.load(open(p)) if p.exists() else {}


def frame(tag=None, prefix=None):
    L, T = lb(), lat()
    rows = []
    for k, v in L.items():
        t, nm = k.split("::", 1)
        if (tag and t != tag) or (prefix and not nm.startswith(prefix)):
            continue
        rows.append(dict(tag=t, name=nm, clean=v["clean"][0], clean_sd=v["clean"][1], clean_AB=v["clean_AB"][0],
                         clean_BA=v["clean_BA"][0], st_mean=v["st_mean"][0], st_p5=v["st_p5"][0], st_p5_sd=v["st_p5"][1],
                         hold=v["hold"][0], inner_J=v.get("inner_J"), sit_R=v["rec"][3], stand_R=v["rec"][4],
                         verdicts=",".join(v["verdicts"]), mcnemar=v["mcnemar"],
                         latency_us=T.get(nm, {}).get("total_us"), n_seeds=len(v["seeds"])))
    return pd.DataFrame(rows)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight")
    return FIG / f"{name}.png"


def bar_clean(df, name, title):
    df = df.sort_values("clean")
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(df) + 1.2))
    col = [OKABE[0] if n.startswith("single:svm") else OKABE[1] if "hgb" in n and n.startswith("single") else
           OKABE[2] if n.startswith("single:xgb") else OKABE[4] for n in df.name]
    ax.barh(df.name, df.clean, xerr=df.clean_sd, color=col, capsize=2)
    ax.set_xlim(df.clean.min() - 0.4, df.clean.max() + 0.3)
    ax.set_xlabel("clean accuracy, mean of A→B and B→A (%)  [error bar = sd over outer seeds]")
    ax.set_title(title)
    return save(fig, name)


def pareto(df, name, title, x="clean", y="st_p5", label_top=12):
    fig, ax = plt.subplots(figsize=(8, 6))
    for kind, c, mk in (("single:svm", OKABE[0], "o"), ("single:hgb", OKABE[1], "s"), ("single:xgb", OKABE[2], "^"),
                        ("single:lr", OKABE[7], "x")):
        s = df[df.name.str.startswith(kind)]
        ax.scatter(s[x], s[y], c=c, marker=mk, label=kind.split(":")[1].upper(), s=40)
    e = df[~df.name.str.startswith("single")]
    ax.scatter(e[x], e[y], c=OKABE[4], marker="D", label="ensemble", s=40)
    top = df.sort_values(x, ascending=False).head(label_top)
    for _, r in top.iterrows():
        ax.annotate(r["name"].replace("single:", ""), (r[x], r[y]), fontsize=6, alpha=0.8)
    ax.set_xlabel(f"{x} (%)"), ax.set_ylabel(f"{y} (%)"), ax.set_title(title), ax.legend()
    return save(fig, name)


SHORT = [("svm_C3_g-8_clip2_noise1.0", "SVMn1"), ("svm_C3_g-8_clip2_mix0.5", "SVM"), ("svm_C3_g-7_clip2_mix0.5", "SVMg-7"),
         ("svm_C3_g-9_clip2_mix0.5", "SVMg-9"), ("xgb_d4_cst0.3_n250", "XGBcs"), ("xgb_d4_n500", "XGB"),
         ("xgb_d3_n500", "XGBd3"), ("hgb_final", "HGB"), ("lr_C1_clip2", "LR"), ("single:", ""), ("_platt", ""),
         ("g-7+g-9", "SVMg-7+SVMg-9")]


def short(n):
    for a, b in SHORT:
        n = n.replace(a, b)
    return n


def latency_plot(df, name, title):
    d = df.dropna(subset=["latency_us"])
    fig, ax = plt.subplots(figsize=(10, 6))
    for _, r in d.iterrows():
        n = r["name"]
        c = (OKABE[0] if n.startswith("single:svm") else OKABE[1] if n.startswith("single:hgb") else
             OKABE[2] if n.startswith("single:xgb") else "#999999" if n.startswith("single:") else OKABE[4])
        ax.scatter(r.latency_us / 1000, r.clean, c=c, s=45, zorder=3)
        ax.annotate(short(n), (r.latency_us / 1000, r.clean), fontsize=6.5, xytext=(4, 2), textcoords="offset points")
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
    ax.xaxis.set_major_locator(FixedLocator([0.3, 0.5, 1, 2, 5, 10]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(0.25, 14)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in
                       ((OKABE[0], "SVM single"), (OKABE[2], "XGB single"), (OKABE[1], "HGB single"),
                        ("#999999", "LR single"), (OKABE[4], "ensemble"))], loc="lower right", fontsize=8)
    ax.set_xlabel("single-row latency, ms (1 thread, log scale; transform included)")
    ax.set_ylabel("clean accuracy (%)"), ax.set_title(title + "\n(SVM = C 2³ γ 2⁻⁸ clip 2 mix0.5; SVMn1 = noise-1.0 SVM; XGBcs = colsample 0.3, 250 trees)",
                                                      fontsize=10)
    return save(fig, name)


def scen_heatmap(names, name, title, tag):
    L = lb()
    sc = E.SCEN + list(E.HOLD)
    M = np.array([[L[f"{tag}::{n}"]["per_scen"][s] for s in sc] for n in names])
    fig, ax = plt.subplots(figsize=(13, 0.45 * len(names) + 1.8))
    im = ax.imshow(M, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(sc)), sc, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)), [n.replace("single:", "") for n in names], fontsize=8)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=6.5,
                    color="white" if M[i, j] < M.mean() else "black")
    fig.colorbar(im, ax=ax, label="accuracy (%)")
    ax.set_title(title)
    return save(fig, name)


def noise_curves(names, name, title, tag):
    L = lb()
    lv = [0, 0.1, 0.3, 0.5, 1.0]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k, n in enumerate(names):
        v = L[f"{tag}::{n}"]
        ys = [v["clean"][0]] + [v["per_scen"][f"S5 noise {x}"] for x in lv[1:]]
        ax.plot(lv, ys, marker="o", label=n.replace("single:", ""), color=OKABE[k % 8])
    ax.set_xlabel("S5 non-stationary noise level (× column std)"), ax.set_ylabel("accuracy (%)")
    ax.set_title(title), ax.legend(fontsize=7)
    return save(fig, name)


def confusion(name_cfg, name, tag):
    v = lb()[f"{tag}::{name_cfg}"]
    cm = np.array(v["cm"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    cmn = cm / cm.sum(1, keepdims=True)
    ax[0].imshow(cmn, cmap="Blues")
    for i in range(6):
        for j in range(6):
            ax[0].text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=8, color="white" if cmn[i, j] > 0.5 else "black")
    ax[0].set_xticks(range(6), CLASSES, rotation=30), ax[0].set_yticks(range(6), CLASSES)
    ax[0].set_xlabel("predicted"), ax[0].set_ylabel("true"), ax[0].grid(False)
    ax[0].set_title(f"confusion (clean, both directions, summed over {len(v['seeds'])} seeds)", fontsize=9)
    x = np.arange(6)
    for k, (m, lab) in enumerate((("prec", "precision"), ("rec", "recall"), ("f1", "F1"))):
        ax[1].bar(x + (k - 1) * 0.27, v[m], 0.27, label=lab, color=OKABE[k])
    ax[1].set_xticks(x, CLASSES), ax[1].set_ylim(min(min(v["prec"]), min(v["rec"])) - 2, 100.5)
    ax[1].set_ylabel("%"), ax[1].legend(), ax[1].set_title("per-class precision / recall / F1", fontsize=9)
    fig.suptitle(name_cfg.replace("single:", ""), fontsize=10)
    return save(fig, name)


def prf_table(names, tag):
    L = lb()
    rows = []
    for n in names:
        v = L[f"{tag}::{n}"]
        for c in range(6):
            rows.append(dict(model=n.replace("single:", ""), cls=CLASSES[c], precision=round(v["prec"][c], 2),
                             recall=round(v["rec"][c], 2), F1=round(v["f1"][c], 2)))
    return pd.DataFrame(rows).pivot(index="cls", columns="model").reindex(CLASSES)


def clean_preds(member, seed=0):
    """Clean outer predictions of a cached member, both directions concatenated (A->B then B->A)."""
    out = []
    for d in E.DIRS:
        S, names, yt = E.load_outer(member, d, seed, 1)
        out.append(E.pred_from(S[0], S.shape[-1] == 15))
    return np.concatenate(out)
