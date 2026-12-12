import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
U = Path("research/t4_robust/results/units/confirm")
out = Path("/tmp/claude-1000/s/678515227288/scratchpad/rep")
names = ["Walk","Upstairs","Downstairs","Sit","Stand","Lay"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.edgecolor":"#666666",
    "axes.labelcolor":"#191919","xtick.color":"#666666","ytick.color":"#666666"})
# 1) clean confusion, C_ens ens, both directions, seed 0
cm = np.zeros((6,6),int)
for d in ["AB","BA"]:
    z = np.load(U/f"C_ens__ens__{d}__full__s0.npz")
    for t,p in zip(z["yt"], z["clean"]): cm[t,p]+=1
acc = np.trace(cm)/cm.sum()
print("clean acc seed0 both dirs", acc, cm.sum())
rec = cm/cm.sum(1,keepdims=True)
fig, ax = plt.subplots(figsize=(5.6,4.6), dpi=200)
ax.imshow(rec, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b",["#ffffff","#cce3fd","#519ced","#1757ac","#0e3d7e"]), vmin=0, vmax=1)
for i in range(6):
    for j in range(6):
        if cm[i,j]==0: continue
        ax.text(j,i,f"{cm[i,j]}", ha="center", va="center", fontsize=9,
                color="#ffffff" if rec[i,j]>0.5 else "#191919")
ax.set_xticks(range(6), names, rotation=30, ha="right"); ax.set_yticks(range(6), names)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title(f"Final model, clean, A→B + B→A (seed 0): {acc*100:.2f}%", fontsize=10, color="#191919")
for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(); fig.savefig(out/"fig_cm_final.png"); plt.close(fig)
np.savetxt(out/"cm.txt", cm, fmt="%d")
# 2) unseen accuracy per family, R0 ens vs C_ens ens, seed means (confirm_table.md)
fam = ["F1 calibration","F2 geometry","F3 noise","F4 missing","F5 impulse","F6 sealed"]
r0 = np.mean([[88.6,47.8,88.2,77.6,79.5,95.2],[89.2,47.1,87.7,77.6,81.0,95.3],[88.1,49.9,88.3,77.8,81.8,95.0]],0)
ce = np.mean([[88.8,51.5,92.1,86.7,86.2,95.3],[89.5,51.4,92.0,86.7,85.8,95.3],[88.0,53.9,92.2,86.8,86.3,95.0]],0)
print(r0.round(1), ce.round(1))
fig, ax = plt.subplots(figsize=(7.2,3.6), dpi=200)
x = np.arange(6); w=0.36
b1=ax.bar(x-w/2-0.01, r0, w, color="#257de0", label="R0 reference ensemble")
b2=ax.bar(x+w/2+0.01, ce, w, color="#f47230", label="C_ens final (E2 + E3)")
for bars in (b1,b2):
    for b in bars: ax.text(b.get_x()+b.get_width()/2, b.get_height()+1, f"{b.get_height():.1f}", ha="center", fontsize=8, color="#191919")
ax.set_xticks(x, fam, fontsize=9); ax.set_ylim(0,105); ax.set_ylabel("Accuracy on unseen family (%)")
ax.yaxis.grid(True, color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
for s in ["top","right"]: ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="lower left", fontsize=9, ncol=2, bbox_to_anchor=(0,1.0))
fig.tight_layout(); fig.savefig(out/"fig_lofo.png"); plt.close(fig)
