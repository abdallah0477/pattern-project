import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(9.6,3.3), dpi=200); ax.axis("off"); ax.set_xlim(0,100); ax.set_ylim(-4,34)
def box(x,y,w,h,title,sub,fc="#f2f7fe",ec="#257de0"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.25,rounding_size=1.2",fc=fc,ec=ec,lw=1.2))
    ax.text(x+w/2,y+h-2.6,title,ha="center",va="top",fontsize=8.6,weight="bold",color="#191919")
    ax.text(x+w/2,y+h-6.6,sub,ha="center",va="top",fontsize=7.2,color="#444444",linespacing=1.35)
def arrow(x1,y1,x2,y2):
    ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="-|>",color="#666666",lw=1.1))
y=17; h=15
box(0.5,y,15,h,"1. Read row","561 values\n(timer starts)")
box(18.5,y,17,h,"2. Sanitise + drop","NaN / inf / absurd → missing\ndrop cols 65–265\n(360 kept)")
box(38.5,y,18,h,"3. Flag outliers","robust window score\noutside training range\n→ missing")
box(59.5,y,18,h,"4. Normalise","per-row window median/std\n(19 windows, missing ignored)\nthen StandardScaler")
box(80.5,y,19,h,"5. KNN impute + clip","missing cells ← mean of\n10 nearest training rows\n(clean rows skip); clip ±10")
for a,b in [(15.5,18.5),(35.5,38.5),(56.5,59.5),(77.5,80.5)]: arrow(a+0.4,y+h/2,b-0.3,y+h/2)
box(22,0.5,22,12.5,"6a. RBF-SVM","C = 8, γ = 2⁻⁸, input clip ±2\nsoftmax of one-vs-rest scores",fc="#fff4ee",ec="#f47230")
box(50,0.5,22,12.5,"6b. XGBoost","500 rounds, depth 4, lr 0.2\nclass probabilities",fc="#fff4ee",ec="#f47230")
box(78,0.5,21.5,12.5,"7. Average 0.5 / 0.5","argmax → label 0–5\n(timer stops)",fc="#f2fbf4",ec="#008a17")
ax.annotate("",xy=(33,13.3),xytext=(84,y-0.3),arrowprops=dict(arrowstyle="-|>",color="#666666",lw=1.1))
ax.annotate("",xy=(61,13.3),xytext=(93,y-0.3),arrowprops=dict(arrowstyle="-|>",color="#666666",lw=1.1))
arrow(72.3,6.7,77.7,6.7)
ax.annotate("",xy=(84,0.2),xytext=(33,0.2),arrowprops=dict(arrowstyle="-|>",color="#666666",lw=1.1,connectionstyle="arc3,rad=0.12"))
ax.text(1,6.7,"Every step uses only the\nrow itself plus constants\nfitted on training data.",fontsize=7.6,color="#444444",va="center",style="italic")
fig.tight_layout(); fig.savefig("/tmp/claude-1000/s/678515227288/scratchpad/rep/fig_pipeline.png")
