"""Per-class recall of EfficientNet-B0 under protocols A/B/C (Fig. 4). Protocol-level tables are in results/04_ramamurthy/summary.
Run: python analysis/08_ramamurthy_recall.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import *  # noqa: E402,F401,F403
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=str(RES_RAMA)
plt.rcParams.update({"font.family":"DejaVu Serif","font.size":8,"axes.spines.top":False,"axes.spines.right":False,
  "axes.edgecolor":"#888888","xtick.color":"#444444","ytick.color":"#444444"})
rec={}
for p in "ABC":
    d=pd.concat([pd.read_csv(f"{R}/runs/{p}_effnet_r{r}/preds_test.csv") for r in range(5)])
    rec[p]=d.groupby("label").apply(lambda x:100*(x.y==x.pred).mean())
n=pd.read_csv(SPLITS_RAMA / "images.csv").label.value_counts()
T=pd.DataFrame(rec); T["n"]=n; T=T.sort_values("n",ascending=True)
T.round(1).to_csv(OUT / "ramamurthy_per_class_recall.csv")
fig,ax=plt.subplots(figsize=(6.2,5.2),dpi=300)
y=np.arange(len(T))
for i in y: ax.axhline(i,color="#eeeeee",lw=0.6,zorder=0)
sty={"A":("#f47230","o","A: augment, then split"),"B":("#257de0","s","B: split, then augment"),"C":("#00b894","D","C: split by duplicate group")}
for p,(c,m,l) in sty.items():
    ax.scatter(T[p],y+{"A":0.22,"B":0,"C":-0.22}[p],s=22,marker=m,color=c,edgecolor="white",linewidth=0.6,label=l,zorder=3)
ax.set_yticks(y); ax.set_yticklabels([f"{k} ({v:,})" for k,v in zip(T.index,T.n)],fontsize=7)
ax.set_xlim(-2,102); ax.set_xlabel("Recall (%), EfficientNet-B0, five repetitions pooled")
ax.axhline(6.5,color="#888888",lw=0.6,ls="--"); ax.text(55,6.38,"classes with ≤ 53 original images",ha="center",va="top",fontsize=6.5,color="#666666")
ax.legend(loc="lower center",bbox_to_anchor=(0.45,1.0),ncol=3,frameon=False,fontsize=7,handletextpad=0.3,columnspacing=1.2)
ax.set_ylim(-0.7,len(T)-0.3)
fig.tight_layout(); fig.savefig(FIGS / "fig_rama_recall.png",bbox_inches="tight",facecolor="white")
print(T.round(1).to_string())
