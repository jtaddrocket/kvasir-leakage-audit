"""Fig. 5: number of architectures that misclassify each esophagitis/Z-line image. Run after 09."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import *  # noqa: E402,F401,F403
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Serif","font.size":8,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#888888"})
d=pd.read_csv(OUT / 'ez_images.csv')
x=np.arange(5); w=0.38
fig,ax=plt.subplots(figsize=(4.6,2.6),dpi=300)
for off,(m,c,lab) in zip((-w/2,w/2),[(~d.dis,"#257de0","Consensus images"),(d.dis,"#f47230","Disagreement images")]):
    v=d[m].n_wrong.value_counts().reindex(x,fill_value=0); p=100*v/v.sum()
    ax.bar(x+off,p,width=w,color=c,edgecolor="white",linewidth=0.8,label=f"{lab} (n = {int(m.sum()):,})")
    for i in x: ax.text(i+off,p[i]+1,f"{v[i]}",ha="center",va="bottom",fontsize=6.5,color="#333333")
ax.set_xticks(x); ax.set_xlabel("Number of architectures (out of four) that misclassify the image")
ax.set_ylabel("Share of images (%)"); ax.set_ylim(0,85); ax.legend(frameon=False,fontsize=7,loc="upper right")
fig.tight_layout(); fig.savefig(FIGS / "fig_ez_errors4.png",bbox_inches="tight",facecolor="white")
