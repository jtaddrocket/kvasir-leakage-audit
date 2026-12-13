"""Leakage rate of stratified random five-fold splits (Table 3) and HK8 overlap per class (Table 1).
Run: python analysis/02_leakage_rates.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import *  # noqa: E402,F401,F403
import sys, pandas as pd, numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
d = pd.read_csv(GROUPS)
def leak_rate(x, lab, n_splits=5, seed=42):
    x = x.reset_index(drop=True); g = x.dup_group.values; r=[]
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(x, x[lab]):
        r.append(np.isin(g[te], np.unique(g[tr])).mean())
    return 100*np.mean(r), 100*np.std(r)
kv = d[d.dataset=="kvasir_v2"]; hk = d[d.dataset=="hyperkvasir"]
print("KV2 random leak", leak_rate(kv,"label"))
print("HK23 random leak", leak_rate(hk,"label"))
pool = d[d.label8.notna()]
print("pooled KV2+HK8 random leak", leak_rate(pool,"label8"))
# kv2_random fold0 exact replica: test fold 0, val from rest
x = kv.copy().reset_index(drop=True)
cl = sorted(x.label8.unique()); x["y"]=x.label8.map({c:i for i,c in enumerate(cl)})
x["fold"]=-1
for k,(_,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(x,x.y)): x.loc[te,"fold"]=k
te = x[x.fold==0]; trv = x[x.fold!=0]
print("kv2_random f0 test leak vs train+val:", 100*te.dup_group.isin(set(trv.dup_group)).mean(), len(te))
# HK largest groups
hs = hk.groupby("dup_group").agg(n=("path","size"), labels=("label", lambda s: s.value_counts().to_dict()))
print(hs.sort_values("n", ascending=False).head(8).to_string())
print("HK within-groups size>=2 by label share of images:")
w = hk.groupby("dup_group").path.transform("size")>1
print((hk.assign(w=w).groupby("label").w.mean()*100).round(1).sort_values(ascending=False).to_string())
# KV2 test-time cross leak: share of HK8-strict per class
s = hk[hk.label8.notna()].copy(); s["strict"]=~s.dup_group.isin(set(kv.dup_group))
print(s.groupby("label8").strict.agg(["sum","count"]).assign(pct_overlap=lambda t: (100*(1-t["sum"]/t["count"])).round(1)).to_string())
print(s.groupby("label").strict.agg(["sum","count"]).to_string())
# within KV2 groups list
kvs = kv.groupby("dup_group").size(); print("KV2 within group sizes", kvs[kvs>1].value_counts().to_dict())
