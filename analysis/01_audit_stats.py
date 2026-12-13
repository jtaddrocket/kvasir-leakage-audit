"""Duplicate-graph statistics: groups, within/cross-dataset duplication, HK8 overlap, label agreement (Tables 1, 2, 6).
Run: python analysis/01_audit_stats.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import *  # noqa: E402,F401,F403
import sys, pandas as pd, numpy as np
from pathlib import Path
d = pd.read_csv(GROUPS)
d["stem"] = d.path.map(lambda s: Path(s).stem)
kv = d[d.dataset=="kvasir_v2"]; hk = d[d.dataset=="hyperkvasir"]
print("KV2 per class:", kv.label.value_counts().sort_index().to_dict())
size = d.groupby("dup_group").path.transform("size")
d["gsize"]=size
print("total groups", d.dup_group.nunique(), "largest", size.max())
for ds, sub in d.groupby("dataset"):
    # within-dataset groups
    ws = sub.groupby("dup_group").path.transform("size")
    print(ds, "n", len(sub), "groups(any)", sub.dup_group.nunique(),
          "imgs in group size>1 (any dataset)", int((sub.gsize>1).sum()), f"{100*(sub.gsize>1).mean():.2f}%",
          "| within-ds groups size>=2:", int((sub.groupby('dup_group').size()>=2).sum()),
          "imgs in within-ds dup:", int((ws>1).sum()), f"{100*(ws>1).mean():.2f}%",
          "largest within", int(sub.groupby('dup_group').size().max()))
# group composition
comp = d.groupby("dup_group").agg(n_kv=("dataset", lambda s:(s=="kvasir_v2").sum()), n_hk=("dataset", lambda s:(s=="hyperkvasir").sum()))
print("group size distribution:", d.groupby("dup_group").size().value_counts().sort_index().head(15).to_dict())
print("groups with both:", int(((comp.n_kv>0)&(comp.n_hk>0)).sum()))
one = comp[(comp.n_kv==1)&(comp.n_hk==1)].index
print("1-1 groups:", len(one))
kvg = set(kv.dup_group)
print("HK sharing with KV2:", int(hk.dup_group.isin(kvg).sum()), "HK8 sharing:", int(hk[hk.label8.notna()].dup_group.isin(kvg).sum()), "HK8 total", int(hk.label8.notna().sum()))
print("KV2 imgs with any HK partner:", int(kv.dup_group.isin(set(hk.dup_group)).sum()))
# within-KV2 per class dup share
ws = kv.groupby("dup_group").path.transform("size")
print("KV2 within-dup by class:", (kv.assign(w=ws>1).groupby("label").w.mean()*100).round(1).to_dict())
# label agreement on 1-1
p = d[d.dup_group.isin(one)]
a = p[p.dataset=="kvasir_v2"].set_index("dup_group")[["label"]].rename(columns={"label":"kv"})
b = p[p.dataset=="hyperkvasir"].set_index("dup_group")[["label","label8"]].rename(columns={"label":"hk","label8":"hk8"})
m = a.join(b)
print(pd.crosstab(m.kv, m.hk).to_string())
m["agree"]= m.kv==m.hk8
print(m.groupby("kv").agree.agg(["sum","count"]))
# conflicting label8 clusters (any)
lab = d[d.label8.notna()].groupby("dup_group").label8.nunique()
print("clusters with conflicting label8:", int((lab>1).sum()))
lab2 = kv.groupby("dup_group").label.nunique()
print("within-KV2 clusters with conflicting labels:", int((lab2>1).sum()))
cc = kv[kv.dup_group.isin(lab2[lab2>1].index)]
print(cc.groupby("dup_group").label.apply(lambda s: tuple(sorted(s))).value_counts().to_string())
