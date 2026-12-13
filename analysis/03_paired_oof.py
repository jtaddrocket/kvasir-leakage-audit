"""Paired out-of-fold S-rand vs S-group comparison (macro-F1 difference, group bootstrap, McNemar; Sect. Random Versus Group-Aware Splits).
Run: python analysis/03_paired_oof.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import *  # noqa: E402,F401,F403
"""Paired out-of-fold comparison: under 5-fold CV every image is tested once per protocol, so the pooled
out-of-fold predictions of S-rand and S-group are paired at image level (same model, same images)."""
import sys
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import binomtest
from sklearn.metrics import f1_score
R = RES_PROTOCOLS
rng = np.random.default_rng(1)
models = ["resnet50", "efficientnet_b0", "convnext_tiny", "dinov2_s14_lora"]
def oof(proto, m):
    parts = []
    for k in range(5):
        sp = pd.read_csv(SPLITS_PROTOCOLS / f"{proto}_fold{k}.csv")
        tr = set(sp[sp.role == "train"].dup_group)
        p = pd.read_csv(R / f"runs/{proto}__{m}__f{k}/preds_test.csv")
        p["dup_in_train"] = p.dup_group.isin(tr)
        parts.append(p)
    d = pd.concat(parts)
    assert d.path.is_unique, (proto, m)
    return d.set_index("path")
def mf1(y, p, labels): return f1_score(y, p, labels=labels, average="macro", zero_division=0)
rows, holm = [], []
for ds in ["kv2", "hk23"]:
    for m in models:
        a, b = oof(f"{ds}_random", m), oof(f"{ds}_grouped", m)
        b = b.loc[a.index]
        labels = sorted(a.y.unique())
        ca, cb = (a.y == a.pred).values, (b.y == b.pred).values
        n01, n10 = int((~ca & cb).sum()), int((ca & ~cb).sum())
        pval = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
        diff = mf1(a.y, a.pred, labels) - mf1(b.y, b.pred, labels)
        g = a.dup_group.values; ug = np.unique(g); idx = pd.Series(np.arange(len(g))).groupby(g).indices
        bs = []
        for _ in range(1000):
            r = np.concatenate([idx[x] for x in rng.choice(ug, len(ug))])
            bs.append(mf1(a.y.values[r], a.pred.values[r], labels) - mf1(b.y.values[r], b.pred.values[r], labels))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        fl = a.dup_in_train.values
        rows.append(dict(data=ds, model=m, n=len(a), f1_rand=mf1(a.y, a.pred, labels), f1_group=mf1(b.y, b.pred, labels),
                         diff=diff, ci_lo=lo, ci_hi=hi, rand_only=n10, group_only=n01, mcnemar_p=pval,
                         n_flagged=int(fl.sum()), acc_flag_rand=ca[fl].mean(), acc_flag_group=cb[fl].mean(),
                         acc_other_rand=ca[~fl].mean(), acc_other_group=cb[~fl].mean(),
                         flag_rand_only=int((ca & ~cb)[fl].sum()), flag_group_only=int((~ca & cb)[fl].sum())))
res = pd.DataFrame(rows)
# Holm over the 8 McNemar tests
o = np.argsort(res.mcnemar_p.values); m_ = len(o); adj = np.empty(m_); run = 0
for r_, i in enumerate(o):
    run = max(run, min(1, (m_ - r_) * res.mcnemar_p.values[i])); adj[i] = run
res["mcnemar_p_holm"] = adj
# flagged-subset McNemar
res["flag_p"] = [binomtest(int(r.flag_rand_only), int(r.flag_rand_only + r.flag_group_only), 0.5).pvalue for r in res.itertuples()]
res.to_csv(OUT / "paired_oof_rand_vs_group.csv", index=False)
pd.set_option("display.width", 300)
print(res.round(4).to_string())
# per-class pooled accuracy for HK23 duplicate-heavy classes (all 4 models pooled)
pc = []
for m in models:
    a, b = oof("hk23_random", m), oof("hk23_grouped", m); b = b.loc[a.index]
    for c in ["bbps-0-1", "bbps-2-3", "impacted-stool"]:
        s = a.label == c
        pc.append(dict(model=m, label=c, n=int(s.sum()), acc_rand=(a.y == a.pred)[s].mean(), acc_group=(b.y == b.pred)[s].mean()))
pc = pd.DataFrame(pc); print(pc.groupby("label")[["n", "acc_rand", "acc_group"]].mean().round(3))
pc.to_csv(OUT / "hk23_dup_classes_rand_vs_group.csv", index=False)
