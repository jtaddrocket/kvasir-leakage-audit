"""Effect of leakage on leaked images: HK23 S-rand flagged images, HK8 partner seen vs held out, HK8-leaky vs strict (Table 8).
Run: python analysis/04_leak_effects.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import *  # noqa: E402,F401,F403
"""Image-level leakage effects from kvleak_results (same model, flagged vs unflagged test images)."""
import sys, json
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
R = RES_PROTOCOLS
rng = np.random.default_rng(0)
models = ["resnet50", "efficientnet_b0", "convnext_tiny", "dinov2_s14_lora"]

def std_diff(df, flag, cls="y", n_boot=2000, group="dup_group"):
    """Class-standardised accuracy difference flagged - unflagged (weights = flagged counts per class),
    with a bootstrap over duplicate groups."""
    def est(d):
        g = d.groupby([cls, flag]).correct.agg(["mean", "size"]).unstack(flag)
        g = g.dropna()
        if len(g) == 0: return np.nan
        w = g[("size", True)]
        return float(((g[("mean", True)] - g[("mean", False)]) * w).sum() / w.sum())
    e = est(df)
    groups = df[group].unique()
    idx = {k: v for k, v in df.groupby(group).indices.items()}
    bs = []
    for _ in range(n_boot):
        pick = rng.choice(groups, len(groups))
        rows = np.concatenate([idx[p] for p in pick])
        bs.append(est(df.iloc[rows]))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return e, lo, hi

rows = []
# --- A: HK23 random: test images whose group is also in train
for m in models:
    parts = []
    for k in range(5):
        sp = pd.read_csv(SPLITS_PROTOCOLS / f"hk23_random_fold{k}.csv")
        tr = set(sp[sp.role == "train"].dup_group)
        p = pd.read_csv(R / f"runs/hk23_random__{m}__f{k}/preds_test.csv")
        p["flag"] = p.dup_group.isin(tr); p["correct"] = p.y == p.pred; p["fold"] = k
        parts.append(p)
    d = pd.concat(parts, ignore_index=True)
    e, lo, hi = std_diff(d, "flag")
    rows.append(dict(analysis="HK23 S-rand test: dup in train vs not", model=m, n_flag=int(d.flag.sum()), n_other=int((~d.flag).sum()),
                     acc_flag=d[d.flag].correct.mean(), acc_other=d[~d.flag].correct.mean(), std_diff=e, ci_lo=lo, ci_hi=hi))
    if m == models[0]:
        d.groupby(["label", "flag"]).size().unstack(fill_value=0).to_csv(OUT / "hk23_flag_by_class.csv")
# --- B: HK8 overlap images, partner in training vs partner held out (KV2-trained models)
for proto in ["kv2_random", "kv2_grouped"]:
    for m in models:
        parts = []
        for k in range(5):
            sp = pd.read_csv(SPLITS_PROTOCOLS / f"{proto}_fold{k}.csv")
            tr = set(sp[sp.role.isin(["train"])].dup_group)
            te = set(sp[sp.role == "test"].dup_group)
            p = pd.read_csv(R / f"runs/{proto}__{m}__f{k}/preds_hk8.csv")
            p = p[~p.strict].copy()
            p["seen"] = p.dup_group.isin(tr)
            p["held"] = p.dup_group.isin(te) & ~p.seen
            p = p[p.seen | p.held]
            p["correct"] = p.y == p.pred
            parts.append(p)
        d = pd.concat(parts, ignore_index=True)
        e, lo, hi = std_diff(d, "seen")
        rows.append(dict(analysis=f"HK8 overlap ({proto} models): partner in train vs in test", model=m, n_flag=int(d.seen.sum()),
                         n_other=int((~d.seen).sum()), acc_flag=d[d.seen].correct.mean(), acc_other=d[~d.seen].correct.mean(),
                         std_diff=e, ci_lo=lo, ci_hi=hi))
res = pd.DataFrame(rows)
res.to_csv(OUT / "image_level_leak_effects.csv", index=False)
pd.set_option("display.width", 250)
print(res.round(4).to_string())

# --- C: HK8 leaky - strict, paired per run (same predictions), summary over 5 folds per model
pr = pd.read_csv(R / "summary/hk8_leaky_vs_strict_per_run.csv")
pr["leaky_minus_strict"] = pr.hk8_leaky - pr.hk8_strict
s = pr.groupby(["protocol", "model"]).agg(leaky=("hk8_leaky", "mean"), strict=("hk8_strict", "mean"),
      d=("leaky_minus_strict", "mean"), sd=("leaky_minus_strict", "std"), ov=("overlap_minus_strict", "mean"),
      n_pos=("leaky_minus_strict", lambda x: int((x > 0).sum())))
print(s.round(4).to_string())
allp = pr.leaky_minus_strict
print("all 40 runs: mean", allp.mean(), "positive", (allp > 0).sum(), "wilcoxon p", stats.wilcoxon(allp).pvalue)
ov = pr.overlap_minus_strict
print("overlap-strict: mean", ov.mean(), "positive", (ov > 0).sum(), "of", len(ov), "per-run CI excl 0:", ((pr.ci_lo > 0)).sum())
s.to_csv(OUT / "hk8_leaky_strict_summary.csv")
