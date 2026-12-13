"""Blinded two-rater review of 225 pairs (Table 4 and Sect. Validation and Robustness of the Duplicate Graph):
duplicate rates per stratum with Wilson intervals, agreement (Cohen's kappa with bootstrap CI, linearly
weighted kappa, PABAK, Gwet's AC1), missed-duplicate estimate for the rejected bands, and cross- vs
within-dataset misses.
Labels: D = same image, F = same scene / adjacent frame, N = different scenes, U = undecidable.
Run: python analysis/05_review_stats.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import OUT, REVIEW  # noqa: E402

key = pd.read_csv(REVIEW / "key_DO_NOT_OPEN.csv")
r1 = pd.read_csv(REVIEW / "rater1.csv")[["pair_id", "label"]].rename(columns={"label": "r1"})
r2 = pd.read_csv(REVIEW / "rater2.csv")[["pair_id", "label"]].rename(columns={"label": "r2"})
pop = json.load(open(REVIEW / "band_population.json"))["population"]
k = key.merge(r1, on="pair_id").merge(r2, on="pair_id")
for c in ("r1", "r2"):
    k[c] = k[c].astype(str).str.strip().str.upper().str[:1]
assert len(k) == 225 and k[["r1", "r2"]].isin(list("DFNU")).all().all()


def wilson(x, n, z=1.96):
    p = x / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def kappa(a, b, weights=None, cats=None):
    a, b = np.asarray(a), np.asarray(b)
    cats = cats or sorted(set(a) | set(b))
    ix = {c: i for i, c in enumerate(cats)}
    m = len(cats)
    o = np.zeros((m, m))
    for x, y in zip(a, b):
        o[ix[x], ix[y]] += 1
    o /= o.sum()
    e = np.outer(o.sum(1), o.sum(0))
    w = np.ones((m, m)) - np.eye(m) if weights is None else np.abs(np.subtract.outer(np.arange(m), np.arange(m))) / (m - 1)
    return 1 - (w * o).sum() / (w * e).sum()


def gwet_ac1(a, b):
    a, b = np.asarray(a), np.asarray(b)
    cats = sorted(set(a) | set(b))
    po = (a == b).mean()
    pi = np.array([((a == c).mean() + (b == c).mean()) / 2 for c in cats])
    pe = (pi * (1 - pi)).sum() / (len(cats) - 1)
    return (po - pe) / (1 - pe)


rng = np.random.default_rng(0)


def boot_kappa(a, b, n_boot=2000):
    a, b = np.asarray(a), np.asarray(b)
    v = [kappa(a[i], b[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(n_boot))]
    return np.nanpercentile(v, [2.5, 97.5])


# ---- duplicate rates per stratum (Table 4) ----
rows = []
for s, g in k.groupby("stratum"):
    for name, ok in (("strict_D", {"D"}), ("broad_DF", {"D", "F"})):
        both = int((g.r1.isin(ok) & g.r2.isin(ok)).sum())
        either = int((g.r1.isin(ok) | g.r2.isin(ok)).sum())
        lo, hi = wilson(both, len(g))
        rows.append(dict(stratum=s, definition=name, n=len(g), dup_both=both, dup_either=either,
                         pct_both=100 * both / len(g), pct_either=100 * either / len(g),
                         wilson_lo_both=100 * lo, wilson_hi_both=100 * hi, band_population=pop[s],
                         est_pairs_both=pop[s] * both / len(g), est_pairs_either=pop[s] * either / len(g)))
T = pd.DataFrame(rows)
T.to_csv(OUT / "review_table4.csv", index=False)
pd.set_option("display.width", 220)
print(T.round(1).to_string(index=False))

broad = T[T.definition == "broad_DF"].set_index("stratum")
bands = ["C1_below_s_low", "C2_below_s_high", "C3_above_h"]
print("\nMissed duplicate pairs (broad, rejected bands): %.0f (both) to %.0f (either); accepted edges %d"
      % (broad.loc[bands, "est_pairs_both"].sum(), broad.loc[bands, "est_pairs_either"].sum(), pop["A_accepted"]))

# ---- agreement ----
cats4 = ["D", "F", "N", "U"] if (k[["r1", "r2"]] == "U").any().any() else ["D", "F", "N"]
res = {"n_pairs": len(k), "four_cat_agreement": float((k.r1 == k.r2).mean()),
       "four_cat_kappa": float(kappa(k.r1, k.r2)), "four_cat_kappa_ci": boot_kappa(k.r1, k.r2).tolist(),
       "linear_weighted_kappa": float(kappa(k.r1, k.r2, weights="linear", cats=cats4))}
for name, ok in (("strict", {"D"}), ("broad", {"D", "F"})):
    a, b = k.r1.isin(ok).map({True: "dup", False: "no"}), k.r2.isin(ok).map({True: "dup", False: "no"})
    po = float((a == b).mean())
    res[name] = dict(agreement=po, kappa=float(kappa(a, b)), kappa_ci=boot_kappa(a, b).tolist(),
                     pabak=2 * po - 1, gwet_ac1=float(gwet_ac1(a, b)))
pairs = pd.crosstab(k.r1, k.r2)
res["disagreement_types"] = {f"{x}/{y}": int(pairs.loc[x, y] + pairs.loc[y, x]) for x, y in (("D", "F"), ("F", "N"), ("D", "N"))}

# ---- where are the misses? rejected bands, cross-dataset vs within-HyperKvasir ----
rej = k[k.stratum.isin(bands)].copy()
rej["kind"] = np.where(rej.dataset_i != rej.dataset_j, "kvasir_v2/hyperkvasir",
                       np.where(rej.dataset_i == "hyperkvasir", "within_hyperkvasir", "within_kvasir_v2"))
rej["dup_both"] = rej.r1.isin(["D", "F"]) & rej.r2.isin(["D", "F"])
res["rejected_band_misses"] = rej.groupby("kind").dup_both.agg(["sum", "size"]).astype(int).to_dict("index")
json.dump(res, open(OUT / "review_agreement.json", "w"), indent=2)
print(json.dumps(res, indent=2))
