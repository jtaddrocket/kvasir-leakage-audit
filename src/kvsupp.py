"""Supplementary analyses for the Kvasir-v2 / HyperKvasir leakage audit (notebook 3).

Builds on kvleak.py (same audit rule, cache, embeddings and training code) and adds:
  1. a file manifest with SHA-256 checksums and exact (byte-identical) duplicates;
  2. a random-pair baseline for the two similarity measures of the duplicate rule;
  3. a threshold-sensitivity grid and a second-backbone (ResNet-50) sensitivity analysis;
  4. an orientation check (rotations / flips) for missed duplicates;
  5. a two-rater, blinded review sample with band population counts (for a weighted miss estimate);
  6. leakage of the official HyperKvasir splits and a counterfactual training experiment on them;
  7. example figures.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import kvleak as K

RULE = dict(h=K.AUDIT_RULE["hamming_thr"], s_low=K.AUDIT_RULE["cos_low"], s_high=K.AUDIT_RULE["cos_high"])


# =====================================================================================
# 1. Manifest and exact duplicates
# =====================================================================================

def _file_record(path: str) -> dict:
    from PIL import Image
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    try:
        with Image.open(path) as im:
            w, hgt = im.size
    except Exception:  # pragma: no cover
        w = hgt = -1
    return dict(sha256=h.hexdigest(), bytes=Path(path).stat().st_size, width=w, height=hgt)


def build_manifest(index: pd.DataFrame, root_of: Dict[str, str], n_threads: int = 8) -> pd.DataFrame:
    """index: rows with path, dataset, label. Adds sha256, bytes, width, height and the path relative
    to the dataset root (so manifests from different machines can be compared)."""
    t0 = time.time()
    with ThreadPoolExecutor(n_threads) as ex:
        recs = list(ex.map(_file_record, index.path.tolist()))
    m = pd.concat([index.reset_index(drop=True), pd.DataFrame(recs)], axis=1)
    m["relpath"] = [str(Path(p).relative_to(root_of[d])) for p, d in zip(m.path, m.dataset)]
    print(f"[manifest] {len(m)} files hashed in {time.time() - t0:.0f}s")
    return m


def dataset_fingerprints(manifest: pd.DataFrame) -> dict:
    """One SHA-256 per dataset over the sorted list 'relpath:sha256' (identifies the exact copy used)."""
    out = {}
    for ds, g in manifest.groupby("dataset"):
        lines = "\n".join(sorted(f"{r}:{s}" for r, s in zip(g.relpath, g.sha256)))
        out[ds] = dict(files=int(len(g)), total_bytes=int(g.bytes.sum()),
                       fingerprint=hashlib.sha256(lines.encode()).hexdigest(),
                       width_range=[int(g.width.min()), int(g.width.max())],
                       height_range=[int(g.height.min()), int(g.height.max())])
    return out


def exact_duplicates(manifest: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Groups of byte-identical files (same SHA-256). Returns (rows of every member, summary)."""
    m = manifest.copy()
    size = m.groupby("sha256").sha256.transform("size")
    d = m[size > 1].sort_values(["sha256", "dataset", "path"]).copy()
    if len(d):
        kinds = d.groupby("sha256").dataset.agg(lambda s: "+".join(sorted(set(s))))
        nlab = d.groupby("sha256").label.nunique()
        d["kind"] = d.sha256.map(kinds)
        d["labels_differ"] = d.sha256.map(nlab > 1)
    summ = dict(n_groups=int(d.sha256.nunique()) if len(d) else 0, n_files=int(len(d)))
    if len(d):
        g = d.groupby("sha256").agg(kind=("kind", "first"), n=("path", "size"), differ=("labels_differ", "first"))
        summ["by_kind"] = g.kind.value_counts().to_dict()
        summ["groups_with_different_labels"] = int(g.differ.sum())
    return d, summ


# =====================================================================================
# 2. Pairwise similarity helpers
# =====================================================================================

def pair_scores(bits: np.ndarray, emb: np.ndarray, i: np.ndarray, j: np.ndarray, bs: int = 200000):
    """Hamming distance and cosine similarity for explicit pairs (CPU)."""
    h = np.empty(len(i), dtype=np.int16)
    s = np.empty(len(i), dtype=np.float32)
    for a in range(0, len(i), bs):
        ii, jj = i[a:a + bs], j[a:a + bs]
        h[a:a + bs] = (bits[ii] != bits[jj]).sum(1)
        s[a:a + bs] = (emb[ii] * emb[jj]).sum(1)
    return h, s


def candidate_pairs(bits: np.ndarray, emb: np.ndarray, s_floor: float, device, chunk: int = 1024,
                    h_cap: int = 64):
    """All pairs i < j with cosine >= s_floor (any Hamming distance), computed blockwise.

    Every rule of the sensitivity grid needs s >= s_low >= s_floor or s >= s_high, so this set
    contains every pair any grid rule can accept. Returns (r, c, h, s) as numpy arrays."""
    import torch
    A = torch.from_numpy(bits.astype(np.float32)).to(device)
    nA = 1.0 - A
    E = torch.as_tensor(emb, dtype=torch.float32).to(device)
    R, C, H, S = [], [], [], []
    n = A.shape[0]
    for s0 in range(0, n, chunk):
        cos = E[s0:s0 + chunk] @ E.T
        ri = torch.arange(s0, min(s0 + chunk, n), device=device).unsqueeze(1)
        ci = torch.arange(n, device=device).unsqueeze(0)
        m = (cos >= s_floor) & (ci > ri)
        r, c = m.nonzero(as_tuple=True)
        if len(r):
            ham = (A[s0 + r] * nA[c] + nA[s0 + r] * A[c]).sum(1)
            R.append((r + s0).cpu()); C.append(c.cpu()); H.append(ham.cpu()); S.append(cos[r, c].cpu())
    if not R:
        z = np.zeros(0)
        return z.astype(np.int64), z.astype(np.int64), z.astype(np.int16), z.astype(np.float32)
    cat = lambda L: torch.cat(L).numpy()
    return cat(R).astype(np.int64), cat(C).astype(np.int64), cat(H).astype(np.int16), cat(S).astype(np.float32)


def accept(h, s, H: int, s_low: float, s_high: float) -> np.ndarray:
    return ((h <= H) & (s >= s_low)) | (s >= s_high)


def groups_from_rule(n: int, cand, H: int, s_low: float, s_high: float) -> Tuple[np.ndarray, int]:
    r, c, h, s = cand
    m = accept(h, s, H, s_low, s_high)
    return K.connected_groups(n, r[m], c[m]), int(m.sum())


# =====================================================================================
# 3. Random-pair baseline
# =====================================================================================

def sample_random_pairs(meta: pd.DataFrame, n: int, mode: str, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """mode: 'any' (all images), 'same_class' (same label8 or, for unmapped HK classes, same label),
    'cross_same_class' (one Kvasir-v2 and one HyperKvasir image of the same label8)."""
    rng = np.random.default_rng(seed)
    N = len(meta)
    if mode == "any":
        i = rng.integers(0, N, n); j = rng.integers(0, N, n)
    else:
        key = meta.label8.fillna("hk:" + meta.label.astype(str)).values
        if mode == "same_class":
            groups = pd.Series(np.arange(N)).groupby(key).apply(np.array)
            sizes = groups.map(len).values.astype(float)
            w = sizes * (sizes - 1); w /= w.sum()
            cls = rng.choice(len(groups), n, p=w)
            i = np.empty(n, np.int64); j = np.empty(n, np.int64)
            for k, members in enumerate(groups.values):
                sel = np.where(cls == k)[0]
                if len(sel):
                    i[sel] = rng.choice(members, len(sel)); j[sel] = rng.choice(members, len(sel))
        elif mode == "cross_same_class":
            kv = meta.dataset.values == "kvasir_v2"
            hk8 = (meta.dataset.values == "hyperkvasir") & meta.label8.notna().values
            i = np.empty(n, np.int64); j = np.empty(n, np.int64)
            classes = sorted(set(meta.label8[kv]))
            a = {c: np.where(kv & (meta.label8.values == c))[0] for c in classes}
            b = {c: np.where(hk8 & (meta.label8.values == c))[0] for c in classes}
            w = np.array([len(a[c]) * len(b[c]) for c in classes], float); w /= w.sum()
            cls = rng.choice(len(classes), n, p=w)
            for k, c in enumerate(classes):
                sel = np.where(cls == k)[0]
                if len(sel):
                    i[sel] = rng.choice(a[c], len(sel)); j[sel] = rng.choice(b[c], len(sel))
        else:
            raise ValueError(mode)
    keep = i != j
    return i[keep], j[keep]


def random_pair_baseline(meta: pd.DataFrame, bits: np.ndarray, emb: np.ndarray, groups: np.ndarray,
                         n: int = 200000, seed: int = 0) -> pd.DataFrame:
    """Distribution of h and s for random pairs, and how often each part of the rule fires.
    'non_dup' rows drop pairs whose images are in the same duplicate group."""
    rows = []
    for mode in ["any", "same_class", "cross_same_class"]:
        i, j = sample_random_pairs(meta, n, mode, seed)
        h, s = pair_scores(bits, emb, i, j)
        same = groups[i] == groups[j]
        for tag, m in [("all", np.ones(len(i), bool)), ("non_dup", ~same)]:
            if not m.any():
                continue
            hh, ss = h[m], s[m]
            rows.append(dict(
                pairs=mode, subset=tag, n=int(m.sum()),
                h_mean=float(hh.mean()), h_p1=float(np.percentile(hh, 1)), h_p5=float(np.percentile(hh, 5)),
                s_mean=float(ss.mean()), s_p95=float(np.percentile(ss, 95)), s_p99=float(np.percentile(ss, 99)),
                s_p999=float(np.percentile(ss, 99.9)), s_max=float(ss.max()),
                rate_h_le_thr=float((hh <= RULE["h"]).mean()), rate_s_ge_low=float((ss >= RULE["s_low"]).mean()),
                rate_both=float(((hh <= RULE["h"]) & (ss >= RULE["s_low"])).mean()),
                rate_s_ge_high=float((ss >= RULE["s_high"]).mean()),
                rate_rule=float(accept(hh, ss, RULE["h"], RULE["s_low"], RULE["s_high"]).mean()),
                accepted_pairs=int(accept(hh, ss, RULE["h"], RULE["s_low"], RULE["s_high"]).sum()),
                same_group_share=float(same.mean())))
    return pd.DataFrame(rows)


def wilson_upper_zero(n: int, z: float = 1.96) -> float:
    """Upper 95% Wilson bound when 0 of n events are observed (used for 'no random pair accepted')."""
    return (z * z / n) / (1 + z * z / n) if n else float("nan")


# =====================================================================================
# 4. Statistics of a grouping (used by the sensitivity analyses)
# =====================================================================================

def grouping_stats(meta: pd.DataFrame, groups: np.ndarray, official2: Optional[pd.DataFrame] = None,
                   kv_random_folds: Optional[List[np.ndarray]] = None) -> Tuple[dict, dict]:
    """Key numbers of the paper for one grouping, plus the per-class HK8 overlap (dict)."""
    d = meta[["dataset", "label", "label8"]].copy()
    d["dup_group"] = groups
    S = K.duplication_summary(d)
    kv = d[d.dataset == "kvasir_v2"]
    hk = d[d.dataset == "hyperkvasir"]
    kv_groups = set(kv.dup_group)
    hk8 = hk[hk.label8.notna()]
    per_class = (hk8.assign(ov=hk8.dup_group.isin(kv_groups)).groupby("label8").ov.mean() * 100).round(2).to_dict()
    # label agreement on one-to-one pairs, esophagitis and Z-line
    comp = d.groupby("dup_group").dataset.agg(lambda s: (s == "kvasir_v2").sum()).rename("n_kv").to_frame()
    comp["n_hk"] = d.groupby("dup_group").dataset.agg(lambda s: (s == "hyperkvasir").sum())
    one = set(comp.index[(comp.n_kv == 1) & (comp.n_hk == 1)])
    pk = kv[kv.dup_group.isin(one)].set_index("dup_group").label8
    ph = hk[hk.dup_group.isin(one)].set_index("dup_group").label8
    pp = pd.DataFrame({"kv": pk, "hk": ph}).dropna(subset=["kv"])
    agree = lambda c: float((pp[pp.kv == c].hk == c).mean() * 100) if (pp.kv == c).any() else float("nan")
    out = dict(groups=S["groups_all"], kv2_images_in_multi=S["kv2_images_in_multi"],
               hk_images_in_multi=S["hk_images_in_multi"], largest_group=S["largest_group"],
               kv2_with_hk_partner=S["kv2_with_hk_partner"], one_to_one_pairs=S["one_to_one_pairs"],
               hk8_overlap_pct=100 * S["hk8_overlap"] / max(1, S["hk8"]), hk8_strict=S["hk8_strict"],
               conflicting_groups=S["groups_conflicting_label8"],
               leak_kv2=S["leak_random_kv2"][0], leak_hk23=S["leak_random_hk23"][0], leak_pooled=S["leak_random_pooled"][0],
               agree_esophagitis=agree("esophagitis"), agree_zline=agree("normal-z-line"))
    if official2 is not None:
        out["leak_hk_official2"] = official_split_leak(meta.assign(dup_group=groups), official2)["pct"].mean()
    return out, per_class


# =====================================================================================
# 5. Second backbone
# =====================================================================================

def resnet50_embeddings(cache: np.ndarray, idx: Sequence[int], device, pretrained: bool = True, bs: int = 128):
    """L2-normalised global-average-pooled ResNet-50 features (torchvision IMAGENET1K_V2), central crop
    not applied (same 256 px cache, resized to 224)."""
    import torch
    import torch.nn.functional as F
    from torchvision.models import resnet50, ResNet50_Weights
    m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    m.fc = torch.nn.Identity()
    m = m.to(device).eval()
    out = []
    idx = np.asarray(idx)
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            x = torch.from_numpy(np.ascontiguousarray(cache[idx[s:s + bs]])).to(device).permute(0, 3, 1, 2).float() / 255.0
            x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                f = m(K._normalise(x))
            out.append(F.normalize(f.float(), dim=1).cpu())
    del m
    return torch.cat(out).numpy()


def count_matched_threshold(values: np.ndarray, target_count: int) -> float:
    """Threshold t such that #(values >= t) is as close as possible to target_count."""
    if target_count <= 0:
        return float(values.max() + 1e-6) if len(values) else 1.0
    v = np.sort(values)[::-1]
    k = min(target_count, len(v)) - 1
    return float(v[k])


# =====================================================================================
# 6. Orientation check
# =====================================================================================

def oriented_dinov2_embeddings(cache: np.ndarray, idx: Sequence[int], device, pretrained: bool = True,
                               bs: int = 128) -> np.ndarray:
    """DINOv2 class-token embeddings under the 8 orientations of the dihedral group
    (k x 90 degree rotations, with and without horizontal flip). Returns (8, N, D); index 0 = identity."""
    import torch
    import torch.nn.functional as F
    model = K.build_dinov2(pretrained, 224).to(device).eval()
    mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
    idx = np.asarray(idx)
    outs = [[] for _ in range(8)]
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            x = torch.from_numpy(np.ascontiguousarray(cache[idx[s:s + bs]])).to(device).permute(0, 3, 1, 2).float() / 255.0
            x = (F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True) - mean) / std
            for o in range(8):
                xo = torch.rot90(x, k=o % 4, dims=(2, 3))
                if o >= 4:
                    xo = torch.flip(xo, dims=(3,))
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    f = model.forward_features(xo)[:, 0]
                outs[o].append(F.normalize(f.float(), dim=1).cpu())
    del model
    return np.stack([torch.cat(o).numpy() for o in outs])


def orientation_only_pairs(E8: np.ndarray, groups: np.ndarray, s_high: float, device, chunk: int = 512):
    """Pairs (i < j) whose best-orientation cosine >= s_high, while the identity cosine is < s_high and
    the two images are not already in the same duplicate group. Orienting one side covers every
    relative orientation of the pair. Returns DataFrame(i, j, s_identity, s_best, best_orientation)."""
    import torch
    E = torch.from_numpy(E8).to(device)
    G = torch.from_numpy(groups).to(device)
    n = E.shape[1]
    rows = []
    for s0 in range(0, n, chunk):
        sl = slice(s0, min(s0 + chunk, n))
        sims = torch.stack([E[o, sl] @ E[0].T for o in range(8)])
        best, arg = sims.max(0)
        ident = sims[0]
        ri = torch.arange(sl.start, sl.stop, device=device).unsqueeze(1)
        ci = torch.arange(n, device=device).unsqueeze(0)
        m = (best >= s_high) & (ident < s_high) & (ci != ri) & (G[sl].unsqueeze(1) != G.unsqueeze(0))
        r, c = m.nonzero(as_tuple=True)
        for a, b in zip((r + s0).tolist(), c.tolist()):
            i, j = min(a, b), max(a, b)
            rows.append((i, j, float(ident[a - s0, b]), float(best[a - s0, b]), int(arg[a - s0, b])))
    df = pd.DataFrame(rows, columns=["i", "j", "s_identity", "s_best", "best_orientation"])
    return df.sort_values("s_best", ascending=False).drop_duplicates(["i", "j"]).reset_index(drop=True)


# =====================================================================================
# 7. Two-rater review sample
# =====================================================================================

REVIEW_BANDS = {
    "A_accepted": "accepted edge (rule satisfied)",
    "B_large_group": "two random members of a group with >= 20 images (tests chaining)",
    "C1_below_s_low": "h <= 10 and 0.85 <= s < 0.90, different groups",
    "C2_below_s_high": "h >= 15 and 0.93 <= s < 0.97, different groups",
    "C3_above_h": "11 <= h <= 14 and 0.90 <= s < 0.97, different groups",
}


def review_sample(cand, groups: np.ndarray, sizes: Dict[str, int], seed: int = 0, large_min: int = 20):
    """Stratified review sample. Returns (pairs DataFrame shuffled, population count per band)."""
    rng = np.random.default_rng(seed)
    r, c, h, s = cand
    acc = accept(h, s, RULE["h"], RULE["s_low"], RULE["s_high"])
    diff = groups[r] != groups[c]
    bands = {
        "A_accepted": acc,
        "C1_below_s_low": (~acc) & diff & (h <= 10) & (s >= 0.85) & (s < 0.90),
        "C2_below_s_high": (~acc) & diff & (h >= 15) & (s >= 0.93) & (s < 0.97),
        "C3_above_h": (~acc) & diff & (h >= 11) & (h <= 14) & (s >= 0.90) & (s < 0.97),
    }
    pop = {k: int(v.sum()) for k, v in bands.items()}
    rows = []
    for k, m in bands.items():
        w = np.where(m)[0]
        pick = rng.choice(w, size=min(sizes.get(k, 0), len(w)), replace=False) if len(w) else []
        rows += [dict(stratum=k, i=int(r[q]), j=int(c[q]), hamming=int(h[q]), cosine=float(s[q])) for q in pick]
    # B: random member pairs of large groups (not necessarily edges)
    gs = pd.Series(groups).value_counts()
    big = gs[gs >= large_min].index.values
    pop["B_large_group"] = int(sum(n * (n - 1) // 2 for n in gs[gs >= large_min].values))
    if len(big):
        members = {g: np.where(groups == g)[0] for g in big}
        w = np.array([len(members[g]) * (len(members[g]) - 1) / 2 for g in big], float)
        for _ in range(sizes.get("B_large_group", 0)):
            g = big[rng.choice(len(big), p=w / w.sum())]
            a, b = sorted(rng.choice(members[g], 2, replace=False))
            rows.append(dict(stratum="B_large_group", i=int(a), j=int(b), hamming=-1, cosine=float("nan")))
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.insert(0, "pair_id", np.arange(1, len(df) + 1))
    return df, pop


def render_review_sheets(pairs: pd.DataFrame, cache: np.ndarray, out_dir, per_page: int = 10) -> List[str]:
    """Blind contact sheets: only the pair number and 'A'/'B' are printed (no dataset, label or score)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for p0 in range(0, len(pairs), per_page):
        chunk = pairs.iloc[p0:p0 + per_page]
        fig, axes = plt.subplots(len(chunk), 2, figsize=(6.0, 3.0 * len(chunk)))
        axes = np.atleast_2d(axes)
        for k, (_, row) in enumerate(chunk.iterrows()):
            for j, (g, tag) in enumerate([(row.i, "A"), (row.j, "B")]):
                axes[k, j].imshow(cache[g])
                axes[k, j].axis("off")
                axes[k, j].set_title(f"pair {row.pair_id} - {tag}", fontsize=8)
        fig.tight_layout()
        f = out_dir / f"review_sheet_{p0 // per_page + 1:02d}.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files.append(str(f))
    return files


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    a, b = np.asarray(a), np.asarray(b)
    cats = sorted(set(a) | set(b))
    po = float((a == b).mean())
    pe = float(sum((a == c).mean() * (b == c).mean() for c in cats))
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def analyse_review(key: pd.DataFrame, rater1: pd.DataFrame, rater2: Optional[pd.DataFrame],
                   population: Dict[str, int]) -> Tuple[pd.DataFrame, dict]:
    """Labels: D = same image, F = same scene / adjacent frame, N = not related, U = unsure.
    Two definitions of 'duplicate' are reported: strict (D) and broad (D or F). A pair counts as a
    duplicate when both raters say so ('both') or when either does ('either'), giving a range."""
    k = key.merge(rater1[["pair_id", "label"]].rename(columns={"label": "r1"}), on="pair_id")
    if rater2 is not None:
        k = k.merge(rater2[["pair_id", "label"]].rename(columns={"label": "r2"}), on="pair_id")
    else:
        k["r2"] = k["r1"]
    for col in ["r1", "r2"]:
        k[col] = k[col].astype(str).str.strip().str.upper().str[:1]
    rows = []
    for band, g in k.groupby("stratum"):
        for defn, ok in [("strict_D", {"D"}), ("broad_DF", {"D", "F"})]:
            both = (g.r1.isin(ok) & g.r2.isin(ok)).sum()
            either = (g.r1.isin(ok) | g.r2.isin(ok)).sum()
            n = len(g)
            lo, hi = wilson(int(both), n)
            lo2, hi2 = wilson(int(either), n)
            rows.append(dict(stratum=band, definition=defn, n=n, dup_both=int(both), dup_either=int(either),
                             rate_both=both / n, ci_both=(lo, hi), rate_either=either / n, ci_either=(lo2, hi2),
                             population=population.get(band, np.nan),
                             est_missed_or_true=(population.get(band, np.nan) * both / n,
                                                 population.get(band, np.nan) * either / n)))
    agree = float((k.r1 == k.r2).mean())
    kappa = cohen_kappa(k.r1, k.r2)
    return pd.DataFrame(rows), dict(raw_agreement=agree, cohen_kappa=kappa, n_pairs=int(len(k)),
                                    two_raters=rater2 is not None)


# =====================================================================================
# 8. Official HyperKvasir splits
# =====================================================================================

OFFICIAL_URLS = {
    2: "https://raw.githubusercontent.com/simula/hyper-kvasir/master/official_splits/2_fold_split.csv",
    5: "https://raw.githubusercontent.com/simula/hyper-kvasir/master/official_splits/5_fold_split.csv",
}


def load_official_split(n_folds: int, out_dir, search_root: str = "/kaggle/input") -> Optional[pd.DataFrame]:
    """Read the official split (file-name;class-name;split-index) from /kaggle/input, a local copy,
    or GitHub (Internet on)."""
    name = f"{n_folds}_fold_split.csv"
    local = Path(out_dir) / name
    found = K.find_path([str(local)], search_root=search_root, must_contain=name, is_file=True)
    if not found:
        try:
            import urllib.request
            urllib.request.urlretrieve(OFFICIAL_URLS[n_folds], local)
            found = str(local)
        except Exception as e:  # pragma: no cover
            print(f"[official split] could not download {name}: {e}")
            return None
    df = pd.read_csv(found, sep=";")
    df.columns = [c.strip() for c in df.columns]
    return df.rename(columns={"file-name": "file", "class-name": "official_class", "split-index": "split"})


def attach_official(meta: pd.DataFrame, official: pd.DataFrame) -> pd.DataFrame:
    """HyperKvasir rows of meta with their official split index (matched by file name)."""
    hk = meta[meta.dataset == "hyperkvasir"].copy()
    hk["file"] = hk.path.map(lambda p: Path(p).name)
    m = hk.merge(official[["file", "split"]], on="file", how="left")
    miss = int(m.split.isna().sum())
    if miss:
        print(f"[official split] {miss} HyperKvasir images are not in the official split file")
    return m.dropna(subset=["split"]).astype({"split": int})


def official_split_leak(meta: pd.DataFrame, official: pd.DataFrame) -> pd.DataFrame:
    """Per fold: share of test images whose duplicate group also occurs in the other folds."""
    m = attach_official(meta, official)
    rows = []
    for k in sorted(m.split.unique()):
        te, tr = m[m.split == k], m[m.split != k]
        flag = te.dup_group.isin(set(tr.dup_group))
        rows.append(dict(fold=int(k), n_test=int(len(te)), n_leaked=int(flag.sum()), pct=100 * float(flag.mean())))
    return pd.DataFrame(rows)


def official_leak_by_class(meta: pd.DataFrame, official: pd.DataFrame) -> pd.DataFrame:
    m = attach_official(meta, official)
    other = {k: set(m[m.split != k].dup_group) for k in m.split.unique()}
    m["leaked"] = [g in other[k] for g, k in zip(m.dup_group, m.split)]
    t = m.groupby("label").leaked.agg(["sum", "size", "mean"]).rename(columns={"sum": "n_leaked", "size": "n", "mean": "share"})
    return t.sort_values("share", ascending=False)


def official_split_frames(meta: pd.DataFrame, official: pd.DataFrame, classes: List[str], fold: int,
                          dedup: bool, n_val: int = 10, seed: int = 42) -> pd.DataFrame:
    """Training frame for the official 2-fold split (test = official fold `fold`).

    The official split defines only train/test, so a stratified random tenth of the training part is
    used for checkpoint selection, as a typical user would. dedup=True removes from training and
    validation every image whose duplicate group occurs in the test fold (the counterfactual)."""
    from sklearn.model_selection import StratifiedKFold
    m = attach_official(meta, official)
    m["y"] = m.label.map({c: i for i, c in enumerate(classes)}).astype(int)
    te = m[m.split == fold].copy()
    tr = m[m.split != fold].copy()
    te["flag"] = te.dup_group.isin(set(tr.dup_group))
    if dedup:
        tr = tr[~tr.dup_group.isin(set(te.dup_group))].copy()
    tr = tr.reset_index(drop=True)
    nv = int(min(n_val, max(2, tr.y.value_counts().max())))
    _, va = next(StratifiedKFold(nv, shuffle=True, random_state=seed + fold).split(tr, tr.y.values))
    tr["role"] = "train"
    tr.loc[va, "role"] = "val"
    te["role"] = "test"
    cols = ["gid", "path", "dataset", "label", "label8", "dup_group", "y", "role"]
    out = pd.concat([tr[cols], te[cols]], ignore_index=True)
    out["subset"] = np.where(out.role == "test", np.where(out.gid.isin(te.gid[te.flag]), "flagged", "unflagged"), "")
    return out


def class_standardised_delta(df: pd.DataFrame, flag_col: str, correct_col: str = "correct",
                             group_col: str = "dup_group", n_boot: int = 2000, seed: int = 0):
    """Eq. 6 of the paper: sum_k w_k (a_k,flag - a_k,other) / sum_k w_k, w_k = flagged count of class k,
    with a bootstrap over duplicate groups."""
    rng = np.random.default_rng(seed)

    def est(d):
        g = d.groupby(["y", flag_col])[correct_col].agg(["mean", "size"]).unstack(flag_col)
        if ("size", True) not in g.columns or ("size", False) not in g.columns:
            return np.nan
        g = g.dropna()
        if len(g) == 0:
            return np.nan
        w = g[("size", True)]
        return float(((g[("mean", True)] - g[("mean", False)]) * w).sum() / w.sum())

    e = est(df)
    idx = df.groupby(group_col).indices
    keys = np.array(list(idx.keys()))
    bs = []
    for _ in range(n_boot):
        pick = rng.choice(len(keys), len(keys))
        rows = np.concatenate([idx[keys[p]] for p in pick])
        bs.append(est(df.iloc[rows]))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return e, float(lo), float(hi)


def official_training_report(runs_dir, models: Sequence[str], folds: Sequence[int]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compare the official-split runs with their de-duplicated counterfactual on the same test images."""
    from scipy.stats import binomtest
    runs_dir = Path(runs_dir)
    rows, per_run = [], []
    for m in models:
        pairs = []
        for k in folds:
            a = runs_dir / f"hkoff_official__{m}__f{k}" / "preds_test.csv"
            b = runs_dir / f"hkoff_dedup__{m}__f{k}" / "preds_test.csv"
            if not (a.exists() and b.exists()):
                continue
            pa, pb = pd.read_csv(a), pd.read_csv(b)
            assert (pa.path.values == pb.path.values).all()
            for tag, p in [("official", pa), ("dedup", pb)]:
                p = p.assign(correct=p.y == p.pred, flagged=p.subset == "flagged")
                per_run.append(dict(model=m, fold=k, training=tag,
                                    macro_f1_all=K.macro_f1(p.y.values, p.pred.values),
                                    macro_f1_unflagged=K.macro_f1(p.y[~p.flagged].values, p.pred[~p.flagged].values),
                                    acc_flagged=float(p.correct[p.flagged].mean()), acc_unflagged=float(p.correct[~p.flagged].mean()),
                                    n_flagged=int(p.flagged.sum()), n_test=int(len(p))))
            pairs.append(pd.DataFrame(dict(path=pa.path, y=pa.y, dup_group=pa.dup_group, flagged=pa.subset == "flagged",
                                           ok_off=pa.y == pa.pred, ok_dedup=pb.y == pb.pred, fold=k)))
        if not pairs:
            continue
        P = pd.concat(pairs, ignore_index=True)
        for subset, msk in [("flagged", P.flagged), ("unflagged", ~P.flagged)]:
            q = P[msk]
            n10 = int((q.ok_off & ~q.ok_dedup).sum()); n01 = int((~q.ok_off & q.ok_dedup).sum())
            pval = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
            rows.append(dict(model=m, subset=subset, n=int(len(q)), acc_official=float(q.ok_off.mean()),
                             acc_dedup=float(q.ok_dedup.mean()), only_official=n10, only_dedup=n01, mcnemar_p=pval))
        d = P.assign(correct=P.ok_off)
        e, lo, hi = class_standardised_delta(d, "flagged")
        rows.append(dict(model=m, subset="within_official_delta", n=int(len(P)), acc_official=e, acc_dedup=np.nan,
                         only_official=np.nan, only_dedup=np.nan, mcnemar_p=np.nan, delta_ci=(lo, hi)))
    return pd.DataFrame(rows), pd.DataFrame(per_run)


# =====================================================================================
# 9. Example figure
# =====================================================================================

def pick_examples(meta: pd.DataFrame, groups: np.ndarray, edges, seed: int = 0) -> List[dict]:
    """Choose example pairs: within Kvasir-v2, inside the largest HyperKvasir group, cross-dataset with
    the same label, and cross-dataset with conflicting esophagitis / Z-line labels."""
    rng = np.random.default_rng(seed)
    r, c, h, s = edges
    ds = meta.dataset.values
    l8 = meta.label8.values
    lab = meta.label.values
    ex = []

    def add(mask, title, n):
        w = np.where(mask)[0]
        for q in (rng.choice(w, size=min(n, len(w)), replace=False) if len(w) else []):
            ex.append(dict(i=int(r[q]), j=int(c[q]), h=int(h[q]), s=float(s[q]), title=title))

    kvkv = (ds[r] == "kvasir_v2") & (ds[c] == "kvasir_v2")
    cross = ds[r] != ds[c]
    add(kvkv, "Within Kvasir-v2", 1)
    big = pd.Series(groups).value_counts().index[0]
    add((groups[r] == big) & (groups[c] == big), "Largest HyperKvasir group", 1)
    same = cross & (l8[r] == l8[c])
    add(same, "Kvasir-v2 / HyperKvasir, same label", 1)
    ez = cross & np.isin(l8[r], ["esophagitis", "normal-z-line"]) & np.isin(l8[c], ["esophagitis", "normal-z-line"]) & (l8[r] != l8[c])
    add(ez, "Kvasir-v2 / HyperKvasir, conflicting labels", 2)
    for e in ex:
        e["label_i"] = f"{'Kvasir-v2' if ds[e['i']] == 'kvasir_v2' else 'HyperKvasir'}: {lab[e['i']]}"
        e["label_j"] = f"{'Kvasir-v2' if ds[e['j']] == 'kvasir_v2' else 'HyperKvasir'}: {lab[e['j']]}"
    return ex


def render_examples(examples: List[dict], paths: Sequence[str], out_file, size: int = 448):
    """Figure with one column per example pair (top / bottom image), labels and scores below."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(examples)
    fig, axes = plt.subplots(2, n, figsize=(2.3 * n, 5.0))
    axes = np.array(axes).reshape(2, n)
    for k, e in enumerate(examples):
        for row, (g, lab) in enumerate([(e["i"], e["label_i"]), (e["j"], e["label_j"])]):
            ax = axes[row, k]
            ax.imshow(K.load_resized(paths[g], size))
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_xlabel(lab, fontsize=7)
        axes[0, k].set_title(f"({chr(97 + k)}) {e['title']}\nh = {e['h']}, s = {e['s']:.3f}", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_file, dpi=300)
    plt.close(fig)
    return str(out_file)


def pixel_embeddings(cache: np.ndarray, idx: Sequence[int], side: int = 16, colour: bool = False) -> np.ndarray:
    """Smoke-test stand-in for a pretrained encoder: centred, L2-normalised thumbnails."""
    x = np.asarray(cache[np.asarray(idx)], dtype=np.float32)
    n, S_ = x.shape[0], x.shape[1]
    f = S_ // side
    t = x.reshape(n, side, f, side, f, 3).mean((2, 4))
    t = t if colour else t.mean(-1, keepdims=True)
    t = t.reshape(n, -1)
    t = t - t.mean(1, keepdims=True)
    return (t / np.linalg.norm(t, axis=1, keepdims=True).clip(1e-6)).astype(np.float32)
