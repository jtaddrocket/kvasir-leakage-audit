"""kvleak: near-duplicate audit and leakage-controlled evaluation for Kvasir-v2 / HyperKvasir.

Shared library for the two Kaggle notebooks of the paper
"Same image, two labels: auditing near-duplicate leakage, cross-dataset overlap and
label inconsistency in the Kvasir-v2 and HyperKvasir endoscopy benchmarks".

Sections
  1. Utilities (seeding, environment report, path discovery)
  2. Dataset indexing and label mapping
  3. Frozen duplicate groups
  4. Image cache
  5. Near-duplicate audit (central-crop pHash + DINOv2 cosine, connected components)
  6. Leakage statistics
  7. Cross-validation splits
  8. Models
  9. Training and evaluation
 10. Metrics and statistics
 11. Aggregation
 12. Precision-check export
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# =====================================================================================
# 1. Utilities
# =====================================================================================

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
KV8_CLASSES = ["dyed-lifted-polyps", "dyed-resection-margins", "esophagitis", "normal-cecum",
               "normal-pylorus", "normal-z-line", "polyps", "ulcerative-colitis"]

# Audit configuration used in the paper (Section 3.2). Changing it changes the groups.
AUDIT_RULE = dict(cache_size=256, center_crop=0.75, audit_size=224,
                  hamming_thr=10, cos_low=0.90, cos_high=0.97,
                  encoder="vit_small_patch14_dinov2.lvd142m")


def seed_everything(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def environment_report() -> dict:
    """Software and hardware versions, written next to every result for reproducibility."""
    rep = {"python": platform.python_version(), "platform": platform.platform()}
    for mod in ["numpy", "pandas", "scipy", "sklearn", "torch", "torchvision", "timm"]:
        try:
            rep[mod] = __import__(mod).__version__
        except Exception:  # pragma: no cover
            rep[mod] = None
    try:
        import torch
        rep["cuda"] = torch.version.cuda
        rep["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:  # pragma: no cover
        rep["gpus"] = []
    return rep


def find_path(candidates: Sequence[str], search_root: str = "/kaggle/input",
              must_contain: Optional[str] = None, is_file: bool = False) -> Optional[str]:
    """Return the first existing candidate, else search `search_root` for a matching name."""
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    if not Path(search_root).exists() or not must_contain:
        return None
    for dirpath, dirnames, filenames in os.walk(search_root):
        names = filenames if is_file else dirnames
        for n in names:
            if n == must_contain:
                return str(Path(dirpath) / n)
    return None


def save_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


# =====================================================================================
# 2. Dataset indexing and label mapping
# =====================================================================================

def norm_name(s: str) -> str:
    return s.strip().lower().replace("_", "-").replace(" ", "-")


def hk_to_kv8(name: str) -> Optional[str]:
    """Map a HyperKvasir class onto one of the eight Kvasir-v2 classes (None if no counterpart)."""
    n = norm_name(name)
    if n.startswith("ulcerative-colitis"):
        return "ulcerative-colitis"
    if n.startswith("esophagitis"):
        return "esophagitis"
    if n in ("cecum", "normal-cecum"):
        return "normal-cecum"
    if n in ("pylorus", "normal-pylorus"):
        return "normal-pylorus"
    if n in ("z-line", "normal-z-line"):
        return "normal-z-line"
    if n in ("polyps", "dyed-lifted-polyps", "dyed-resection-margins"):
        return n
    return None


def index_kvasir_v2(root: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Index Kvasir-v2 (<root>/<class>/<class>/<uuid>.jpg on Kaggle; any depth works).

    Returns (index, repeated_names). File names (UUIDs) identify images; a name found in more
    than one folder is listed in `repeated_names` with every path, and only its first copy in
    directory-walk order is kept - the rule used by the audit that produced the frozen groups.
    """
    kv = set(KV8_CLASSES)
    rows = []
    for p in Path(root).rglob("*"):
        if p.suffix.lower() not in IMG_EXT:
            continue
        cls = next((par.name for par in p.parents if par.name in kv), None)
        if cls is not None:
            rows.append(dict(path=str(p), dataset="kvasir_v2", label=cls, label8=cls, stem=p.stem))
    df = pd.DataFrame(rows)
    rep = df[df.duplicated("stem", keep=False)].sort_values(["stem", "path"]).reset_index(drop=True)
    df = df.drop_duplicates("stem").sort_values("path").reset_index(drop=True)
    return df, rep


def index_hyperkvasir(root: str) -> pd.DataFrame:
    """Index the HyperKvasir labelled images; class = name of the leaf folder."""
    rows = []
    for p in Path(root).rglob("*"):
        if p.suffix.lower() in IMG_EXT:
            cls = norm_name(p.parent.name)
            rows.append(dict(path=str(p), dataset="hyperkvasir", label=cls, label8=hk_to_kv8(cls), stem=p.stem))
    return pd.DataFrame(rows).sort_values("path").reset_index(drop=True)


def index_folder(root: str, dataset: str) -> pd.DataFrame:
    """Index a flat or nested folder of images without labels (e.g. HyperKvasir unlabelled)."""
    rows = [dict(path=str(p), dataset=dataset, label=None, label8=None, stem=p.stem)
            for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXT]
    return pd.DataFrame(rows).sort_values("path").reset_index(drop=True)


# =====================================================================================
# 3. Frozen duplicate groups
# =====================================================================================

def attach_frozen_groups(index: pd.DataFrame, dedup_csv: str) -> pd.DataFrame:
    """Attach `dup_group` from the frozen audit file, matching images by (dataset, file stem).

    Also checks that labels agree, so a different copy of a dataset cannot be used silently.
    """
    g = pd.read_csv(dedup_csv)
    g["stem"] = g.path.map(lambda s: Path(s).stem)
    key = ["dataset", "stem"]
    if g.duplicated(key).any():
        raise ValueError("Frozen group file has repeated (dataset, stem) keys.")
    m = index.merge(g[key + ["label", "dup_group"]].rename(columns={"label": "label_frozen"}), on=key, how="left")
    missing = int(m.dup_group.isna().sum())
    if missing:
        raise ValueError(f"{missing} indexed images are not in the frozen group file (e.g. {m[m.dup_group.isna()].path.iloc[0]}).")
    bad = m[m.label != m.label_frozen]
    if len(bad):
        raise ValueError(f"{len(bad)} images have a different label than in the frozen file (e.g. {bad.path.iloc[0]}).")
    extra = len(g) - len(m)
    if extra:
        print(f"[warn] {extra} images of the frozen file are not present in this copy of the datasets.")
    m["dup_group"] = m.dup_group.astype(int)
    return m.drop(columns=["label_frozen"])


# =====================================================================================
# 4. Image cache
# =====================================================================================

def load_resized(path: str, size: int) -> np.ndarray:
    """Decode and resize to size x size (bilinear), exactly as in the audit."""
    from PIL import Image
    im = Image.open(path)
    im.draft("RGB", (size * 2, size * 2))
    im = im.convert("RGB").resize((size, size), Image.BILINEAR, reducing_gap=2.0)
    return np.asarray(im, dtype=np.uint8)


def build_cache(paths: Sequence[str], size: int, out_file, n_threads: int = 8) -> np.ndarray:
    """Create or reuse a (N, size, size, 3) uint8 memmap; keyed by the exact list of paths."""
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(("|".join(paths) + str(size)).encode()).hexdigest()
    meta = out_file.with_suffix(".json")
    if out_file.exists() and meta.exists() and json.loads(meta.read_text()).get("key") == key:
        return np.load(out_file, mmap_mode="r")
    mm = np.lib.format.open_memmap(out_file, mode="w+", dtype=np.uint8, shape=(len(paths), size, size, 3))
    t0 = time.time()

    def work(i):
        mm[i] = load_resized(paths[i], size)

    with ThreadPoolExecutor(n_threads) as ex:
        for k, _ in enumerate(ex.map(work, range(len(paths)))):
            if (k + 1) % 5000 == 0:
                print(f"  cache {k + 1}/{len(paths)} ({time.time() - t0:.0f}s)")
    mm.flush()
    del mm
    meta.write_text(json.dumps({"key": key, "n": len(paths), "size": size}))
    print(f"[cache] {len(paths)} images -> {out_file} in {time.time() - t0:.0f}s")
    return np.load(out_file, mmap_mode="r")


# =====================================================================================
# 5. Near-duplicate audit
# =====================================================================================

def phash_bits(cache: np.ndarray, idx: Sequence[int], crop: float = 0.75, bs: int = 512) -> np.ndarray:
    """64-bit perceptual hash of the central `crop` fraction of each cached image.

    Grayscale crop -> 32x32 block mean -> 2D DCT (orthonormal) -> 8x8 low frequencies ->
    bit = coefficient > median of the 63 non-DC coefficients.
    """
    from scipy import fft as sfft
    S = cache.shape[1]
    c0 = int(S * (1 - crop) / 2)
    side = S - 2 * c0
    side -= side % 32
    out = []
    idx = np.asarray(idx)
    for s in range(0, len(idx), bs):
        x = np.asarray(cache[idx[s:s + bs]], dtype=np.float32).mean(-1)[:, c0:c0 + side, c0:c0 + side]
        n = x.shape[0]
        g32 = x.reshape(n, 32, side // 32, 32, side // 32).mean((2, 4))
        dct = sfft.dctn(g32, axes=(1, 2), norm="ortho")[:, :8, :8].reshape(n, 64)
        med = np.median(dct[:, 1:], axis=1, keepdims=True)
        out.append(dct > med)
    return np.concatenate(out)


def build_dinov2(pretrained: bool = True, img_size: int = 224):
    import timm
    return timm.create_model(AUDIT_RULE["encoder"], pretrained=pretrained, img_size=img_size, num_classes=0)


def dinov2_embeddings(cache: np.ndarray, idx: Sequence[int], device, pretrained: bool = True,
                      bs: int = 128, audit_size: int = 224):
    """L2-normalised DINOv2 class-token embeddings of cached images (fp16 autocast on GPU)."""
    import torch
    import torch.nn.functional as F
    model = build_dinov2(pretrained, audit_size).to(device).eval()
    mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
    out = []
    idx = np.asarray(idx)
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            x = torch.from_numpy(np.ascontiguousarray(cache[idx[s:s + bs]])).to(device)
            x = x.permute(0, 3, 1, 2).float() / 255.0
            x = F.interpolate(x, size=(audit_size, audit_size), mode="bilinear", antialias=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                f = model.forward_features((x - mean) / std)[:, 0]
            out.append(F.normalize(f.float(), dim=1).cpu())
    del model
    return torch.cat(out)


def find_edges(bits_a: np.ndarray, emb_a, bits_b: Optional[np.ndarray] = None, emb_b=None,
               device=None, rule: dict = AUDIT_RULE, chunk: int = 1024,
               keep_near: Optional[dict] = None):
    """Near-duplicate edges by the paper's rule, computed blockwise on GPU.

    within set A (bits_b None): pairs (i, j) with i < j; across A x B: all pairs (i, j).
    keep_near: optional dict(h_max, s_min) -> also return *rejected* pairs inside that looser box,
    used to estimate missed duplicates in the precision check.
    Returns dict(edges=(r, c, h, s), near=(r, c, h, s) or None).
    """
    import torch
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    within = bits_b is None
    if within:
        bits_b, emb_b = bits_a, emb_a
    A = torch.from_numpy(bits_a.astype(np.float32)).to(device)
    B = torch.from_numpy(bits_b.astype(np.float32)).to(device)
    nB = 1.0 - B
    eA, eB = emb_a.to(device), emb_b.to(device)
    out_e, out_n = [], []
    for s in range(0, A.shape[0], chunk):
        a, na = A[s:s + chunk], 1.0 - A[s:s + chunk]
        ham = a @ nB.T + na @ B.T
        cos = eA[s:s + chunk] @ eB.T
        dup = ((ham <= rule["hamming_thr"]) & (cos >= rule["cos_low"])) | (cos >= rule["cos_high"])
        tri = None
        if within:
            ri = torch.arange(s, s + a.shape[0], device=device).unsqueeze(1)
            ci = torch.arange(B.shape[0], device=device).unsqueeze(0)
            tri = ci > ri
            dup &= tri
        r, c = dup.nonzero(as_tuple=True)
        out_e.append(torch.stack([r + s, c, ham[r, c], cos[r, c]], 1).cpu())
        if keep_near:
            near = (~dup) & ((ham <= keep_near["h_max"]) | (cos >= keep_near["s_min"])) & (cos >= keep_near.get("s_floor", 0.80))
            if within:
                near &= tri
            r2, c2 = near.nonzero(as_tuple=True)
            out_n.append(torch.stack([r2 + s, c2, ham[r2, c2], cos[r2, c2]], 1).cpu())
    E = torch.cat(out_e).numpy() if out_e else np.zeros((0, 4))
    N = torch.cat(out_n).numpy() if out_n else None
    as_tuple = lambda M: (M[:, 0].astype(np.int64), M[:, 1].astype(np.int64), M[:, 2].astype(np.int32), M[:, 3].astype(np.float32))
    return dict(edges=as_tuple(E), near=as_tuple(N) if N is not None else None)


def connected_groups(n: int, r: np.ndarray, c: np.ndarray) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    g = coo_matrix((np.ones(len(r), dtype=np.int8), (r, c)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def compare_partitions(a: np.ndarray, b: np.ndarray) -> dict:
    """Agreement between two groupings of the same images (ARI and exact match of co-membership)."""
    from sklearn.metrics import adjusted_rand_score
    sa = pd.Series(a).groupby(a).transform("size").values > 1
    sb = pd.Series(b).groupby(b).transform("size").values > 1
    return dict(ari=float(adjusted_rand_score(a, b)), identical=bool(adjusted_rand_score(a, b) == 1.0),
                grouped_a=int(sa.sum()), grouped_b=int(sb.sum()))


# =====================================================================================
# 6. Leakage statistics
# =====================================================================================

def leak_rate(test_groups: Iterable, train_groups: Iterable) -> float:
    tr = set(train_groups)
    tg = list(test_groups)
    return float(np.mean([g in tr for g in tg])) if tg else float("nan")


def random_split_leak(df: pd.DataFrame, label_col: str, n_splits: int = 5, seed: int = 42) -> Tuple[float, float]:
    """Percentage of test images with a same-group image in training under stratified random k-fold."""
    from sklearn.model_selection import StratifiedKFold
    d = df.reset_index(drop=True)
    g = d.dup_group.values
    rates = [np.isin(g[te], np.unique(g[tr])).mean()
             for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(d, d[label_col])]
    return 100 * float(np.mean(rates)), 100 * float(np.std(rates))


def duplication_summary(all_df: pd.DataFrame) -> dict:
    """Numbers of Table 2 recomputed from a grouping (all_df: dataset, label, label8, dup_group)."""
    d = all_df
    kv, hk = d[d.dataset == "kvasir_v2"], d[d.dataset == "hyperkvasir"]
    within = lambda s: s.groupby("dup_group").size()
    kvw, hkw = within(kv), within(hk)
    comp = d.groupby("dup_group").dataset.agg(lambda s: (s == "kvasir_v2").sum()).rename("n_kv").to_frame()
    comp["n_hk"] = d.groupby("dup_group").dataset.agg(lambda s: (s == "hyperkvasir").sum())
    kv_groups = set(kv.dup_group)
    hk8 = hk[hk.label8.notna()]
    lab = d[d.label8.notna()].groupby("dup_group").label8.nunique()
    return {
        "images_kv2": len(kv), "images_hk": len(hk), "groups_all": int(d.dup_group.nunique()),
        "kv2_multi_groups": int((kvw > 1).sum()), "kv2_images_in_multi": int(kvw[kvw > 1].sum()),
        "hk_multi_groups": int((hkw > 1).sum()), "hk_images_in_multi": int(hkw[hkw > 1].sum()),
        "largest_group": int(d.groupby("dup_group").size().max()),
        "groups_both": int(((comp.n_kv > 0) & (comp.n_hk > 0)).sum()),
        "kv2_with_hk_partner": int(kv.dup_group.isin(set(hk.dup_group)).sum()),
        "one_to_one_pairs": int(((comp.n_kv == 1) & (comp.n_hk == 1)).sum()),
        "hk8": len(hk8), "hk8_overlap": int(hk8.dup_group.isin(kv_groups).sum()),
        "hk8_strict": int((~hk8.dup_group.isin(kv_groups)).sum()),
        "groups_conflicting_label8": int((lab > 1).sum()),
        "leak_random_kv2": random_split_leak(kv, "label"),
        "leak_random_hk23": random_split_leak(hk, "label"),
        "leak_random_pooled": random_split_leak(d[d.label8.notna()], "label8"),
    }


# =====================================================================================
# 7. Cross-validation splits
# =====================================================================================

PROTOCOLS = {
    "kv2_random": dict(dataset="kvasir_v2", label_col="label8", grouped=False),
    "kv2_grouped": dict(dataset="kvasir_v2", label_col="label8", grouped=True),
    "hk23_random": dict(dataset="hyperkvasir", label_col="label", grouped=False),
    "hk23_grouped": dict(dataset="hyperkvasir", label_col="label", grouped=True),
}


def protocol_classes(all_df: pd.DataFrame, protocol: str) -> List[str]:
    p = PROTOCOLS[protocol]
    if p["dataset"] == "kvasir_v2":
        return list(KV8_CLASSES)
    return sorted(all_df.loc[all_df.dataset == p["dataset"], p["label_col"]].unique())


def make_split(all_df: pd.DataFrame, protocol: str, k: int, n_folds: int = 5, n_val: int = 10,
               seed: int = 42) -> pd.DataFrame:
    """Fold k of a protocol: test = fold k; validation = one of `n_val` (group) folds of the rest.

    Identical algorithm to the paper. NOTE: StratifiedGroupKFold changed across scikit-learn
    versions, so prefer the frozen split files when they are available (see load_or_make_split).
    """
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
    p = PROTOCOLS[protocol]
    classes = protocol_classes(all_df, protocol)
    df = all_df[all_df.dataset == p["dataset"]].copy()
    df["y"] = df[p["label_col"]].map({c: i for i, c in enumerate(classes)}).astype(int)
    y, g = df.y.values, df.dup_group.values
    df["fold"] = -1
    if p["grouped"]:
        it = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed).split(df, y, g)
    else:
        it = StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(df, y)
    for f, (_, te) in enumerate(it):
        df.iloc[te, df.columns.get_loc("fold")] = f
    df["role"] = np.where(df.fold == k, "test", "train")
    tr = df[df.role == "train"]
    nv = int(min(n_val, max(2, tr.y.value_counts().max())))
    if p["grouped"]:
        _, va = next(StratifiedGroupKFold(nv, shuffle=True, random_state=seed + k).split(tr, tr.y.values, tr.dup_group.values))
    else:
        _, va = next(StratifiedKFold(nv, shuffle=True, random_state=seed + k).split(tr, tr.y.values))
    df.loc[tr.index[va], "role"] = "val"
    return df


def load_or_make_split(all_df: pd.DataFrame, protocol: str, k: int, frozen_dir: Optional[str]) -> Tuple[pd.DataFrame, str]:
    """Use the frozen split file `<protocol>_fold<k>.csv` if present (matched by file stem), else regenerate."""
    classes = protocol_classes(all_df, protocol)
    if frozen_dir:
        f = Path(frozen_dir) / f"{protocol}_fold{k}.csv"
        if f.exists():
            s = pd.read_csv(f)
            s["stem"] = s.path.map(lambda x: Path(x).stem)
            ds = PROTOCOLS[protocol]["dataset"]
            sub = all_df[all_df.dataset == ds].merge(s[["stem", "role", "fold"]], on="stem", how="inner")
            if len(sub) != len(s):
                raise ValueError(f"Frozen split {f.name}: {len(s) - len(sub)} rows could not be matched.")
            lc = PROTOCOLS[protocol]["label_col"]
            sub["y"] = sub[lc].map({c: i for i, c in enumerate(classes)}).astype(int)
            return sub, f"frozen:{f}"
    return make_split(all_df, protocol, k), "regenerated"


def check_split(df: pd.DataFrame, grouped: bool) -> dict:
    roles = df.role.value_counts().to_dict()
    gr = df.groupby("dup_group").role.nunique()
    crossing = int((gr > 1).sum())
    if grouped and crossing:
        raise AssertionError(f"{crossing} duplicate groups cross split boundaries in a grouped protocol.")
    test = df[df.role == "test"]
    rest = df[df.role != "test"]
    return dict(sizes=roles, groups_crossing=crossing,
                leak_test_vs_trainval=leak_rate(test.dup_group, rest.dup_group))


# =====================================================================================
# 8. Models
# =====================================================================================

MODEL_ZOO = {
    # name: (family, lr, weight_decay)
    "resnet50": ("torchvision", 3e-4, 1e-4),
    "efficientnet_b0": ("torchvision", 3e-4, 1e-4),
    "convnext_tiny": ("torchvision", 3e-4, 1e-4),
    "dinov2_s14_lora": ("timm_lora", 1e-3, 0.05),
}


class LoRALinear:  # defined lazily below to avoid importing torch at module import time
    pass


def _make_lora_linear():
    import torch.nn as nn

    class _LoRALinear(nn.Module):
        """y = W x + (alpha / r) * B A x, with B initialised to zero (LoRA, Hu et al., 2022)."""

        def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad = False
            self.A = nn.Linear(base.in_features, r, bias=False)
            self.B = nn.Linear(r, base.out_features, bias=False)
            nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.B.weight)
            self.scale = alpha / r

        def forward(self, x):
            return self.base(x) + self.scale * self.B(self.A(x))

    return _LoRALinear


def build_model(name: str, num_classes: int, pretrained: bool = True, lora_r: int = 8):
    import torch.nn as nn
    if name == "resnet50":
        from torchvision.models import resnet50, ResNet50_Weights
        m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if name == "efficientnet_b0":
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        m = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    if name == "convnext_tiny":
        from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
        m = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
        return m
    if name == "dinov2_s14_lora":
        import torch
        Lora = _make_lora_linear()
        backbone = build_dinov2(pretrained, 224)
        for p in backbone.parameters():
            p.requires_grad = False
        for blk in backbone.blocks:
            blk.attn.qkv = Lora(blk.attn.qkv, r=lora_r, alpha=2.0 * lora_r)

        class DinoLoRA(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = backbone
                d = backbone.num_features
                self.head = nn.Linear(2 * d, num_classes)

            def forward(self, x):
                t = self.backbone.forward_features(x)          # (B, 1 + N, D), final LayerNorm applied
                p = self.backbone.num_prefix_tokens
                feat = torch.cat([t[:, 0], t[:, p:].mean(1)], dim=1)
                return self.head(feat)

        return DinoLoRA()
    raise ValueError(f"Unknown model {name}")


def count_parameters(model) -> Tuple[int, int]:
    tot = sum(p.numel() for p in model.parameters())
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return tot, tr


# =====================================================================================
# 9. Training and evaluation
# =====================================================================================

TRAIN_RECIPE = dict(img_size=224, epochs=30, batch_size=64, warmup_epochs=1, amp=True,
                    scale=(0.6, 1.0), ratio=(3 / 4, 4 / 3), rotation=20.0, hflip=0.5, vflip=0.5,
                    brightness=0.15, contrast=0.15, label_smoothing=0.0, grad_clip=1.0, num_workers=2)


def gpu_augment(x, recipe: dict):
    """Batch augmentation on GPU: random resized crop + rotation + flips (one affine warp per image),
    then brightness/contrast jitter. x: float tensor in [0,1], (B,3,H,W). Output (B,3,img,img)."""
    import torch
    import torch.nn.functional as F
    B = x.shape[0]
    dev = x.device
    area = torch.empty(B, device=dev).uniform_(*recipe["scale"])
    logr = torch.empty(B, device=dev).uniform_(math.log(recipe["ratio"][0]), math.log(recipe["ratio"][1]))
    ar = torch.exp(logr)
    sw = torch.sqrt(area * ar).clamp(max=1.0)
    sh = torch.sqrt(area / ar).clamp(max=1.0)
    tx = (torch.rand(B, device=dev) * 2 - 1) * (1 - sw)
    ty = (torch.rand(B, device=dev) * 2 - 1) * (1 - sh)
    ang = (torch.rand(B, device=dev) * 2 - 1) * math.radians(recipe["rotation"])
    fx = torch.where(torch.rand(B, device=dev) < recipe["hflip"], -1.0, 1.0)
    fy = torch.where(torch.rand(B, device=dev) < recipe["vflip"], -1.0, 1.0)
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = sw * cos * fx
    theta[:, 0, 1] = -sh * sin * fy
    theta[:, 1, 0] = sw * sin * fx
    theta[:, 1, 1] = sh * cos * fy
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    s = recipe["img_size"]
    grid = F.affine_grid(theta, (B, 3, s, s), align_corners=False)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    b = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * recipe["brightness"]
    c = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * recipe["contrast"]
    m = out.mean(dim=(1, 2, 3), keepdim=True)
    return ((out * b - m) * c + m).clamp(0, 1)


def _normalise(x):
    import torch
    mean = torch.tensor((0.485, 0.456, 0.406), device=x.device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


class CacheDataset:
    """Returns uint8 HWC images from the memmap cache and integer labels."""

    def __init__(self, cache_file: str, gids: Sequence[int], labels: Sequence[int]):
        self.cache_file = cache_file
        self.gids = np.asarray(gids)
        self.labels = np.asarray(labels, dtype=np.int64)
        self._mm = None

    def __len__(self):
        return len(self.gids)

    def __getitem__(self, i):
        if self._mm is None:
            self._mm = np.load(self.cache_file, mmap_mode="r")
        return np.ascontiguousarray(self._mm[self.gids[i]]), self.labels[i]


def _loader(ds, bs, shuffle, workers, seed):
    import torch
    from torch.utils.data import DataLoader
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, pin_memory=True,
                      drop_last=shuffle and len(ds) > bs, generator=g, persistent_workers=workers > 0)


def predict(model, loader, device, img_size: int, amp: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    import torch
    import torch.nn.functional as F
    model.eval()
    P, Y = [], []
    with torch.no_grad():
        for xb, yb in loader:
            x = xb.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", antialias=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
                logits = model(_normalise(x))
            P.append(logits.float().softmax(1).cpu().numpy())
            Y.append(yb.numpy())
    return np.concatenate(P), np.concatenate(Y)


def train_and_evaluate(run_name: str, model_name: str, split: pd.DataFrame, classes: List[str],
                       cache_file: str, out_dir, device, seed: int = 42, pretrained: bool = True,
                       recipe: dict = TRAIN_RECIPE, external: Optional[Dict[str, pd.DataFrame]] = None,
                       save_weights: bool = False, log=print) -> dict:
    """Train one (protocol, model, fold) run and evaluate the best-validation checkpoint.

    split: rows with gid, y, role in {train,val,test}. external: name -> DataFrame(gid, y, ...)
    evaluated with the same checkpoint (e.g. HK8 for a model trained on Kvasir-v2).
    Writes result.json, history.csv, preds_<set>.csv into out_dir/run_name.
    """
    import copy
    import torch
    import torch.nn as nn

    out = Path(out_dir) / run_name
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    torch.backends.cudnn.benchmark = True
    fam, lr, wd = MODEL_ZOO[model_name]
    model = build_model(model_name, len(classes), pretrained).to(device)
    n_tot, n_tr = count_parameters(model)
    tr, va, te = (split[split.role == r] for r in ("train", "val", "test"))
    W = recipe["num_workers"]
    dl_tr = _loader(CacheDataset(cache_file, tr.gid, tr.y), recipe["batch_size"], True, W, seed)
    dl_va = _loader(CacheDataset(cache_file, va.gid, va.y), 2 * recipe["batch_size"], False, W, seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    steps_per_epoch = max(1, len(dl_tr))
    total = recipe["epochs"] * steps_per_epoch
    warm = recipe["warmup_epochs"] * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=recipe["amp"] and device.type == "cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=recipe["label_smoothing"])
    hist, best, best_state, t0 = [], -1.0, None, time.time()
    for ep in range(recipe["epochs"]):
        model.train()
        tl, nb = 0.0, 0
        for xb, yb in dl_tr:
            x = xb.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            y = yb.to(device, non_blocking=True)
            x = _normalise(gpu_augment(x, recipe))
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=recipe["amp"] and device.type == "cuda"):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, recipe["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += float(loss)
            nb += 1
        pv, yv = predict(model, dl_va, device, recipe["img_size"], recipe["amp"])
        f1v = macro_f1(yv, pv.argmax(1))
        hist.append(dict(epoch=ep + 1, train_loss=tl / max(1, nb), val_macro_f1=f1v, lr=opt.param_groups[0]["lr"],
                         seconds=time.time() - t0))
        if f1v > best:
            best, best_ep = f1v, ep + 1
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        log(f"[{run_name}] ep {ep + 1:02d} loss {tl / max(1, nb):.4f} val_F1 {f1v:.4f} ({time.time() - t0:.0f}s)")
    model.load_state_dict(best_state)
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
    if save_weights:
        torch.save(best_state, out / "best.pt")

    def evaluate(df: pd.DataFrame, tag: str) -> dict:
        dl = _loader(CacheDataset(cache_file, df.gid, df.y), 2 * recipe["batch_size"], False, W, seed)
        p, y = predict(model, dl, device, recipe["img_size"], recipe["amp"])
        keep = [c for c in df.columns if c in ("path", "dataset", "label", "label8", "dup_group", "strict", "subset")]
        pr = df[keep].reset_index(drop=True).copy()
        pr["y"], pr["pred"] = y, p.argmax(1)
        for j in range(p.shape[1]):
            pr[f"prob_{j}"] = p[:, j]
        pr.to_csv(out / f"preds_{tag}.csv", index=False)
        return classification_metrics(y, p, len(classes))

    res = dict(run=run_name, model=model_name, n_params=n_tot, n_trainable=n_tr, best_epoch=best_ep,
               best_val_macro_f1=best, train_seconds=time.time() - t0, sizes={r: int((split.role == r).sum()) for r in ("train", "val", "test")},
               classes=classes, recipe=recipe, seed=seed, pretrained=pretrained, env=environment_report())
    res["test"] = evaluate(te, "test")
    for name, df in (external or {}).items():
        res[name] = evaluate(df, name)
    save_json(res, out / "result.json")
    log(f"[{run_name}] done: test macro-F1 {res['test']['macro_f1']:.4f}")
    return res


# =====================================================================================
# 10. Metrics and statistics
# =====================================================================================

def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    """Macro-F1 over the classes present in y (classes absent from a test set are not scored)."""
    from sklearn.metrics import f1_score
    return float(f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0))


def classification_metrics(y: np.ndarray, prob: np.ndarray, n_classes: int) -> dict:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score
    pred = prob.argmax(1)
    labs = np.unique(y)
    rec = recall_score(y, pred, labels=labs, average=None, zero_division=0)
    return dict(n=int(len(y)), macro_f1=macro_f1(y, pred), accuracy=float(accuracy_score(y, pred)),
                balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                per_class_recall={int(c): float(r) for c, r in zip(labs, rec)})


def group_bootstrap_ci(y, pred, groups, stat=macro_f1, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile CI that resamples duplicate groups (not images)."""
    rng = np.random.default_rng(seed)
    y, pred, groups = map(np.asarray, (y, pred, groups))
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == i)[0] for i in range(len(ug))]
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ug), len(ug))
        idx = np.concatenate([members[i] for i in pick])
        vals.append(stat(y[idx], pred[idx]))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(stat(y, pred)), float(lo), float(hi)


def group_bootstrap_diff(y1, p1, g1, y2, p2, g2, stat=macro_f1, n_boot: int = 2000, seed: int = 0):
    """CI of stat(set1) - stat(set2) for two disjoint image sets, resampling groups within each set."""
    rng = np.random.default_rng(seed)

    def prep(y, p, g):
        y, p, g = map(np.asarray, (y, p, g))
        ug, inv = np.unique(g, return_inverse=True)
        return y, p, [np.where(inv == i)[0] for i in range(len(ug))]

    A, B = prep(y1, p1, g1), prep(y2, p2, g2)
    diffs = []
    for _ in range(n_boot):
        ia = np.concatenate([A[2][i] for i in rng.integers(0, len(A[2]), len(A[2]))])
        ib = np.concatenate([B[2][i] for i in rng.integers(0, len(B[2]), len(B[2]))])
        diffs.append(stat(A[0][ia], A[1][ia]) - stat(B[0][ib], B[1][ib]))
    d0 = stat(np.asarray(y1), np.asarray(p1)) - stat(np.asarray(y2), np.asarray(p2))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return float(d0), float(lo), float(hi)


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact (binomial) McNemar test on paired correctness vectors."""
    from scipy.stats import binomtest
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return dict(only_a=n01, only_b=n10, p=float(p))


def holm(pvals: Sequence[float]) -> List[float]:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


# =====================================================================================
# 11. Aggregation
# =====================================================================================

def collect_results(runs_dir) -> pd.DataFrame:
    rows = []
    for f in sorted(Path(runs_dir).glob("*/result.json")):
        r = json.loads(f.read_text())
        proto, model, fold = r["run"].split("__")
        for ev in [k for k in r if isinstance(r[k], dict) and "macro_f1" in r[k]]:
            rows.append(dict(protocol=proto, model=model, fold=int(fold.replace("f", "")), eval=ev,
                             macro_f1=r[ev]["macro_f1"], accuracy=r[ev]["accuracy"],
                             balanced_accuracy=r[ev]["balanced_accuracy"], n=r[ev]["n"]))
    return pd.DataFrame(rows)


def hk8_leaky_vs_strict(runs_dir, n_boot: int = 2000) -> pd.DataFrame:
    """For every Kvasir-v2-trained run: macro-F1 on HK8-leaky, HK8-strict, and on the overlapping
    images only, with a group-bootstrap CI of (overlap - strict)."""
    rows = []
    for f in sorted(Path(runs_dir).glob("kv2_*__*__f*/preds_hk8.csv")):
        proto, model, fold = f.parent.name.split("__")
        d = pd.read_csv(f)
        s, o = d[d.strict], d[~d.strict]
        diff = group_bootstrap_diff(o.y, o.pred, o.dup_group, s.y, s.pred, s.dup_group, n_boot=n_boot)
        rows.append(dict(protocol=proto, model=model, fold=int(fold[1:]),
                         hk8_leaky=macro_f1(d.y.values, d.pred.values), hk8_strict=macro_f1(s.y.values, s.pred.values),
                         hk8_overlap_only=macro_f1(o.y.values, o.pred.values),
                         overlap_minus_strict=diff[0], ci_lo=diff[1], ci_hi=diff[2]))
    return pd.DataFrame(rows)


def mean_sd_table(df: pd.DataFrame, value: str = "macro_f1") -> pd.DataFrame:
    g = df.groupby(["protocol", "model", "eval"])[value]
    return g.agg(["mean", "std", "count"]).reset_index()


def paired_protocol_gap(df: pd.DataFrame, a: str, b: str, eval_set: str = "test") -> pd.DataFrame:
    """Per model: mean over folds of score(a) - score(b) with a t-interval across folds.
    a, b: protocol names (e.g. kv2_random, kv2_grouped). Folds are not the same images, so the
    interval describes fold-to-fold variation of the gap, not a paired image-level test."""
    from scipy import stats
    out = []
    d = df[df["eval"] == eval_set]
    for m, sub in d.groupby("model"):
        A = sub[sub.protocol == a].set_index("fold").macro_f1
        B = sub[sub.protocol == b].set_index("fold").macro_f1
        common = sorted(set(A.index) & set(B.index))
        if not common:
            continue
        diff = (A.loc[common] - B.loc[common]).values
        n = len(diff)
        half = stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
        out.append(dict(model=m, folds=n, mean_a=A.loc[common].mean(), mean_b=B.loc[common].mean(),
                        gap=diff.mean(), ci_lo=diff.mean() - half, ci_hi=diff.mean() + half))
    return pd.DataFrame(out)


# =====================================================================================
# 12. Precision-check export
# =====================================================================================

def sample_pairs_for_review(edges, near, groups: np.ndarray, sizes: Dict[str, int], seed: int = 0,
                            large_group_min: int = 20) -> pd.DataFrame:
    """Stratified sample of pairs for visual review.

    A: random accepted edges; B: pairs inside large groups (size >= large_group_min);
    C: rejected pairs just outside the thresholds (from `near`).
    """
    rng = np.random.default_rng(seed)
    rows = []
    r, c, h, s = edges
    if len(r):
        pick = rng.choice(len(r), size=min(sizes.get("A", 150), len(r)), replace=False)
        rows += [dict(stratum="A_accepted", i=int(r[k]), j=int(c[k]), hamming=int(h[k]), cosine=float(s[k])) for k in pick]
        gsize = pd.Series(groups).map(pd.Series(groups).value_counts())
        big = np.where((gsize.values[r] >= large_group_min))[0]
        if len(big):
            pick = rng.choice(big, size=min(sizes.get("B", 50), len(big)), replace=False)
            rows += [dict(stratum="B_large_group", i=int(r[k]), j=int(c[k]), hamming=int(h[k]), cosine=float(s[k])) for k in pick]
    if near is not None and len(near[0]):
        r2, c2, h2, s2 = near
        pick = rng.choice(len(r2), size=min(sizes.get("C", 50), len(r2)), replace=False)
        rows += [dict(stratum="C_rejected_near", i=int(r2[k]), j=int(c2[k]), hamming=int(h2[k]), cosine=float(s2[k])) for k in pick]
    df = pd.DataFrame(rows)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)   # blind the reviewer to the stratum
    df.insert(0, "pair_id", np.arange(len(df)))
    df["is_duplicate"] = ""
    return df


def render_pair_sheets(pairs: pd.DataFrame, cache: np.ndarray, meta: pd.DataFrame, out_dir, per_page: int = 10) -> List[str]:
    """Contact sheets: one row per pair, pair_id printed, stratum hidden. Returns file paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for p0 in range(0, len(pairs), per_page):
        chunk = pairs.iloc[p0:p0 + per_page]
        fig, axes = plt.subplots(len(chunk), 2, figsize=(5.2, 2.6 * len(chunk)))
        axes = np.atleast_2d(axes)
        for k, (_, row) in enumerate(chunk.iterrows()):
            for j, g in enumerate([row.i, row.j]):
                axes[k, j].imshow(cache[g])
                axes[k, j].axis("off")
                axes[k, j].set_title(f"#{row.pair_id}  {meta.dataset.iloc[g]}", fontsize=7)
        fig.tight_layout()
        f = out_dir / f"pairs_{p0:04d}.png"
        fig.savefig(f, dpi=90)
        plt.close(fig)
        files.append(str(f))
    return files
