"""rama: re-evaluating Ramamurthy et al. (2022), Diagnostics 12:2316, under leakage control.

The paper reports 97.99 % accuracy / 97 % F1 on the 23 HyperKvasir classes. Its text states that offline
augmentation (horizontal flip, width/height shift 0.3, rotation 45 deg) produced 23,000 images and that the
training set had 15,264 images; the split itself is not described. Three protocols are compared, with the same
model, recipe, augmentation and training-set size:

  A  "augment, then split": a pool of 1,000 images per class (originals + augmented copies) is split at random,
     so copies of one original can sit in train and test (the protocol consistent with the reported numbers).
  B  "split, then augment": originals are split (stratified, image level); only the training part is augmented
     to the same per-class size; validation and test contain original images only.
  C  as B, but the split keeps near-duplicate groups (frozen audit groups) on one side.

All three use 6 stratified folds: test = fold r, validation = fold r+1, training = the other four (r = 0..4).
Augmented images are generated deterministically from (seed, source image, copy number), which is equivalent to
storing them offline.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

PAPER = dict(accuracy=97.99, f1=97.0, precision=97.0, recall=98.0, n_augmented=23000, n_train=15264,
             batch_size=16, epochs_effnet=50, epochs_effimix=50, epochs_combined=100)
PER_CLASS = 1000                      # 23 classes x 1,000 = 23,000 images
N_SPLITS = 6                          # 4/6 of 23,000 = 15,333 training images (paper: 15,264)
AUG = dict(hflip=0.5, rotation=45.0, shift=0.3)       # Keras ImageDataGenerator style, fill_mode "nearest"
RECIPE = dict(img_size=224, batch_size=16, amp=True, num_workers=4,
              effnet=dict(epochs=50, lr=1e-3, wd=1e-4),
              effimix=dict(epochs=50, lr=1e-4, wd=1e-4),
              combined=dict(epochs=100, lr=1e-4, wd=1e-4))
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


# ------------------------------------------------------------------------------------------------
# data
# ------------------------------------------------------------------------------------------------

def norm_name(s: str) -> str:
    return s.strip().lower().replace("_", "-").replace(" ", "-")


def index_hyperkvasir(root: str) -> pd.DataFrame:
    rows = [dict(path=str(p), label=norm_name(p.parent.name), stem=p.stem)
            for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXT]
    df = pd.DataFrame(rows).sort_values("path").reset_index(drop=True)
    if df.stem.duplicated().any():
        raise ValueError("repeated file stems in HyperKvasir labelled images")
    return df


def attach_groups(meta: pd.DataFrame, dedup_csv: str) -> pd.DataFrame:
    """dup_group from the frozen audit file (HyperKvasir rows), matched by file stem; labels must agree."""
    g = pd.read_csv(dedup_csv)
    g = g[g.dataset.astype(str).str.contains("hyper", case=False)].copy()
    g["stem"] = g.path.map(lambda s: Path(s).stem)
    m = meta.merge(g[["stem", "label", "dup_group"]].rename(columns={"label": "label_frozen"}), on="stem", how="left")
    if m.dup_group.isna().any():
        raise ValueError(f"{int(m.dup_group.isna().sum())} images missing from {dedup_csv}")
    bad = m[m.label.map(norm_name) != m.label_frozen.map(norm_name)]
    if len(bad):
        raise ValueError(f"{len(bad)} label mismatches with the frozen file, e.g. {bad.path.iloc[0]}")
    m["dup_group"] = m.dup_group.astype(int)
    return m.drop(columns="label_frozen")


def audit_groups(cache: np.ndarray, device) -> np.ndarray:
    """Fallback when no frozen file is attached: the paper's rule on HyperKvasir only (needs kvleak.py)."""
    import kvleak as K
    idx = np.arange(len(cache))
    bits = K.phash_bits(cache, idx)
    emb = K.dinov2_embeddings(cache, idx, device)
    r, c, _, _ = K.find_edges(bits, emb, device=device)["edges"]
    return K.connected_groups(len(cache), r, c)


def load_resized(path: str, size: int) -> np.ndarray:
    from PIL import Image
    im = Image.open(path)
    im.draft("RGB", (size * 2, size * 2))
    return np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR, reducing_gap=2.0), dtype=np.uint8)


def build_cache(paths: Sequence[str], size: int, out_file, n_threads: int = 8) -> np.ndarray:
    import hashlib
    from concurrent.futures import ThreadPoolExecutor
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(("|".join(Path(p).name for p in paths) + str(size)).encode()).hexdigest()
    meta = out_file.with_suffix(".json")
    if out_file.exists() and meta.exists() and json.loads(meta.read_text()).get("key") == key:
        return np.load(out_file, mmap_mode="r")
    mm = np.lib.format.open_memmap(out_file, mode="w+", dtype=np.uint8, shape=(len(paths), size, size, 3))
    t0 = time.time()

    def work(i):
        mm[i] = load_resized(paths[i], size)

    with ThreadPoolExecutor(n_threads) as ex:
        list(ex.map(work, range(len(paths))))
    mm.flush()
    del mm
    meta.write_text(json.dumps({"key": key, "n": len(paths), "size": size}))
    print(f"[cache] {len(paths)} images in {time.time() - t0:.0f}s")
    return np.load(out_file, mmap_mode="r")


def keras_aug(img: np.ndarray, rng: np.random.Generator, aug: dict = AUG) -> np.ndarray:
    """Horizontal flip, rotation in [-45, 45] deg and shifts in [-0.3, 0.3] of width/height, edge pixels
    repeated (Keras fill_mode="nearest")."""
    import cv2
    h, w = img.shape[:2]
    if rng.random() < aug["hflip"]:
        img = img[:, ::-1]
    ang = rng.uniform(-aug["rotation"], aug["rotation"])
    tx, ty = rng.uniform(-aug["shift"], aug["shift"]) * w, rng.uniform(-aug["shift"], aug["shift"]) * h
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    M[0, 2] += tx
    M[1, 2] += ty
    return cv2.warpAffine(np.ascontiguousarray(img), M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def augmented_image(cache, gid: int, aug: int, seed: int = 2022) -> np.ndarray:
    img = np.asarray(cache[gid])
    return img if aug == 0 else keras_aug(img, np.random.default_rng([seed, int(gid), int(aug)]))


def balance(rows: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    """Per class: classes with >= per_class originals are subsampled; smaller classes keep all originals and
    receive augmented copies of randomly chosen originals (copy numbers 1, 2, ... per source image)."""
    rng = np.random.default_rng(seed)
    out = []
    for _, d in rows.groupby("y", sort=True):
        g = d.gid.to_numpy()
        if len(g) >= per_class:
            out.append(pd.DataFrame(dict(gid=rng.choice(g, per_class, replace=False), aug=0)))
            continue
        src = rng.choice(g, per_class - len(g), replace=True)
        copy = pd.Series(src).groupby(src).cumcount().to_numpy() + 1
        out.append(pd.DataFrame(dict(gid=np.r_[g, src], aug=np.r_[np.zeros(len(g), int), copy])))
    res = pd.concat(out, ignore_index=True)
    return res.merge(rows.drop_duplicates("gid")[["gid", "y", "label", "dup_group"]], on="gid", how="left")


def fold_assignment(protocol: str, meta: pd.DataFrame, pool: Optional[pd.DataFrame], seed: int = 42) -> np.ndarray:
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    if protocol == "A":
        X = pool
        it = StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed).split(X, X.y)
    elif protocol == "B":
        X = meta
        it = StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed).split(X, X.y)
    elif protocol == "C":
        X = meta
        it = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=seed).split(X, X.y, X.dup_group)
    else:
        raise ValueError(protocol)
    fold = np.full(len(X), -1)
    for k, (_, te) in enumerate(it):
        fold[te] = k
    return fold


def make_split(protocol: str, r: int, meta: pd.DataFrame, pool: pd.DataFrame, folds: np.ndarray,
               seed: int) -> pd.DataFrame:
    """Rows (gid, aug, y, role) for repetition r: test fold r, validation fold r+1, training the rest."""
    te_f, va_f = r % N_SPLITS, (r + 1) % N_SPLITS
    if protocol == "A":
        d = pool.copy()
        d["role"] = np.where(folds == te_f, "test", np.where(folds == va_f, "val", "train"))
    else:
        base = meta.copy()
        base["role"] = np.where(folds == te_f, "test", np.where(folds == va_f, "val", "train"))
        tr_target = int(round(PER_CLASS * (N_SPLITS - 2) / N_SPLITS))
        tr = balance(base[base.role == "train"], tr_target, seed + 1000 * r)
        tr["role"] = "train"
        ev = base[base.role != "train"].assign(aug=0)
        d = pd.concat([tr, ev[["gid", "aug", "y", "label", "dup_group", "role"]]], ignore_index=True)
    trn = d[d.role == "train"]
    src, grp = set(trn.gid), set(trn.dup_group)
    d["src_in_train"] = d.gid.isin(src) & (d.role != "train")
    d["group_in_train"] = d.dup_group.isin(grp) & (d.role != "train")
    return d[["gid", "aug", "y", "label", "dup_group", "role", "src_in_train", "group_in_train"]]


def split_report(d: pd.DataFrame) -> dict:
    te = d[d.role == "test"]
    return dict(n_train=int((d.role == "train").sum()), n_val=int((d.role == "val").sum()), n_test=len(te),
                test_augmented_pct=100 * float((te.aug > 0).mean()),
                test_source_in_train_pct=100 * float(te.src_in_train.mean()),
                test_group_in_train_pct=100 * float(te.group_in_train.mean()))


# ------------------------------------------------------------------------------------------------
# models
# ------------------------------------------------------------------------------------------------

def build_model(kind: str, nc: int, pretrained: bool = True):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Mish(nn.Module):
        def forward(self, x):
            return x * torch.tanh(F.softplus(x))

    def cbm(i, o, k=3, s=1):
        return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), Mish())

    class Fire(nn.Module):
        """SqueezeNet fire block: 1x1 squeeze, then mixed 1x1 / 3x3 expand, concatenated."""
        def __init__(self, i, s, e):
            super().__init__()
            self.sq = cbm(i, s, 1)
            self.e1 = cbm(s, e, 1)
            self.e3 = cbm(s, e, 3)

        def forward(self, x):
            x = self.sq(x)
            return torch.cat([self.e1(x), self.e3(x)], 1)

    class Effimix(nn.Module):
        """Re-implementation of the paper's custom branch from its description (layer counts not given):
        stage 1 = two fire blocks; stage 2 = background erasing / foreground mining with a gated unit;
        stage 3 = convolution, batch normalisation and Mish."""
        def __init__(self, nc):
            super().__init__()
            self.stem = nn.Sequential(cbm(3, 64, 3, 2), nn.MaxPool2d(3, 2, 1))
            self.stage1 = nn.Sequential(Fire(64, 16, 64), Fire(128, 32, 64), nn.MaxPool2d(3, 2, 1))
            self.att = nn.Conv2d(128, 1, 1)
            self.gate = nn.Sequential(nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 128))
            self.fg = cbm(128, 128)
            self.bg = cbm(128, 128)
            self.stage3 = nn.Sequential(cbm(128, 256), cbm(256, 256, 3, 2))
            self.feat_dim = 256
            self.head = nn.Linear(256, nc)

        def features(self, x):
            f = self.stage1(self.stem(x))
            a = torch.sigmoid(self.att(f))                         # foreground probability map
            fg, bg = self.fg(f * a), self.bg(f * (1 - a))          # foreground mining / background erasing
            g = torch.sigmoid(self.gate(f.mean((2, 3))))[:, :, None, None]
            f = fg + g * bg                                        # gated unit decides how much background to keep
            return self.stage3(f).mean((2, 3))

        def forward(self, x):
            return self.head(self.features(x))

    def effnet():
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        m = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, nc)
        return m

    class Combined(nn.Module):
        def __init__(self):
            super().__init__()
            self.eff = effnet()
            self.mix = Effimix(nc)
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280 + self.mix.feat_dim, nc))

        def forward(self, x):
            a = torch.flatten(self.eff.avgpool(self.eff.features(x)), 1)
            return self.head(torch.cat([a, self.mix.features(x)], 1))

    if kind == "effnet":
        return effnet()
    if kind == "effimix":
        return Effimix(nc)
    if kind == "combined":
        return Combined()
    raise ValueError(kind)


# ------------------------------------------------------------------------------------------------
# training
# ------------------------------------------------------------------------------------------------

class AugDataset:
    def __init__(self, cache_file: str, d: pd.DataFrame, seed: int = 2022):
        self.cache_file, self.seed = cache_file, seed
        self.gid, self.aug, self.y = d.gid.to_numpy(), d.aug.to_numpy(), d.y.to_numpy().astype(np.int64)
        self._mm = None

    def __len__(self):
        return len(self.gid)

    def __getitem__(self, i):
        if self._mm is None:
            self._mm = np.load(self.cache_file, mmap_mode="r")
        return np.ascontiguousarray(augmented_image(self._mm, self.gid[i], self.aug[i], self.seed)), self.y[i]


def _loader(ds, bs, shuffle, workers, seed):
    import torch
    from torch.utils.data import DataLoader
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, pin_memory=True,
                      drop_last=False, generator=g, persistent_workers=workers > 0)


def _prep(xb, device, size):
    import torch.nn.functional as F
    import torch
    x = xb.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True)
    mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def predict(model, loader, device, recipe) -> np.ndarray:
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for xb, _ in loader:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=recipe["amp"] and device.type == "cuda"):
                out.append(model(_prep(xb, device, recipe["img_size"])).float().softmax(1).cpu().numpy())
    return np.concatenate(out)


def metrics(y, prob) -> dict:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score
    p = prob.argmax(1)
    labs = np.unique(y)
    kw = dict(labels=labs, average="macro", zero_division=0)
    return dict(n=int(len(y)), macro_f1=100 * f1_score(y, p, **kw), accuracy=100 * accuracy_score(y, p),
                balanced_accuracy=100 * balanced_accuracy_score(y, p), macro_precision=100 * precision_score(y, p, **kw),
                macro_recall=100 * recall_score(y, p, **kw),
                weighted_f1=100 * f1_score(y, p, labels=labs, average="weighted", zero_division=0))


def train_job(job: dict, work: Path, device, recipe: dict = RECIPE, pretrained: bool = True, log=print) -> dict:
    """One run. A checkpoint is written after every epoch, so an interrupted run continues where it stopped."""
    import copy
    import torch
    import torch.nn as nn
    out = work / "runs" / job["name"]
    out.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(job["split_csv"])
    classes = json.loads(Path(job["classes_json"]).read_text())
    hp = recipe[job["model"]]
    seed = int(job["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    model = build_model(job["model"], len(classes), pretrained).to(device)
    if job["model"] == "combined":                 # sub-modules start from their own trained weights
        eff = torch.load(job["init"]["effnet"], map_location="cpu")
        mix = torch.load(job["init"]["effimix"], map_location="cpu")
        model.eff.load_state_dict(eff)
        model.mix.load_state_dict(mix)
    tr, va, te = (split[split.role == r] for r in ("train", "val", "test"))
    W, bs = recipe["num_workers"], recipe["batch_size"]
    dl_va = _loader(AugDataset(job["cache_file"], va), 4 * bs, False, W, seed)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    scaler = torch.amp.GradScaler("cuda", enabled=recipe["amp"] and device.type == "cuda")
    crit = nn.CrossEntropyLoss()
    start, best, best_ep, hist = 0, -1.0, 0, []
    ck = out / "last.pt"
    if ck.exists():
        s = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        scaler.load_state_dict(s["scaler"])
        start, best, best_ep, hist = s["epoch"], s["best"], s["best_ep"], s["hist"]
        torch.set_rng_state(s["rng"])
        log(f"[{job['name']}] resumed at epoch {start}")
    dl_tr = _loader(AugDataset(job["cache_file"], tr), bs, True, W, seed + start)
    t0 = time.time() - (hist[-1]["seconds"] if hist else 0.0)
    for ep in range(start, hp["epochs"]):
        model.train()
        tl, nb, te0 = 0.0, 0, time.time()
        for xb, yb in dl_tr:
            x, y = _prep(xb, device, recipe["img_size"]), yb.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=recipe["amp"] and device.type == "cuda"):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += float(loss)
            nb += 1
        pv = predict(model, dl_va, device, recipe)
        f1v = metrics(va.y.to_numpy(), pv)["macro_f1"]
        hist.append(dict(epoch=ep + 1, train_loss=tl / max(1, nb), val_macro_f1=f1v, epoch_seconds=time.time() - te0,
                         seconds=time.time() - t0))
        if f1v > best:
            best, best_ep = f1v, ep + 1
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "best.pt")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), epoch=ep + 1,
                        best=best, best_ep=best_ep, hist=hist, rng=torch.get_rng_state()), ck)
        log(f"[{job['name']}] ep {ep + 1:03d}/{hp['epochs']} loss {tl / max(1, nb):.4f} val_F1 {f1v:.2f} "
            f"({time.time() - te0:.0f}s/epoch)")
    model.load_state_dict(torch.load(out / "best.pt", map_location="cpu"))
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
    res = dict(job=job, best_epoch=best_ep, best_val_macro_f1=best, train_seconds=hist[-1]["seconds"] if hist else 0,
               sizes={r: int((split.role == r).sum()) for r in ("train", "val", "test")}, recipe=recipe, hp=hp)
    for tag, df in (("val", va), ("test", te)):
        p = predict(model, _loader(AugDataset(job["cache_file"], df), 4 * bs, False, W, seed), device, recipe)
        res[tag] = metrics(df.y.to_numpy(), p)
        pr = df.reset_index(drop=True).copy()
        pr["pred"] = p.argmax(1)
        pr["prob_true"] = p[np.arange(len(p)), pr.y.to_numpy()]
        pr.to_csv(out / f"preds_{tag}.csv", index=False)
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    ck.unlink(missing_ok=True)                     # keep best.pt only
    log(f"[{job['name']}] done: test macro-F1 {res['test']['macro_f1']:.2f}, accuracy {res['test']['accuracy']:.2f}")
    return res


# ------------------------------------------------------------------------------------------------
# scheduler (two GPUs, dependencies, time budget)
# ------------------------------------------------------------------------------------------------

def run_jobs(jobs: List[dict], work: Path, worker: Path, n_gpus: int, poll: int = 30,
             launch_deadline: Optional[float] = None, kill_deadline: Optional[float] = None,
             progress_every: int = 600, retry_failed: bool = True, env_extra: Optional[dict] = None):
    import subprocess
    import sys
    done = lambda n: (work / "runs" / n / "result.json").exists()
    (work / "logs").mkdir(parents=True, exist_ok=True)
    (work / "jobs").mkdir(parents=True, exist_ok=True)
    failed = set()
    if not retry_failed:
        failed = {p.stem for p in (work / "logs").glob("*.failed")}
    for p in (work / "logs").glob("*.failed"):
        if retry_failed:
            p.unlink()
    pending = [j for j in jobs if not done(j["name"]) and j["name"] not in failed]
    free = list(range(max(1, n_gpus)))
    running, last = [], time.time()
    print(f"{len(jobs)} jobs, {len(pending)} to run, {n_gpus} GPU(s)", flush=True)
    while pending or running:
        now = time.time()
        if kill_deadline and now > kill_deadline:
            for j, p, t0, g in running:
                p.terminate()
                print(time.strftime("%H:%M:%S"), f"time budget: stopped {j['name']} (continues next session)", flush=True)
            for j, p, t0, g in running:
                try:
                    p.wait(60)
                except Exception:
                    p.kill()
            return
        if now - last > progress_every and running:
            for j, p, t0, g in running:
                lf = work / "logs" / f"{j['name']}.log"
                tail = lf.read_text().strip().splitlines()[-1:] if lf.exists() else [""]
                print(time.strftime("%H:%M:%S"), f"  {j['name']} ({(now - t0) / 60:.0f} min): {tail[0][-110:]}", flush=True)
            last = now
        for item in list(running):
            j, p, t0, g = item
            if p.poll() is None:
                continue
            running.remove(item)
            free.append(g)
            if done(j["name"]):
                print(time.strftime("%H:%M:%S"), f"done   {j['name']} {(time.time() - t0) / 60:.1f} min", flush=True)
            else:
                (work / "logs" / f"{j['name']}.failed").write_text(f"rc={p.returncode}")
                failed.add(j["name"])
                lf = work / "logs" / f"{j['name']}.log"
                tail = "\n".join(lf.read_text().splitlines()[-25:]) if lf.exists() else ""
                print(time.strftime("%H:%M:%S"), f"FAILED {j['name']} rc={p.returncode}\n{tail}", flush=True)
        blocked = [j for j in pending if any(d in failed for d in j.get("after", []))]
        for j in blocked:
            print(f"skip   {j['name']} (dependency failed)", flush=True)
        pending = [j for j in pending if j not in blocked]
        if launch_deadline and time.time() > launch_deadline:
            if not running:
                if pending:
                    print("time budget: not starting", [j["name"] for j in pending], flush=True)
                return
            time.sleep(poll)
            continue
        for j in list(pending):
            if not free:
                break
            if all(done(d) for d in j.get("after", [])):
                g = free.pop(0)
                jf = work / "jobs" / f"{j['name']}.json"
                jf.write_text(json.dumps(j))
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1",
                           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", **(env_extra or {}))
                lf = open(work / "logs" / f"{j['name']}.log", "a")
                p = subprocess.Popen([sys.executable, str(worker), "--work", str(work), "--job", str(jf)],
                                     stdout=lf, stderr=subprocess.STDOUT, env=env)
                running.append((j, p, time.time(), g))
                pending.remove(j)
                print(time.strftime("%H:%M:%S"), f"start  {j['name']} on GPU {g}", flush=True)
        time.sleep(poll)


# ------------------------------------------------------------------------------------------------
# analysis
# ------------------------------------------------------------------------------------------------

def collect(work: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((work / "runs").glob("*/result.json")):
        r = json.loads(f.read_text())
        j = r["job"]
        rows.append(dict(name=j["name"], protocol=j["protocol"], model=j["model"], rep=j["rep"],
                         best_epoch=r["best_epoch"], train_min=r["train_seconds"] / 60,
                         **{f"test_{k}": v for k, v in r["test"].items() if k != "n"}, n_test=r["test"]["n"]))
    return pd.DataFrame(rows)


def summary_table(df: pd.DataFrame, cols=("test_macro_f1", "test_accuracy", "test_balanced_accuracy")) -> pd.DataFrame:
    g = df.groupby(["model", "protocol"])
    out = g.size().rename("n_runs").to_frame()
    for c in cols:
        out[c] = g[c].mean().round(2).astype(str) + " ± " + g[c].std(ddof=1).round(2).fillna(0).astype(str)
    return out.reset_index()


def protocol_differences(df: pd.DataFrame, model: str = "effnet", metric: str = "test_macro_f1") -> pd.DataFrame:
    """Differences between protocols, paired by repetition r (same seed and fold index; different images)."""
    from scipy import stats
    w = df[df.model == model].pivot_table(index="rep", columns="protocol", values=metric)
    rows = []
    for a, b in (("A", "B"), ("A", "C"), ("B", "C")):
        if a in w and b in w:
            d = (w[a] - w[b]).dropna()
            if len(d) >= 2:
                ci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=d.std(ddof=1) / math.sqrt(len(d)))
                p = stats.ttest_rel(w.loc[d.index, a], w.loc[d.index, b]).pvalue
            else:
                ci, p = (np.nan, np.nan), np.nan
            rows.append(dict(comparison=f"{a} - {b}", n_reps=len(d), mean_diff=round(d.mean(), 2),
                             ci_lo=round(ci[0], 2), ci_hi=round(ci[1], 2), paired_t_p=p))
    return pd.DataFrame(rows)


def seen_vs_unseen(work: Path, model: str = "effnet") -> pd.DataFrame:
    """Protocol A test images whose source image (or near-duplicate group) is also in training vs the rest."""
    from sklearn.metrics import f1_score
    rows = []
    for f in sorted((work / "runs").glob(f"A_{model}_r*/preds_test.csv")):
        d = pd.read_csv(f)
        for key in ("src_in_train", "group_in_train"):
            for flag in (True, False):
                x = d[d[key] == flag]
                if len(x):
                    rows.append(dict(run=f.parent.name, split_by=key, in_train=flag, n=len(x),
                                     accuracy=100 * float((x.y == x.pred).mean()),
                                     macro_f1=100 * f1_score(x.y, x.pred, labels=np.unique(x.y), average="macro", zero_division=0)))
    return pd.DataFrame(rows)
