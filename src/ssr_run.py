"""Run an unmodified SSR-ALC training script with two optional, documented hooks.

  --dump_preds CSV  Just before the engine's final test_step, write per-image predictions of the
                    same (in-memory) model on the labelled test set to CSV. Training, model
                    selection and the engine's own test metrics are untouched.
  --group_val       Leakage-free condition only: draw the validation set by duplicate group
                    (column `group` of the split CSV, StratifiedGroupKFold with 1/val_ratio folds)
                    instead of StratifiedShuffleSplit. Test folds come from the split CSV as usual.

Usage:
  python ssr_run.py --repo SSR_ALC --script exp5_train.py --engine engine.engine_exp_5 \
      [--dump_preds preds.csv] [--group_val] -- --config configs/exp5_default.yaml --folds 0 ...
"""
import argparse
import importlib
import os
import runpy
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--script", required=True)
ap.add_argument("--engine", required=True, help="module whose test_step is wrapped, e.g. engine.engine_exp_5")
ap.add_argument("--dump_preds", default=None)
ap.add_argument("--group_val", action="store_true")
ap.add_argument("--data_parallel", action="store_true",
                help="split each autoencoder forward over all visible GPUs (nn.DataParallel semantics)")
ap.add_argument("--small_display", action="store_true", help="smoke test only: 8 images in reconstruction plots")
ap.add_argument("--caching_cycle", action="store_true",
                help="keep itertools.cycle's caching of every batch (original behaviour; needs ~20 GB host RAM for Exp. 5)")
args, rest = ap.parse_known_args()
if rest and rest[0] == "--":
    rest = rest[1:]

repo = Path(args.repo).resolve()
os.chdir(repo)
sys.path.insert(0, str(repo))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

# ---------------------------------------------------------------- hook 1: group-aware validation split
if args.group_val:
    import utils.fold_handle as FH
    from sklearn.model_selection import StratifiedGroupKFold

    _orig_split = FH.get_fold_train_val_test_data

    def get_fold_train_val_test_data(split_csv_path, image_root, fold_idx, val_ratio=0.2, seed=42, sep=";",
                                     exclude_labels=None):
        df = pd.read_csv(split_csv_path, sep=sep)
        if "group" not in df.columns:
            return _orig_split(split_csv_path, image_root, fold_idx, val_ratio=val_ratio, seed=seed, sep=sep,
                               exclude_labels=exclude_labels)
        if exclude_labels:
            df = df[~df["class-name"].astype(str).isin({str(x) for x in exclude_labels})].reset_index(drop=True)
        test_df = df[df["split-index"] == fold_idx]
        rest_df = df[df["split-index"] != fold_idx].reset_index(drop=True)
        n_splits = int(round(1 / val_ratio))
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        tr_idx, va_idx = next(sgkf.split(rest_df["file-name"], rest_df["class-name"], rest_df["group"]))
        train_df, val_df = rest_df.iloc[tr_idx], rest_df.iloc[va_idx]
        assert not (set(train_df.group) & set(val_df.group)), "group crosses train/val"
        assert not (set(test_df.group) & set(rest_df.group)), "group crosses test/train"
        root = Path(image_root)
        to_list = lambda d: [(str(root / r["class-name"] / r["file-name"]), r["class-name"]) for _, r in d.iterrows()]
        print(f"[group_val] fold {fold_idx}: train {len(train_df)} val {len(val_df)} test {len(test_df)}")
        return to_list(train_df), to_list(val_df), to_list(test_df)

    FH.get_fold_train_val_test_data = get_fold_train_val_test_data

# ---------------------------------------------------------------- hook 2: per-image test predictions
if args.dump_preds:
    E = importlib.import_module(args.engine)
    _orig_test = E.test_step
    out_csv = Path(args.dump_preds)

    def test_step(*a, **kw):
        AE, clf, device = kw["AE"], kw["classifier"], kw["device"]
        loader = kw.get("dataloader_B", kw.get("dataloader"))
        ds = loader.dataset
        dl = torch.utils.data.DataLoader(ds, batch_size=loader.batch_size, shuffle=False, num_workers=loader.num_workers)
        AE.eval()
        clf.eval()
        P, Y = [], []
        with torch.inference_mode():
            for xb, yb in dl:
                latent, _ = AE(xb.to(device))
                P.append(torch.softmax(clf(latent), 1).float().cpu())
                Y.append(yb)
        P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy()
        df = pd.DataFrame({"path": [s[0] for s in ds.samples], "label": [s[1] for s in ds.samples], "y": Y,
                           "pred": P.argmax(1)})
        for j, c in enumerate(ds.class_names):
            df[f"prob_{c}"] = P[:, j]
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
        print(f"[dump_preds] {len(df)} test images -> {out_csv}")
        return _orig_test(*a, **kw)

    E.test_step = test_step

# ---------------------------------------------------------------- hook 3: data-parallel autoencoder forward
if args.data_parallel and torch.cuda.device_count() > 1:
    import engine.models.autoencoder as AEM
    devs = list(range(torch.cuda.device_count()))

    def _wrap(cls):
        orig = cls.forward

        def forward(self, x):
            if getattr(self, "_in_dp", False) or x.shape[0] < len(devs):
                return orig(self, x)
            self._in_dp = True          # copied into the replicas, so they run the original forward
            try:
                return torch.nn.parallel.data_parallel(self, x, device_ids=devs)
            finally:
                self._in_dp = False
        cls.forward = forward

    for name in ["ConvAutoencoder", "DeepConvAutoencoder", "DeepConvAutoencoderV1"]:
        _wrap(getattr(AEM, name))
    print(f"[data_parallel] autoencoder forward split over GPUs {devs}")

# ---------------------------------------------------------------- hook 4: non-caching cycle over data loaders
# The Exp. 5 engine iterates its unlabelled and labelled loaders with itertools.cycle(loader). itertools.cycle
# stores every element of its first pass, i.e. every augmented batch of the epoch (176 unlabelled batches of
# 128 x 3 x 256 x 256 float32 = 17.7 GB, plus the labelled ones). On a 30 GB machine this kills the process
# in the first epoch. Here cycle() over a DataLoader re-iterates the loader instead of replaying stored
# batches. The number of steps, the batches of the longer loader and the test loop (shuffle=False,
# deterministic transform, so the same first batches are re-drawn) are unchanged; only the few training
# batches replayed from the shorter loader are re-sampled with fresh augmentation instead of repeated.
if not args.caching_cycle:
    import itertools as _it
    import types as _types

    def _lazy_cycle(iterable):
        if isinstance(iterable, torch.utils.data.DataLoader):
            def gen():
                if len(iterable) == 0:
                    return
                while True:
                    for b in iterable:
                        yield b
            return gen()
        return _it.cycle(iterable)

    _shim = _types.ModuleType("itertools_shim")
    _shim.__dict__.update({k: getattr(_it, k) for k in dir(_it) if not k.startswith("__")})
    _shim.cycle = _lazy_cycle
    _E4 = importlib.import_module(args.engine)
    if hasattr(_E4, "itertools"):
        _E4.itertools = _shim
        print("[lazy_cycle] DataLoader batches are re-drawn instead of cached by itertools.cycle")
    if hasattr(_E4, "cycle"):
        _E4.cycle = _lazy_cycle

if args.small_display:
    import functools
    E2 = importlib.import_module(args.engine)
    for fn in ["display_random_images", "display_random_images_labeled"]:
        if hasattr(E2, fn):
            setattr(E2, fn, functools.partial(getattr(E2, fn), num_images=8, num_images_per_row=4))

# ---------------------------------------------------------------- guard: a training batch of one image
# BatchNorm1d raises an error in training mode on a batch of one sample, which happens when a shuffled
# training loader ends with a single image. Only in that case the batch is normalised with the running
# statistics (as in eval mode) instead of crashing; every other batch is untouched.
_bn1d_forward = torch.nn.BatchNorm1d.forward


def _bn1d_guarded(self, x):
    if self.training and x.shape[0] == 1:
        self.eval()
        try:
            return _bn1d_forward(self, x)
        finally:
            self.train()
    return _bn1d_forward(self, x)


torch.nn.BatchNorm1d.forward = _bn1d_guarded

sys.argv = [args.script] + rest
runpy.run_path(str(repo / args.script), run_name="__main__")
