"""Helpers for the SSR-ALC leakage re-evaluation notebook: data tables, clean splits, a resumable
multi-GPU job scheduler and the analyses of the per-image predictions."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import kvleak as K

HK_LANDMARKS = ["cecum", "ileum", "pylorus", "rectum", "stomach", "z-line"]


# ----------------------------------------------------------------------------- image table
def image_table(dataset_dir: Path, kvasir_dir: Path, split_csvs: Dict[str, Path], unlabeled_csv: Path) -> pd.DataFrame:
    """One row per image used by SSR-ALC: HyperKvasir landmarks, the fixed unlabeled subset, Kvasir-v2.
    Paths point into the prepared `dataset/` layout (symlinks resolved for reading)."""
    rows = []
    lab = pd.read_csv(split_csvs["hk_original"], sep=";")
    for f, c in zip(lab["file-name"], lab["class-name"]):
        rows.append(dict(source="hk_labeled", file=f, label=c, path=str(dataset_dir / "labeled" / c / f)))
    un = pd.read_csv(unlabeled_csv, sep=";")
    for f, sset in zip(un["file-name"], un["subset"]):
        rows.append(dict(source="hk_unlabeled", file=f, label=None, subset=sset, path=str(dataset_dir / "unlabeled" / sset / f)))
    kv = pd.read_csv(split_csvs["kvasir"], sep=";")
    for f, c in zip(kv["file-name"], kv["class-name"]):
        rows.append(dict(source="kvasir_v2", file=f, label=c, path=str(kvasir_dir / "labeled" / c / f)))
    df = pd.DataFrame(rows)
    df["read_path"] = df.path.map(lambda p: os.path.realpath(p))
    df["gid"] = np.arange(len(df))
    return df


def fold_of(df: pd.DataFrame, split_csv: Path) -> pd.Series:
    """Fold of each image, matched on (file name, class): Kvasir-v2 contains one file name in two class
    folders (2164dff2-d611-4570-8c60-ce88f8b2f7f3.jpg, dyed-lifted-polyps and dyed-resection-margins)."""
    s = pd.read_csv(split_csv, sep=";")
    key = dict(zip(zip(s["file-name"], s["class-name"]), s["split-index"]))
    return pd.Series([key.get((f, c)) for f, c in zip(df.file, df.label)], index=df.index)


# ----------------------------------------------------------------------------- leakage analyses
def labeled_split_leak(T: pd.DataFrame, split_csv: Path, exclude=("ileum",)) -> pd.DataFrame:
    lab = T[T.source == "hk_labeled"].copy()
    lab["fold"] = fold_of(lab, split_csv)
    lab = lab[lab.fold.notna() & ~lab.label.isin(exclude)]
    un = T[T.source == "hk_unlabeled"]
    out = []
    for k in sorted(lab.fold.unique()):
        te, rest = lab[lab.fold == k], lab[lab.fold != k]
        row = dict(fold=int(k), n_test=len(te), leak_labeled_pct=100 * K.leak_rate(te.dup_group, rest.dup_group))
        for sset in ["train", "val", "test"]:
            g = un[un.subset == sset].dup_group
            row[f"test_with_unlabeled_{sset}_dup_pct"] = 100 * K.leak_rate(te.dup_group, g)
        out.append(row)
    return pd.DataFrame(out)


def kvasir_contamination(T: pd.DataFrame, hk_split_csv: Path, pretrain_fold: int, kv_split_csv: Path) -> pd.DataFrame:
    """Kvasir-v2 images whose duplicate group also contains an image the HyperKvasir pre-training
    run saw (labelled train/val folds of `pretrain_fold` and the unlabelled train subset)."""
    lab = T[T.source == "hk_labeled"].copy()
    lab["fold"] = fold_of(lab, hk_split_csv)
    seen_lab = set(lab[lab.fold != pretrain_fold].dup_group)
    seen_un = set(T[(T.source == "hk_unlabeled") & (T.subset == "train")].dup_group)
    kv = T[T.source == "kvasir_v2"].copy()
    kv["fold"] = fold_of(kv, kv_split_csv)
    kv["dup_in_hk_labeled_pretrain"] = kv.dup_group.isin(seen_lab)
    kv["dup_in_hk_unlabeled_pretrain"] = kv.dup_group.isin(seen_un)
    kv["contaminated"] = kv.dup_in_hk_labeled_pretrain | kv.dup_in_hk_unlabeled_pretrain
    return kv


# ----------------------------------------------------------------------------- clean resources
def grouped_split_csv(T: pd.DataFrame, source: str, n_folds: int, out_csv: Path, exclude=(), drop_groups=None,
                      seed: int = 42) -> pd.DataFrame:
    """Stratified group k-fold over the images of `source`; writes file-name;class-name;split-index;group."""
    from sklearn.model_selection import StratifiedGroupKFold
    d = T[(T.source == source) & ~T.label.isin(list(exclude))].copy()
    if drop_groups is not None:
        d = d[~d.dup_group.isin(drop_groups)]
    d = d.reset_index(drop=True)
    d["split-index"] = -1
    for k, (_, te) in enumerate(StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed).split(d, d.label, d.dup_group)):
        d.loc[te, "split-index"] = k
    out = d.rename(columns={"file": "file-name", "label": "class-name", "dup_group": "group"})[["file-name", "class-name", "split-index", "group"]]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, sep=";", index=False)
    assert out.groupby("group")["split-index"].nunique().max() == 1
    return out


def filtered_original_split(T: pd.DataFrame, split_csv: Path, drop_groups: set, out_csv: Path) -> pd.DataFrame:
    """Original split with every image of `drop_groups` removed (folds otherwise unchanged)."""
    s = pd.read_csv(split_csv, sep=";")
    lab = T[T.source == "hk_labeled"]
    g = dict(zip(zip(lab.file, lab.label), lab.dup_group))
    s["group"] = [g.get((f, c)) for f, c in zip(s["file-name"], s["class-name"])]
    out = s[~s.group.isin(drop_groups)]
    out.to_csv(out_csv, sep=";", index=False)
    return out


def link_dataset(src_dataset: Path, dst: Path, unlabeled_keep: Optional[pd.DataFrame], labeled_keep: Optional[set] = None):
    """dst/labeled -> symlinks to kept labelled files; dst/unlabeled/<subset>/ -> kept unlabeled files."""
    if dst.exists():
        import shutil
        shutil.rmtree(dst)
    for cdir in (src_dataset / "labeled").iterdir():
        if not cdir.is_dir():
            continue
        for f in cdir.iterdir():
            if labeled_keep is None or f.name in labeled_keep:
                t = dst / "labeled" / cdir.name / f.name
                t.parent.mkdir(parents=True, exist_ok=True)
                t.symlink_to(os.path.realpath(f))
    for _, r in unlabeled_keep.iterrows():
        t = dst / "unlabeled" / r.subset / r.file
        t.parent.mkdir(parents=True, exist_ok=True)
        t.symlink_to(r.read_path)


# ----------------------------------------------------------------------------- job scheduler
class Job:
    def __init__(self, name, script, engine, args, dump_preds=None, group_val=False, after=(), gpus=1, flags=(),
                 u_bs=None, min_u_bs=None):
        self.name, self.script, self.engine, self.args = name, script, engine, list(map(str, args))
        self.dump_preds, self.group_val, self.after = dump_preds, group_val, tuple(after)
        self.gpus, self.flags = gpus, list(flags)
        self.u_bs, self.min_u_bs = u_bs, min_u_bs      # unlabelled batch; halved after a GPU OOM down to min_u_bs

    def halve_u_bs(self) -> bool:
        """After a CUDA OOM: halve --u_train_batch_size (a declared deviation). False if already at the minimum."""
        if not self.u_bs or not self.min_u_bs or self.u_bs // 2 < self.min_u_bs:
            return False
        self.u_bs //= 2
        if "--u_train_batch_size" in self.args:
            self.args[self.args.index("--u_train_batch_size") + 1] = str(self.u_bs)
        else:
            self.args += ["--u_train_batch_size", str(self.u_bs)]
        return True


def log_tail(path: Path, n: int = 30) -> str:
    """Last n lines of a job log (the first line, the command, is skipped)."""
    try:
        lines = Path(path).read_text(errors="replace").splitlines()[2:]
    except FileNotFoundError:
        return "(no log)"
    # tqdm writes carriage returns; keep only the last state of each line
    lines = [l.split("\r")[-1] for l in lines if l.strip()]
    return "\n".join(lines[-n:])


def run_jobs(jobs: List[Job], repo: Path, runner: Path, work: Path, n_gpus: int, poll: int = 60, dry_run: bool = False,
             retry_failed: bool = False, tail: int = 30, launch_deadline: Optional[float] = None,
             kill_deadline: Optional[float] = None, progress_every: int = 600):
    """Run jobs on the available GPUs, honouring `after` dependencies and each job's GPU count.
    A job is done when work/done/<name>.ok exists; a failed job leaves work/done/<name>.failed
    (retry_failed=True, or deleting that file, runs it again). On failure the end of its log is printed.
    launch_deadline / kill_deadline (epoch seconds): after the first no new job starts; at the second running
    jobs are stopped without a marker, so that the next session runs them again and the notebook still has
    time to package the results before Kaggle's 12-hour limit."""
    done_dir, log_dir = work / "done", work / "logs"
    done_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    if retry_failed:
        for j in jobs:
            (done_dir / f"{j.name}.failed").unlink(missing_ok=True)
    is_done = lambda n: (done_dir / f"{n}.ok").exists()
    failed = lambda n: (done_dir / f"{n}.failed").exists()
    pending = [j for j in jobs if not is_done(j.name) and not failed(j.name)]
    running = []          # (job, popen, t0, gpu_ids)
    print(f"{len(jobs)} jobs, {len(pending)} to run, {n_gpus} GPU(s)")
    if dry_run:
        for j in pending:
            print("  ", j.name, "gpus", j.gpus, "after", j.after)
        return
    last_progress = time.time()
    while pending or running:
        now = time.time()
        if kill_deadline and now > kill_deadline and running:
            for j, p, t0, g in running:
                p.terminate()
                print(time.strftime("%H:%M:%S"), f"time budget reached: stopped {j.name} (will be re-run next session)", flush=True)
            for j, p, t0, g in running:
                try:
                    p.wait(60)
                except Exception:
                    p.kill()
            running = []
            break
        if now - last_progress > progress_every and running:
            for j, p, t0, g in running:
                last = log_tail(log_dir / f"{j.name}.log", 1).replace("\n", " ")[-100:]
                print(time.strftime("%H:%M:%S"), f"  {j.name} ({(now - t0) / 60:.0f} min): {last}", flush=True)
            last_progress = now
        for item in list(running):
            j, p, t0, g = item
            if p.poll() is not None:
                ok = p.returncode == 0
                (done_dir / f"{j.name}.{'ok' if ok else 'failed'}").write_text(f"{time.time() - t0:.0f}s rc={p.returncode}")
                print(time.strftime("%H:%M:%S"), ("done  " if ok else "FAILED"), j.name, f"{(time.time() - t0) / 60:.1f} min", flush=True)
                if not ok:
                    print(f"----- last lines of logs/{j.name}.log (rc={p.returncode}) -----")
                    txt = log_tail(log_dir / f"{j.name}.log", tail)
                    print(txt)
                    full = (log_dir / f"{j.name}.log").read_text(errors="replace")
                    if "CUDA out of memory" in full or "OutOfMemoryError" in full:
                        print("=> GPU out of memory")
                        if j.halve_u_bs():
                            (done_dir / f"{j.name}.failed").unlink(missing_ok=True)
                            pending.insert(0, j)
                            note = work / "summary" / "oom_fallback.json"
                            d = json.loads(note.read_text()) if note.exists() else {}
                            d[j.name] = j.u_bs
                            note.parent.mkdir(parents=True, exist_ok=True)
                            note.write_text(json.dumps(d, indent=1))
                            print(f"=> retrying {j.name} with u_train_batch_size={j.u_bs} (recorded in summary/oom_fallback.json)")
                    elif p.returncode == -9:
                        print("=> killed by the system (SIGKILL): usually host RAM exhausted")
                    print("-" * 60, flush=True)
                running.remove(item)
        for j in [j for j in pending if any(failed(a) for a in j.after)]:
            print("skip (dependency failed):", j.name)
            pending.remove(j)
        busy = {x for _, _, _, g in running for x in g}
        free = [x for x in range(n_gpus) if x not in busy]
        if launch_deadline and time.time() > launch_deadline:
            if pending and not running:
                print(time.strftime("%H:%M:%S"), "time budget: not starting", [j.name for j in pending])
                break
            time.sleep(poll)
            continue
        for j in [j for j in pending if all(is_done(a) for a in j.after)]:
            need = min(j.gpus, n_gpus)
            if len(free) < need:
                continue
            g, free = free[:need], free[need:]
            pending.remove(j)
            cmd = [sys.executable, str(runner), "--repo", str(repo), "--script", j.script, "--engine", j.engine] + j.flags
            if j.dump_preds:
                cmd += ["--dump_preds", str(j.dump_preds)]
            if j.group_val:
                cmd += ["--group_val"]
            cmd += ["--"] + j.args
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
            env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, g)) if os.environ.get("CUDA_VISIBLE_DEVICES", "x") != "" else ""
            log = open(log_dir / f"{j.name}.log", "w")
            log.write(" ".join(cmd) + "\n\n")
            log.flush()
            running.append((j, subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), time.time(), g))
            print(time.strftime("%H:%M:%S"), f"start  {j.name} on GPU {g}", flush=True)
        if not running and pending and not any(all(is_done(a) for a in j.after) for j in pending):
            print("remaining jobs are blocked:", [j.name for j in pending])
            break
        time.sleep(poll)


def memory_probe(repo: Path, ae_name: str, batch_sizes: List[int], device_ids: List[int]) -> pd.DataFrame:
    """Peak GPU memory of one training step (forward + backward, fp32, 256x256) of an SSR-ALC
    autoencoder for several per-GPU batch sizes. Used to choose a configuration that fits."""
    import torch
    sys.path.insert(0, str(repo))
    from engine.models.autoencoder import ConvAutoencoder, DeepConvAutoencoder, DeepConvAutoencoderV1
    cls = dict(convAE=ConvAutoencoder, deepConvAE=DeepConvAutoencoder, deepConvAEV1=DeepConvAutoencoderV1)[ae_name]
    rows = []
    dev = torch.device(f"cuda:{device_ids[0]}")
    for b in batch_sizes:
        m = cls().to(dev)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        try:
            x = torch.rand(b, 3, 256, 256, device=dev)
            lat, rec = m(x)
            ((rec - x) ** 2).mean().backward()
            peak = torch.cuda.max_memory_allocated(dev) / 2 ** 30
            rows.append(dict(per_gpu_batch=b, peak_GiB=round(peak, 2), fits=True))
        except torch.cuda.OutOfMemoryError:
            rows.append(dict(per_gpu_batch=b, peak_GiB=None, fits=False))
        del m
        torch.cuda.empty_cache()
    total = torch.cuda.get_device_properties(dev).total_memory / 2 ** 30
    df = pd.DataFrame(rows)
    df["gpu_GiB"] = round(total, 1)
    return df


# ----------------------------------------------------------------------------- results
def engine_test_rows(ckpt_dir: Path) -> pd.DataFrame:
    """All `<fold>_test.csv` rows written by the SSR-ALC engines below ckpt_dir."""
    rows = []
    for f in Path(ckpt_dir).rglob("*_test.csv"):
        d = pd.read_csv(f)
        if len(d):
            d["file"] = str(f)
            rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def pred_metrics(pred_csv: Path) -> dict:
    d = pd.read_csv(pred_csv)
    return K.classification_metrics(d.y.values, d[[c for c in d.columns if c.startswith("prob_")]].values, d.y.nunique())


def subset_contrast(preds: pd.DataFrame, flag: str, group_col: str = "dup_group", n_boot: int = 2000, by_class=None) -> pd.DataFrame:
    """Macro-F1 and accuracy on flagged vs unflagged test images, with a group-bootstrap CI of the gap."""
    rows = []
    sets = [("all", preds)] + ([(c, preds[preds.label == c]) for c in by_class] if by_class else [])
    for name, d in sets:
        a, b = d[d[flag]], d[~d[flag]]
        if len(a) < 5 or len(b) < 5:
            continue
        acc = lambda y, p: float(np.mean(y == p))
        stat = K.macro_f1 if name == "all" else acc
        g = K.group_bootstrap_diff(a.y, a.pred, a[group_col], b.y, b.pred, b[group_col], stat=stat, n_boot=n_boot)
        rows.append(dict(subset=name, metric="macro_f1" if name == "all" else "accuracy", n_flagged=len(a), n_other=len(b),
                         flagged=stat(a.y.values, a.pred.values), other=stat(b.y.values, b.pred.values),
                         diff=g[0], ci_lo=g[1], ci_hi=g[2]))
    return pd.DataFrame(rows)
