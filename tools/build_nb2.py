"""Build notebook 2: ssr_alc_leakage_reevaluation.ipynb"""
import nbformat as nbf
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Re-evaluating a published method under leakage control: SSR-ALC (BSPC 2026)

**Paper.** Einlou, Yaghoobian & Wahid (2026). *SSR-ALC: Semi-supervised representation learning for anatomical
landmark classification of endoscopy images.* Biomedical Signal Processing and Control 123, 110672.
doi:10.1016/j.bspc.2026.110672 · official code: github.com/mokarrameh/SSR_ALC (MIT), pinned to commit `e49ca38`.

**Why this paper.** It is a recent peer-reviewed method with complete public code and published split files,
and it uses both datasets: HyperKvasir (6 landmarks + 25,700 unlabelled images) and a Kvasir-v2 transfer
experiment (Table 13) whose autoencoder is initialised from the HyperKvasir model.

**Three result sets.**
1. *Reported* — the numbers printed in the paper (README Table 9; Table 13 must be copied from the PDF, Section 1).
2. *Re-run, original data* — the authors' code, splits and data, unchanged (reproduction).
3. *Re-run, leakage-controlled* — same code and hyper-parameters; folds drawn by duplicate group, and images
   that are near-duplicates of evaluation images removed from the training pools.

In addition, the per-image predictions of the reproduction are split into images *with* and *without* a
near-duplicate in the training data; this measures the effect of leakage without any extra training.

| Stage | What | Cost on T4 (estimate) |
|---|---|---|
| A | Audit of the SSR-ALC data (labelled, unlabelled, Kvasir-v2) | ~40 min |
| B1 | Exp. 5, convAE (5-class HyperKvasir), original, 5 folds — reproduces 97.04 ± 1.29 | 5 × 2–4 h (both GPUs) |
| B2 | Exp. 5, leakage-controlled, 5 folds (worth running only if Stage A finds contamination) | 5 × 2–4 h (both GPUs) |
| C0 | Exp. 4, convAE, original split, fold 2 — the HyperKvasir pre-training used by Table 13 | ~2 h (both GPUs) |
| C1 | Kvasir-v2 transfer (Table 13), original, 10 folds | 10 × ~1 h (two in parallel) |
| C2 | Kvasir-v2 transfer, leakage-controlled pre-training and grouped folds | ~2 h + 10 × ~1 h |

Recommended order with a weekly GPU quota: A → C0 → C1 (strongest expected leakage) → B1 → B2 / C2.

Times are rough: measure the first epoch in `logs/<job>.log` and update the plan. Everything is resumable
(finished jobs leave `done/<job>.ok`): for a second session, attach the output of the previous version of this
notebook as an input (Add Input → Your Work) and run again; finished jobs and the audit are reused. With GPU T4 ×2,
two jobs run in parallel.

**Deviations from the paper, all forced or declared:** the 56 GastroLab Ileum images are not public, so the main
Exp. 4 (65 Ileum) cannot be reproduced; we reproduce Exp. 5 (Ileum removed, fully public data) and use Exp. 4 on the
original 9-Ileum split only as the pre-training for Table 13. `num_workers` is raised from 1 to 4 (speed only). The Exp. 5 engine wraps its loaders in `itertools.cycle`,
which keeps every augmented batch of an epoch in host memory (~20 GB) and was killed by the operating system on
Kaggle; `ssr_run.py` replaces it by a cycle that re-iterates the loader (same steps and test images; only the
few replayed training batches of the shorter loader get fresh augmentation). PyTorch's expandable memory
segments are enabled to avoid the GPU-memory fragmentation that stopped Exp. 4; if a job still runs out of GPU
memory, it is re-run once with half the unlabelled batch, recorded in `summary/oom_fallback.json`.
GPU memory forces either splitting each batch over two GPUs or a smaller unlabelled batch (Section 5 decides and
records which). A BatchNorm1d guard avoids a crash the original code would hit when a training loader ends with a
single image (only that batch is affected).
""")

md("## 1. Configuration")
code(r"""
import os, sys, json, time, subprocess, shutil
from pathlib import Path

SMOKE = os.environ.get("SSR_SMOKE", "0") == "1"
T_START = time.time()        # session start, for the time budget of the training cell
WORK = Path(os.environ.get("SSR_WORK", "/kaggle/working/ssr_leak"))
SRC = WORK / "src"
for sub in ["src", "audit", "splits_clean", "preds", "ckpt", "logs", "done", "configs", "summary", "cache"]:
    (WORK / sub).mkdir(parents=True, exist_ok=True)

# Resume across Kaggle sessions: every "Save & Run All" starts with an empty /kaggle/working. To continue, add the
# output of the previous version of THIS notebook as an input (Add Input -> Your Work -> this notebook). Its
# ssr_leak folder (finished-job markers, checkpoints, predictions, audit) is copied back, finished jobs are skipped
# and the Stage A audit is reused. Jobs that failed earlier are run again.
RESUME_FROM = os.environ.get("SSR_RESUME", "")   # optional explicit path to a previous ssr_leak folder
RESUMED = False
def _find_previous():
    if RESUME_FROM and (Path(RESUME_FROM) / "done").exists():
        return Path(RESUME_FROM)
    root = Path("/kaggle/input")
    if not root.exists():
        return None
    hits = [d.parent for d in root.rglob("done") if d.is_dir() and d.parent.name == "ssr_leak" and any(d.glob("*.ok"))]
    return max(hits, key=lambda d: len(list((d / "done").glob("*.ok")))) if hits else None
PREV = None if SMOKE else _find_previous()
if PREV is not None and not any((WORK / "done").glob("*.ok")):
    for sub in ["done", "ckpt", "preds", "audit", "summary", "splits_clean", "logs", "configs"]:
        if (PREV / sub).exists():
            shutil.copytree(PREV / sub, WORK / sub, dirs_exist_ok=True)
    for f in (WORK / "done").glob("*.failed"):
        f.unlink()
    RESUMED = (WORK / "audit" / "groups.csv").exists()
    print("resumed from", PREV, "| finished jobs:", sorted(p.stem for p in (WORK / "done").glob("*.ok")))
else:
    print("fresh start (no previous output attached)" if PREV is None else "working folder already has results")

SSR_REPO = "https://github.com/mokarrameh/SSR_ALC.git"
SSR_COMMIT = "e49ca38dda3d6289037a7804f2db3efd5ff3e536"
REPO = WORK / "SSR_ALC"

# data (auto-discovered under /kaggle/input when these do not exist)
HK_LABELED = os.environ.get("SSR_HK_LABELED", "/kaggle/input/the-hyper-kvasir-dataset/labeled-images")
HK_UNLABELED = os.environ.get("SSR_HK_UNLABELED", "/kaggle/input/the-hyper-kvasir-dataset/unlabeled-images")
KVASIR_V2 = os.environ.get("SSR_KV2", "/kaggle/input/kvasir-v2-a-gastrointestinal-tract-dataset")
DEDUP_CSV = os.environ.get("SSR_DEDUP", "")     # optional: frozen groups of the paper, for a cross-check

STAGES = dict(A=True, B1=True, B2=False, C0=True, C1=True, C2=False)
AE = "convAE"                                    # 512-d model, the paper's headline configuration
HK_FOLDS = [0, 1, 2, 3, 4]
KV_FOLDS = list(range(10))
PRETRAIN_FOLD = 2                                # Table 13 uses the best Exp. 4 fold of convAE (fold_2)
NUM_WORKERS = 4

# reported values (macro-F1 %, mean ± SD over folds); fill Table 13 from the PDF
PAPER = {"exp5_convAE_macro_f1": (97.04, 1.29), "exp5_deepConvAE_macro_f1": (98.87, 0.59),
         "exp5_deepConvAEV1_macro_f1": (99.19, 0.32),
         "table13_convAE_accuracy": None, "table13_convAE_macro_f1": None}

EXTRA = []                                       # extra CLI overrides for every job (smoke test only)
if SMOKE:
    HK_FOLDS, KV_FOLDS = [0], [0]
    STAGES = dict(A=True, B1=True, B2=True, C0=True, C1=True, C2=True)
    NUM_WORKERS = 0
    EXTRA = ["--epochs", "1", "--l_batch_size", "2", "--u_train_batch_size", "2", "--u_val_batch_size", "2",
             "--u_test_batch_size", "2", "--device", "cpu"]
print("SMOKE =", SMOKE, "| WORK =", WORK, "| stages:", STAGES)
""")

md("## 2. Code: the official repository (pinned) and our helpers")
code(r"""
if not (REPO / ".git").exists():
    if SMOKE and Path(os.environ.get("SSR_LOCAL_REPO", "")).exists():
        shutil.copytree(os.environ["SSR_LOCAL_REPO"], REPO, symlinks=True)
    else:
        subprocess.run(["git", "clone", "-q", SSR_REPO, str(REPO)], check=True)
subprocess.run(["git", "-C", str(REPO), "checkout", "-q", SSR_COMMIT], check=True)
print("SSR-ALC at", subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
need = [m for m in ["imblearn", "torchmetrics", "colorama", "tensorboard"] if __import__("importlib").util.find_spec(m) is None]
if need:
    pip_names = {"imblearn": "imbalanced-learn"}
    subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + [pip_names.get(m, m) for m in need], check=True)
print("installed:", need or "nothing needed")
""")
code("%%writefile {SRC}/kvleak.py\n" + (SRC / "kvleak.py").read_text())
code("%%writefile {SRC}/ssr_tools.py\n" + (SRC / "ssr_tools.py").read_text())
code("%%writefile {SRC}/ssr_run.py\n" + (SRC / "ssr_run.py").read_text())
code(r"""
sys.path.insert(0, str(SRC))
import importlib, numpy as np, pandas as pd, torch
import kvleak as K, ssr_tools as S
importlib.reload(K); importlib.reload(S)
ENV = K.environment_report(); ENV["ssr_commit"] = SSR_COMMIT
K.save_json(ENV, WORK / "environment.json")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_GPUS = max(1, torch.cuda.device_count())
RUNNER = SRC / "ssr_run.py"
print(json.dumps(ENV, indent=1))
""")

md(r"""
## 3. Data layout expected by the SSR-ALC scripts
Built with the authors' `scripts/prepare_data.py` (symlinks, only the images listed in their split files).
The unlabelled subset (25,700 images) must be available: attach a Kaggle dataset that contains HyperKvasir
`unlabeled-images`. If none is found, Section 3 stops with instructions.
""")
code(r"""
SPL = REPO / "splits"
SPLITS = dict(hk_original=SPL / "hyperkvasir_5fold_original.csv", hk_no_ileum=SPL / "hyperkvasir_5fold_no_ileum.csv",
              kvasir=SPL / "kvasir_v2_10fold.csv")
UNLAB_CSV = SPL / "hyperkvasir_unlabeled_subset.csv"
DATASET, KVDATA = WORK / "dataset", WORK / "dataset" / "kvasir"

if SMOKE:
    import smoke_ssr
    SPLITS, UNLAB_CSV = smoke_ssr.make(WORK, DATASET, KVDATA)
else:
    HK_LABELED = K.find_path([HK_LABELED], must_contain="labeled-images")
    HK_UNLABELED = K.find_path([HK_UNLABELED], must_contain="unlabeled-images")
    KVASIR_V2 = K.find_path([KVASIR_V2], must_contain="kvasir-v2-a-gastrointestinal-tract-dataset") or \
                K.find_path([KVASIR_V2], must_contain="kvasir-dataset-v2")
    print("HK labeled  :", HK_LABELED); print("HK unlabeled:", HK_UNLABELED); print("Kvasir-v2   :", KVASIR_V2)
    if not HK_UNLABELED:
        raise SystemExit("HyperKvasir unlabeled-images not found under /kaggle/input. Attach a dataset with the "
                         "unlabeled images (official source: datasets.simula.no/hyper-kvasir, "
                         "'hyper-kvasir-unlabeled-images.zip') and set HK_UNLABELED.")
    if not (DATASET / "unlabeled").exists():
        subprocess.run([sys.executable, str(REPO / "scripts" / "prepare_data.py"),
                        "--hyperkvasir_labeled", HK_LABELED, "--hyperkvasir_unlabeled", HK_UNLABELED,
                        "--kvasir", KVASIR_V2, "--out", str(DATASET), "--kvasir_out", str(KVDATA), "--mode", "symlink"],
                       check=True, cwd=REPO)
for d in [DATASET / "labeled", DATASET / "unlabeled", KVDATA / "labeled"]:
    print(d, sum(1 for _ in d.rglob("*") if _.is_file() or _.is_symlink()), "files")
""")

md(r"""
## 4. Stage A — audit of the data used by SSR-ALC
Same detector as the paper (central-crop pHash + DINOv2 cosine, connected components), applied jointly to the
HyperKvasir landmarks, the unlabelled subset and Kvasir-v2. Outputs:
- `audit/hk_split_leakage_<split>.csv`: per test fold, % of test images with a near-duplicate in the labelled
  training folds and in the unlabelled train/val/test subsets;
- `audit/kvasir_contamination.csv`: Kvasir-v2 images with a near-duplicate among the images seen by the
  HyperKvasir pre-training of Table 13.
""")
code(r"""
T = S.image_table(DATASET, KVDATA, SPLITS, UNLAB_CSV)
print(T.source.value_counts().to_string())
if (STAGES["A"] and not RESUMED) or not (WORK / "audit" / "groups.csv").exists():
    cache = K.build_cache(T.read_path.tolist(), 256, WORK / "cache" / "ssr_images_256.npy")
    t0 = time.time()
    bits = K.phash_bits(cache, T.gid.values)
    emb = K.dinov2_embeddings(cache, T.gid.values, DEVICE, pretrained=not SMOKE)
    rule = dict(K.AUDIT_RULE, cos_low=-1.0, cos_high=2.0) if SMOKE else K.AUDIT_RULE
    r, c, h, s = K.find_edges(bits, emb, device=DEVICE, rule=rule)["edges"]
    T["dup_group"] = K.connected_groups(len(T), r, c)
    T[["source", "file", "label", "subset", "dup_group"]].to_csv(WORK / "audit" / "groups.csv", index=False)
    np.savez_compressed(WORK / "audit" / "edges.npz", r=r, c=c, h=h, s=s)
    print(f"{len(r)} edges, {T.dup_group.nunique()} groups, {time.time() - t0:.0f}s")
    del cache, bits, emb       # the 256-px cache (~7 GB for 37.8k images) is only needed for the audit
    for f in (WORK / "cache").glob("ssr_images_256.*"):
        f.unlink()
else:
    T["dup_group"] = pd.read_csv(WORK / "audit" / "groups.csv").dup_group.values

# cross-check against the paper's frozen groups (labelled HyperKvasir and Kvasir-v2 images only)
DEDUP_CSV = K.find_path([DEDUP_CSV], must_contain="dedup_groups.csv", is_file=True) if not SMOKE else None
if DEDUP_CSV:
    F = pd.read_csv(DEDUP_CSV); F["file"] = F.path.map(lambda p: Path(p).name)
    F["source"] = F.dataset.map({"hyperkvasir": "hk_labeled", "kvasir_v2": "kvasir_v2"})
    m = T.merge(F[["source", "file", "dup_group"]].rename(columns={"dup_group": "frozen"}), on=["source", "file"])
    cmp = K.compare_partitions(m.frozen.values, m.dup_group.values); cmp["n_common"] = len(m)
    K.save_json(cmp, WORK / "audit" / "groups_vs_frozen.json"); print("vs frozen groups:", cmp)

LEAK = {}
for name in ["hk_no_ileum", "hk_original"]:
    LEAK[name] = S.labeled_split_leak(T, SPLITS[name])
    LEAK[name].to_csv(WORK / "audit" / f"hk_split_leakage_{name}.csv", index=False)
    print(f"\n{name}:\n", LEAK[name].round(2).to_string(index=False))

KV = S.kvasir_contamination(T, SPLITS["hk_original"], PRETRAIN_FOLD, SPLITS["kvasir"])
KV.to_csv(WORK / "audit" / "kvasir_contamination.csv", index=False)
kv_split_leak = [100 * K.leak_rate(KV[KV.fold == k].dup_group, KV[KV.fold != k].dup_group) for k in sorted(KV.fold.unique())]
print("\nKvasir-v2 10-fold split, % test images with a near-duplicate in the other folds:", np.round(kv_split_leak, 2))
print("\nKvasir-v2 images with a near-duplicate seen by the HyperKvasir pre-training (Table 13):")
print(KV.groupby("label")[["dup_in_hk_labeled_pretrain", "dup_in_hk_unlabeled_pretrain", "contaminated"]].mean().mul(100).round(1).to_string())
print("all classes:", round(100 * KV.contaminated.mean(), 1), "%")
""")

md(r"""
### Leakage-controlled resources
- **B2:** 5-class HyperKvasir split re-drawn by duplicate group (validation also by group, via `--group_val`);
  unlabelled subset without any image that shares a group with a labelled landmark image.
- **C2:** HyperKvasir pre-training data without any image (labelled or unlabelled) that shares a group with a
  Kvasir-v2 image; Kvasir-v2 10-fold split re-drawn by duplicate group.
""")
code(r"""
hk_groups = set(T[T.source == "hk_labeled"].dup_group)
kv_groups = set(T[T.source == "kvasir_v2"].dup_group)
UN = T[T.source == "hk_unlabeled"]
CLEAN = {}
# B2
CLEAN["b2_split"] = WORK / "splits_clean" / "hk_no_ileum_grouped.csv"
S.grouped_split_csv(T, "hk_labeled", 5, CLEAN["b2_split"], exclude=("ileum",))
un_b2 = UN[~UN.dup_group.isin(hk_groups)]
S.link_dataset(DATASET, WORK / "dataset_b2", un_b2)
# C2
CLEAN["c2_pretrain_split"] = WORK / "splits_clean" / "hk_original_minus_kvasir.csv"
c2 = S.filtered_original_split(T, SPLITS["hk_original"], kv_groups, CLEAN["c2_pretrain_split"])
un_c2 = UN[~UN.dup_group.isin(kv_groups)]
S.link_dataset(DATASET, WORK / "dataset_c2", un_c2, labeled_keep=set(c2["file-name"]))
CLEAN["c2_kvasir_split"] = WORK / "splits_clean" / "kvasir_v2_10fold_grouped.csv"
S.grouped_split_csv(T, "kvasir_v2", 10, CLEAN["c2_kvasir_split"])
removed = dict(b2_unlabeled_removed=int(len(UN) - len(un_b2)), c2_unlabeled_removed=int(len(UN) - len(un_c2)),
               c2_labeled_removed=int(len(pd.read_csv(SPLITS["hk_original"], sep=";")) - len(c2)))
K.save_json(removed, WORK / "audit" / "clean_removed.json"); print(removed)
""")

md(r"""
## 5. GPU memory plan
The authors trained on one A100 (80 GB). One training step of Exp. 5 keeps 128 unlabelled + 16 labelled
256 × 256 images in the autograd graph (~150 MB per image in fp32), which does not fit a 15 GB T4. The cell below
measures the peak memory and picks, in this order: (1) the original batch split over two GPUs with
`nn.DataParallel` (same batch, BatchNorm statistics per half-batch); (2) a smaller unlabelled batch (declared
deviation). The chosen plan is saved to `summary/memory_plan.json` and must be reported with the results.
""")
code(r"""
import math
PLAN = {"exp5": dict(u_bs=128, l_bs=16), "exp4": dict(u_bs=256, l_bs=32), "kvasir": dict(l_bs=32)}
if DEVICE.type == "cuda":
    n_dp = 2 if N_GPUS >= 2 else 1
    gpu_gib = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    for exp in ["exp5", "exp4"]:
        u0, l0 = PLAN[exp]["u_bs"], PLAN[exp]["l_bs"]
        for u in [u0, u0 // 2, u0 // 4]:
            per_gpu = math.ceil((u + l0) / n_dp)
            pr = S.memory_probe(REPO, AE, [per_gpu], [0]).iloc[0]
            ok = bool(pr.fits) and pr.peak_GiB + 2.0 < 0.95 * gpu_gib
            print(f"{exp}: u_bs={u}, per-GPU images={per_gpu}, peak={pr.peak_GiB} GiB of {gpu_gib:.1f} -> {'fits' if ok else 'too large'}")
            if ok:
                PLAN[exp].update(u_bs_used=u, n_gpus=n_dp, data_parallel=n_dp > 1, deviation=u != u0)
                break
        else:
            raise SystemExit(f"{exp} does not fit even with u_bs={u0 // 4}; use a larger GPU.")
    PLAN["kvasir"].update(n_gpus=1, data_parallel=False, deviation=False)
else:
    for exp in ["exp5", "exp4"]:
        PLAN[exp].update(u_bs_used=PLAN[exp]["u_bs"], n_gpus=1, data_parallel=False, deviation=False)
    PLAN["kvasir"].update(n_gpus=1, data_parallel=False, deviation=False)
K.save_json(PLAN, WORK / "summary" / "memory_plan.json")
print(json.dumps(PLAN, indent=1))
""")

md(r"""
### GPU preflight
One full training step of Exp. 5 and Exp. 4 (two autoencoder forwards, classifier, backward, optimiser step) is
run in a **separate process** through `ssr_run.py`, with the same hooks and GPUs as the real jobs. It fails in
seconds if the plan does not fit or a hook is broken, and prints the traceback here instead of in a log file.
Before that, the notebook kernel releases its own cached GPU memory (Stage A and the probe ran in it).
""")
code(r"""
import gc
gc.collect()
if DEVICE.type == "cuda":
    for d in range(N_GPUS):
        with torch.cuda.device(d):
            torch.cuda.empty_cache()
        free, tot = torch.cuda.mem_get_info(d)
        print(f"GPU {d}: {free / 2**30:.1f} of {tot / 2**30:.1f} GiB free (kernel holds {torch.cuda.memory_reserved(d) / 2**30:.2f} GiB)")

(SRC / "gpu_preflight.py").write_text('''
import sys, time, torch
from engine.models.autoencoder import ConvAutoencoder, DeepConvAutoencoder, DeepConvAutoencoderV1
from engine.models.classifier import Classifier512, Classifier1024, Classifier2048
ae_name, u_bs, l_bs, n_cls = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
AEc, CLc, d = dict(convAE=(ConvAutoencoder, Classifier512, 512), deepConvAE=(DeepConvAutoencoder, Classifier1024, 1024),
                   deepConvAEV1=(DeepConvAutoencoderV1, Classifier2048, 2048))[ae_name]
dev = torch.device("cuda")
AE, clf = AEc().to(dev), CLc(d, n_cls, dropout_rate=0.4).to(dev)
opt = torch.optim.Adam(list(AE.parameters()) + list(clf.parameters()), lr=1e-4)
mse, ce = torch.nn.MSELoss(), torch.nn.CrossEntropyLoss()
for g in range(torch.cuda.device_count()):
    torch.cuda.reset_peak_memory_stats(g)
t0 = time.time()
for step in range(2):
    xa = torch.rand(u_bs, 3, 256, 256, device=dev)
    xb, yb = torch.rand(l_bs, 3, 256, 256, device=dev), torch.randint(0, n_cls, (l_bs,), device=dev)
    opt.zero_grad()
    _, ra = AE(xa)
    eb, rb = AE(xb)
    loss = 10 * ce(clf(eb), yb) + 10 * mse(rb, xb) + mse(ra, xa)
    loss.backward()
    opt.step()
torch.cuda.synchronize()
peaks = [round(torch.cuda.max_memory_allocated(g) / 2**30, 2) for g in range(torch.cuda.device_count())]
print(f"PREFLIGHT OK {ae_name} u_bs={u_bs} l_bs={l_bs}: peak GiB per GPU {peaks}, {(time.time() - t0) / 2:.2f} s/step")
''')

def preflight(exp, n_cls):
    p = PLAN[exp]
    cmd = [sys.executable, str(RUNNER), "--repo", str(REPO), "--script", str(SRC / "gpu_preflight.py"), "--engine",
           "engine.engine_exp_5"] + (["--data_parallel"] if p.get("data_parallel") else []) + \
          ["--", AE, str(p["u_bs_used"]), str(p["l_bs"]), str(n_cls)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, range(p["n_gpus"]))),
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    print(r.stdout.strip()[-2000:])
    if r.returncode != 0:
        msg = f"PREFLIGHT FAILED {exp} (rc={r.returncode})\n{r.stdout[-3000:]}\n{r.stderr[-6000:]}"
        print(msg)
        (WORK / "logs" / f"preflight_{exp}.log").write_text(msg)
        return False
    return True

PREFLIGHT_OK = True
if DEVICE.type == "cuda":
    PREFLIGHT_OK = preflight("exp5", 5) & preflight("exp4", 6)
print("preflight:", "OK" if PREFLIGHT_OK else "FAILED -> training is skipped; send logs/preflight_*.log")
""")

md(r"""
## 6. Training jobs (Stages B and C)
Each job calls one unmodified SSR-ALC script through `ssr_run.py`, which only (i) writes per-image test
predictions and (ii) for leakage-controlled jobs, draws the validation set by group. Logs: `logs/<job>.log`.
""")
code(r"""
def yaml_with_pretrained(src_yaml, out_yaml, ae_ckpt):
    import yaml
    cfg = yaml.safe_load(open(src_yaml))
    cfg["train"]["pretrained_ae"] = {AE: str(ae_ckpt)}
    yaml.safe_dump(cfg, open(out_yaml, "w"))
    return out_yaml

def ae_ckpt(job):     # best-validation AE weights written by exp4_train.py --save_models
    hits = sorted((WORK / "ckpt" / job).rglob(f"AE_*_{PRETRAIN_FOLD}fold.pth"))
    return hits[0] if hits else WORK / "ckpt" / job / "MISSING.pth"

common = ["--aes", AE, "--num_workers", NUM_WORKERS] + EXTRA
def plan_args(exp):
    p = PLAN[exp]
    extra = ["--u_train_batch_size", p["u_bs_used"]] if p.get("deviation") else []
    flags = (["--data_parallel"] if p.get("data_parallel") else []) + (["--small_display"] if SMOKE else [])
    return extra, flags, p["n_gpus"]
x5, f5, g5 = plan_args("exp5")
x4, f4, g4 = plan_args("exp4")
# after a GPU out-of-memory the unlabelled batch is halved once (declared deviation, summary/oom_fallback.json)
ub5 = dict(u_bs=PLAN["exp5"]["u_bs_used"], min_u_bs=PLAN["exp5"]["u_bs_used"] // 2)
ub4 = dict(u_bs=PLAN["exp4"]["u_bs_used"], min_u_bs=PLAN["exp4"]["u_bs_used"] // 2)
fk = ["--small_display"] if SMOKE else []
jobs = []
if STAGES["B1"]:
    for k in HK_FOLDS:
        jobs.append(S.Job(f"B1_exp5_f{k}", "exp5_train.py", "engine.engine_exp_5",
            ["--config", "configs/exp5_default.yaml", "--data_path", DATASET, "--split_csv", SPLITS["hk_no_ileum"],
             "--folds", k, "--checkpoints_dir", WORK / "ckpt" / f"B1_exp5_f{k}"] + common + x5,
            dump_preds=WORK / "preds" / f"B1_exp5_f{k}.csv", gpus=g5, flags=f5, **ub5))
if STAGES["B2"]:
    for k in HK_FOLDS:
        jobs.append(S.Job(f"B2_exp5_f{k}", "exp5_train.py", "engine.engine_exp_5",
            ["--config", "configs/exp5_default.yaml", "--data_path", WORK / "dataset_b2", "--split_csv", CLEAN["b2_split"],
             "--folds", k, "--checkpoints_dir", WORK / "ckpt" / f"B2_exp5_f{k}"] + common + x5,
            dump_preds=WORK / "preds" / f"B2_exp5_f{k}.csv", group_val=True, gpus=g5, flags=f5, **ub5))
if STAGES["C0"]:
    jobs.append(S.Job("C0_exp4_pretrain", "exp4_train.py", "engine.engine_exp_4",
        ["--config", "configs/exp4_default.yaml", "--data_path", DATASET, "--split_csv", SPLITS["hk_original"],
         "--extra_img_n", 0, "--folds", PRETRAIN_FOLD, "--save_models", "--checkpoints_dir", WORK / "ckpt" / "C0_exp4_pretrain"] + common + x4,
        dump_preds=WORK / "preds" / "C0_exp4_pretrain.csv", gpus=g4, flags=f4, **ub4))
if STAGES["C2"]:
    jobs.append(S.Job("C2_exp4_pretrain_clean", "exp4_train.py", "engine.engine_exp_4",
        ["--config", "configs/exp4_default.yaml", "--data_path", WORK / "dataset_c2", "--split_csv", CLEAN["c2_pretrain_split"],
         "--extra_img_n", 0, "--folds", PRETRAIN_FOLD, "--save_models", "--checkpoints_dir", WORK / "ckpt" / "C2_exp4_pretrain_clean"] + common + x4,
        dump_preds=WORK / "preds" / "C2_exp4_pretrain_clean.csv", gpus=g4, flags=f4, **ub4))
kv_common = common
def kv_jobs(tag, pre_job, split_csv, group_val):
    out = []
    for k in KV_FOLDS:
        cfg = WORK / "configs" / f"kvasir_{tag}.yaml"
        out.append(S.Job(f"{tag}_kvasir_f{k}", "train_kvasir.py", "engine.engine_kvasir_no_un",
            ["--config", cfg, "--data_path", KVDATA, "--split_csv", split_csv, "--folds", k,
             "--checkpoints_dir", WORK / "ckpt" / f"{tag}_kvasir_f{k}"] + kv_common,
            dump_preds=WORK / "preds" / f"{tag}_kvasir_f{k}.csv", group_val=group_val, after=[pre_job], flags=fk))
    return out
if STAGES["C1"]:
    jobs += kv_jobs("C1", "C0_exp4_pretrain", SPLITS["kvasir"], False)
if STAGES["C2"]:
    jobs += kv_jobs("C2", "C2_exp4_pretrain_clean", CLEAN["c2_kvasir_split"], True)
print("\n".join(j.name for j in jobs))
""")
code(r"""
# Kvasir YAMLs need the pre-trained AE path, which exists only after C0 / C2 finished: the scheduler is run in
# two passes so the YAML is written in between.
def write_kvasir_yamls():
    if (WORK / "done" / "C0_exp4_pretrain.ok").exists():
        yaml_with_pretrained(REPO / "configs" / "kvasir.yaml", WORK / "configs" / "kvasir_C1.yaml", ae_ckpt("C0_exp4_pretrain"))
    if (WORK / "done" / "C2_exp4_pretrain_clean.ok").exists():
        yaml_with_pretrained(REPO / "configs" / "kvasir.yaml", WORK / "configs" / "kvasir_C2.yaml", ae_ckpt("C2_exp4_pretrain_clean"))

RETRY_FAILED = True      # re-run jobs that failed in an earlier session (their .failed marker is removed)
# Kaggle stops a session after 12 h. No job is started after LAUNCH_BY hours and running jobs are stopped at
# STOP_AT hours (they re-run in the next session), leaving time to package the results.
LAUNCH_BY, STOP_AT = 9.0, 11.0
dl = dict(launch_deadline=T_START + LAUNCH_BY * 3600, kill_deadline=T_START + STOP_AT * 3600) if not SMOKE else {}
if PREFLIGHT_OK:
    # pass 1: the pre-training jobs (C0 / C2), so that the Kvasir-v2 jobs can start as early as possible
    pre = [j for j in jobs if j.name.startswith(("C0_", "C2_exp4"))]
    S.run_jobs(pre, REPO, RUNNER, WORK, N_GPUS, poll=5 if SMOKE else 30, retry_failed=RETRY_FAILED, **dl)
    write_kvasir_yamls()
    # pass 2: Kvasir-v2 transfer (one GPU each, two in parallel) before the long HyperKvasir runs
    order = sorted(jobs, key=lambda j: (0 if "_kvasir_" in j.name else 1))
    S.run_jobs(order, REPO, RUNNER, WORK, N_GPUS, poll=5 if SMOKE else 30, retry_failed=False, **dl)
else:
    print("training skipped: GPU preflight failed")
print("failed:", [p.stem for p in (WORK / "done").glob("*.failed")] or "none")
if (WORK / "summary" / "oom_fallback.json").exists():
    print("jobs re-run with a halved unlabelled batch after GPU OOM (report as deviation):",
          (WORK / "summary" / "oom_fallback.json").read_text())
""")

md("## 7. Results")
code(r"""
def fold_table(prefix, n):
    rows = []
    for k in n:
        f = WORK / "preds" / f"{prefix}_f{k}.csv"
        if not f.exists():
            continue
        m = S.pred_metrics(f)
        eng = S.engine_test_rows(WORK / "ckpt" / f"{prefix}_f{k}")
        rows.append(dict(fold=k, macro_f1_exact=100 * m["macro_f1"], accuracy_exact=100 * m["accuracy"],
                         balanced_acc_exact=100 * m["balanced_accuracy"], n_test=m["n"],
                         engine_test_f1=100 * float(eng.test_f1.iloc[-1]) if len(eng) else np.nan,
                         engine_test_acc=100 * float(eng.test_acc.iloc[-1]) if len(eng) else np.nan))
    return pd.DataFrame(rows)

def describe(df, col):
    v = df[col].dropna().values
    return f"{v.mean():.2f} ± {v.std(ddof=0):.2f} (SD, ddof=0) | ± {v.std(ddof=1) if len(v) > 1 else float('nan'):.2f} (ddof=1), n={len(v)}"

SUMMARY = {}
for tag, prefix, folds in [("B1 Exp5 original", "B1_exp5", HK_FOLDS), ("B2 Exp5 leakage-controlled", "B2_exp5", HK_FOLDS),
                           ("C1 Kvasir original", "C1_kvasir", KV_FOLDS), ("C2 Kvasir leakage-controlled", "C2_kvasir", KV_FOLDS)]:
    d = fold_table(prefix, folds)
    if not len(d):
        continue
    d.to_csv(WORK / "summary" / f"{prefix}_folds.csv", index=False)
    SUMMARY[tag] = {c: describe(d, c) for c in ["macro_f1_exact", "engine_test_f1", "accuracy_exact", "engine_test_acc"]}
    print(f"\n{tag}\n", d.round(2).to_string(index=False))
    for c, v in SUMMARY[tag].items():
        print(f"  {c:16s} {v}")
print("\nReported in the paper:", PAPER)
K.save_json(SUMMARY, WORK / "summary" / "summary.json")
""")
md(r"""
**Notes on the engine's test metric.** (1) The Kvasir engine (`engine_kvasir_no_un.py`) computes F1 with
`average="micro"`, which equals accuracy; Table 13 "F1" should therefore be compared with `accuracy_exact`, and
`macro_f1_exact` is reported in addition. (2) The HyperKvasir engines iterate `max(len(unlabelled loader), len(labelled loader))`
batches in `test_step` and cycle the shorter labelled loader, so some labelled test images are counted twice in the
engine's own test metric. `*_exact` columns are computed from the per-image predictions (each test image once) and
are the values to compare; the engine values are reported for transparency.
""")
code(r"""
# Effect of leakage without retraining: images with vs without a near-duplicate in the training data
g = T.set_index(["source", "file"]).dup_group
un_train = set(T[(T.source == "hk_unlabeled") & (T.subset == "train")].dup_group)
CONTRAST = []
pb = pd.concat([pd.read_csv(f).assign(fold=int(f.stem.split("_f")[-1])) for f in sorted((WORK / "preds").glob("B1_exp5_f*.csv"))]) \
     if list((WORK / "preds").glob("B1_exp5_f*.csv")) else pd.DataFrame()
if len(pb):
    pb["file"] = pb.path.map(lambda p: Path(p).name)
    hk_lab = T[T.source == "hk_labeled"]
    hmap = dict(zip(zip(hk_lab.file, hk_lab.label), hk_lab.dup_group))
    pb["dup_group"] = [hmap.get((f, c)) for f, c in zip(pb.file, pb.label)]
    pb["dup_in_unlabeled_train"] = pb.dup_group.isin(un_train)
    c = S.subset_contrast(pb, "dup_in_unlabeled_train", n_boot=200 if SMOKE else 2000, by_class=sorted(pb.label.unique()))
    c.insert(0, "experiment", "B1 Exp5: labelled test image has a near-duplicate in the unlabelled training pool")
    CONTRAST.append(c)
pk = pd.concat([pd.read_csv(f) for f in sorted((WORK / "preds").glob("C1_kvasir_f*.csv"))]) \
     if list((WORK / "preds").glob("C1_kvasir_f*.csv")) else pd.DataFrame()
if len(pk):
    pk["file"] = pk.path.map(lambda p: Path(p).name)
    key = list(zip(KV.file, KV.label))
    gmap, cmap = dict(zip(key, KV.dup_group)), dict(zip(key, KV.contaminated))
    pk["dup_group"] = [gmap.get((f, c)) for f, c in zip(pk.file, pk.label)]
    pk["contaminated"] = [bool(cmap.get((f, c), False)) for f, c in zip(pk.file, pk.label)]
    c = S.subset_contrast(pk, "contaminated", n_boot=200 if SMOKE else 2000,
                          by_class=[x for x in ["normal-cecum", "normal-pylorus", "normal-z-line", "esophagitis"] if x in set(pk.label)])
    c.insert(0, "experiment", "C1 Kvasir transfer: test image has a near-duplicate seen in HyperKvasir pre-training")
    CONTRAST.append(c)
CONTRAST = pd.concat(CONTRAST) if CONTRAST else pd.DataFrame()
CONTRAST.to_csv(WORK / "summary" / "with_vs_without_near_duplicate.csv", index=False)
print(CONTRAST.round(4).to_string(index=False) if len(CONTRAST) else "no predictions yet")
""")
code(r"""
# Original vs leakage-controlled re-runs (fold level; the folds are different images, so no McNemar)
from scipy import stats
for a, b in [("B1_exp5", "B2_exp5"), ("C1_kvasir", "C2_kvasir")]:
    fa, fb = WORK / "summary" / f"{a}_folds.csv", WORK / "summary" / f"{b}_folds.csv"
    if fa.exists() and fb.exists():
        A, B = pd.read_csv(fa), pd.read_csv(fb)
        t = stats.ttest_ind(A.macro_f1_exact, B.macro_f1_exact, equal_var=False) if min(len(A), len(B)) > 1 else None
        print(f"{a} vs {b}: {A.macro_f1_exact.mean():.2f} vs {B.macro_f1_exact.mean():.2f} macro-F1 (%),",
              f"Welch t p = {t.pvalue:.3f}" if t is not None else "(need >1 fold each)")
""")
code(r"""
pack = WORK / "ssr_results"
if pack.exists():
    shutil.rmtree(pack)
for sub in ["audit", "summary", "preds", "logs", "splits_clean", "done", "configs"]:
    if (WORK / sub).exists():
        shutil.copytree(WORK / sub, pack / sub, ignore=shutil.ignore_patterns("*.npz"))
for f in (WORK / "ckpt").rglob("*.csv"):
    t = pack / "engine_csv" / f.relative_to(WORK / "ckpt")
    t.parent.mkdir(parents=True, exist_ok=True); shutil.copy(f, t)
shutil.copy(WORK / "environment.json", pack / "environment.json")
shutil.make_archive(str(WORK.parent / "ssr_results"), "zip", pack)
print("->", WORK.parent / "ssr_results.zip", f"{(WORK.parent / 'ssr_results.zip').stat().st_size / 2**20:.1f} MB")

# Kaggle saves everything under /kaggle/working as the version's output. The rebuilt data folders hold ~38k
# symlinks into /kaggle/input and the repo clone is re-downloaded anyway, so they are removed; checkpoints,
# logs and the zip stay. Set to False in an interactive session if you want to keep training afterwards.
CLEAN_WORKING = not SMOKE
if CLEAN_WORKING:
    for d in [WORK / "dataset", WORK / "dataset_b2", WORK / "dataset_c2", REPO, WORK / "cache", pack]:
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
    print("kept in /kaggle/working:", sorted(p.name for p in WORK.iterdir()))
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "02_ssr_alc_reevaluation.ipynb"
nbf.write(nb, out)
print("wrote", out)
