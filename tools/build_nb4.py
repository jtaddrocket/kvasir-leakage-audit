"""Build notebook 4: ramamurthy_leakage_reevaluation.ipynb"""
import nbformat as nbf
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Re-evaluating a published HyperKvasir result under leakage control: Ramamurthy et al. (2022)

**Paper.** K. Ramamurthy, T. T. George, Y. Shah, P. Sasidhar, *A Novel Multi-Feature Fusion Method for
Classification of Gastrointestinal Diseases Using Endoscopy Images*, Diagnostics 12 (2022) 2316,
doi:10.3390/diagnostics12102316. Reported on the 23 HyperKvasir classes: accuracy 97.99 %, F1 97 %,
precision 97 %, recall 98 %. No code is available.

**What the paper states.** Offline augmentation (horizontal flip, width/height shift 0.3, rotation 45°) produced
23,000 images; the training set had 15,264 images (954 batches of 16); EfficientNet-B0 and the custom branch
(Effimix) were trained for 50 epochs each and the combined model for 100 epochs (Adam, lr 1e-3 / 1e-4,
weight decay 1e-4). The train/test split is not described.

**Question.** Is the reported result reachable without copies of the same original image on both sides of the
split? Three protocols, identical in model, recipe, augmentation and training-set size (about 15,300 images):

| Protocol | Split | Test images |
|---|---|---|
| **A** augment, then split | 1,000 images per class (originals + augmented copies) split at random | augmented pool; copies of training originals can be in test |
| **B** split, then augment | originals split (stratified, image level); training part augmented to 667 per class | originals only |
| **C** split by duplicate group, then augment | as B, near-duplicate groups kept on one side | originals only |

6 stratified folds; repetition r: test = fold r, validation = fold r+1, training = the other four (r = 0..4).

**Runs.** EfficientNet-B0 (50 epochs) × A/B/C × 5 repetitions = 15 runs (main result).
Combined model (EfficientNet-B0 + Effimix, as in the paper) for A and C, repetition 0 only (checks whether the
re-implementation reaches the reported level under protocol A).

**Pre-specified analysis (fixed before running).** Primary endpoint: test macro-F1 of EfficientNet-B0, protocol A
vs B and A vs C, paired by repetition (mean difference, 95 % t-interval). Secondary: accuracy, balanced accuracy;
protocol A test images whose source image is / is not in training; combined model A vs C.
Whatever the outcome, all numbers are reported.

**Inputs (Add Input):**
1. **HyperKvasir** — `kelkalot/the-hyper-kvasir-dataset` (only `labeled-images` is used).
2. **`dedup_groups.csv`** — your frozen audit file, in any of your Kaggle datasets (the one used for the other
   notebooks). If it is not attached, the notebook recomputes the groups on HyperKvasir with the same rule
   (needs Internet for DINOv2; about 5 minutes).
3. *From the second session on:* the **output of this notebook's previous version** (Add Input → Your Work),
   so finished runs are reused and interrupted runs continue from their last epoch.

**Settings:** Accelerator **GPU T4 ×2**, Internet **on** (ImageNet weights of EfficientNet-B0). Expected time
about 8–10 h; no new run starts after 9 h and running jobs are stopped at 11 h (they continue in the next session).
""")

md("## 1. Configuration")
code(r"""
import os, sys, json, time, shutil, subprocess
from pathlib import Path

T_START = time.time()
SMOKE = os.environ.get("RAMA_SMOKE", "0") == "1"          # tiny synthetic CPU test of the code
WORK = Path(os.environ.get("RAMA_WORK", "/kaggle/working/rama_work"))
SRC = WORK / "src"
CACHE_DIR = Path(os.environ.get("RAMA_CACHE", "/tmp/rama_cache"))   # image cache kept out of the output
for d in (WORK, SRC, WORK / "splits", WORK / "runs", WORK / "logs", WORK / "summary", CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)

RUN_COMBINED = True        # combined EfficientNet-B0 + Effimix model for protocols A and C (repetition 0)
N_REPS = 5                 # repetitions (test folds) per protocol for EfficientNet-B0
LAUNCH_BY, STOP_AT = 9.0, 11.0   # hours: no new run after LAUNCH_BY, running runs stopped at STOP_AT

def find_dir(name, root="/kaggle/input"):
    hits = [p for p in Path(root).rglob(name) if p.is_dir()] if Path(root).exists() else []
    return min(hits, key=lambda p: len(str(p))) if hits else None

def find_file(name, root="/kaggle/input"):
    hits = list(Path(root).rglob(name)) if Path(root).exists() else []
    return min(hits, key=lambda p: len(str(p))) if hits else None

if SMOKE:
    HK_DIR, DEDUP_CSV = WORK / "smoke_hk", WORK / "smoke_dedup.csv"
else:
    HK_DIR = find_dir("labeled-images")
    DEDUP_CSV = find_file("dedup_groups.csv")
    assert HK_DIR is not None, "HyperKvasir 'labeled-images' not found: add kelkalot/the-hyper-kvasir-dataset as input"

# resume: copy the previous session's work folder (attached as input) if this one is empty
PREV = None
if not SMOKE and Path("/kaggle/input").exists():
    cands = [p.parent for p in Path("/kaggle/input").rglob("runs") if p.parent.name == "rama_work"]
    if cands:
        PREV = max(cands, key=lambda d: len(list(d.glob("runs/*/result.json"))) + len(list(d.glob("runs/*/last.pt"))))
if PREV is not None and not any(WORK.glob("runs/*/result.json")):
    for sub in ("runs", "splits", "logs", "summary"):
        if (PREV / sub).exists():
            shutil.copytree(PREV / sub, WORK / sub, dirs_exist_ok=True)
    print("resumed from", PREV, "| finished runs:", len(list(WORK.glob("runs/*/result.json"))),
          "| interrupted runs:", len(list(WORK.glob("runs/*/last.pt"))))
else:
    print("fresh start" if PREV is None else "work folder already has results")
print("SMOKE =", SMOKE, "| HyperKvasir:", HK_DIR, "| dedup_groups.csv:", DEDUP_CSV)
""")

md("## 2. Code")
for name in ("rama.py", "rama_worker.py", "kvleak.py"):
    code("%%writefile {SRC}/" + name + "\n" + (SRC / name).read_text())

code(r"""
sys.path.insert(0, str(SRC))
import importlib, numpy as np, pandas as pd, torch
import rama as R
importlib.reload(R)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_GPUS = torch.cuda.device_count()
env = dict(python=sys.version.split()[0], torch=torch.__version__, gpus=[torch.cuda.get_device_name(i) for i in range(N_GPUS)],
           numpy=np.__version__, pandas=pd.__version__)
import sklearn; env["sklearn"] = sklearn.__version__
print(json.dumps(env, indent=1)); (WORK / "summary" / "environment.json").write_text(json.dumps(env, indent=1))

RECIPE_OVERRIDE = {}
if SMOKE:   # tiny settings for the CPU test only
    R.PER_CLASS = 30
    RECIPE_OVERRIDE = dict(img_size=64, num_workers=0, effnet=dict(epochs=1, lr=1e-3, wd=1e-4),
                           effimix=dict(epochs=1, lr=1e-4, wd=1e-4), combined=dict(epochs=1, lr=1e-4, wd=1e-4))
""")

md("""## 3. Data
Index of the labelled HyperKvasir images (23 classes), a 256 px image cache and the near-duplicate groups.""")
code(r"""
if SMOKE:   # synthetic stand-in: 23 classes, a few near-identical copies per class
    from PIL import Image
    rng = np.random.default_rng(0); rows = []
    sizes = [14] * 20 + [6, 4, 3]
    for c, n in enumerate(sizes):
        d = HK_DIR / f"group{c % 3}" / f"class-{c:02d}"; d.mkdir(parents=True, exist_ok=True)
        base = rng.integers(0, 255, (8, 8, 3))
        for i in range(n):
            arr = np.kron(base + (i % 3) * 8 + rng.integers(0, 6, base.shape), np.ones((40, 40, 1))).clip(0, 255).astype(np.uint8)
            p = d / f"c{c:02d}_{i:03d}.jpg"; Image.fromarray(arr).save(p)
            rows.append(dict(path=str(p), dataset="hyperkvasir", label=f"class-{c:02d}", label8=None, dup_group=c * 100 + i // 3))
    pd.DataFrame(rows).to_csv(DEDUP_CSV, index=False)

meta = R.index_hyperkvasir(str(HK_DIR))
classes = sorted(meta.label.unique())
meta["y"] = meta.label.map({c: i for i, c in enumerate(classes)})
meta["gid"] = np.arange(len(meta))
cache_file = CACHE_DIR / "hk256.npy"
cache = R.build_cache(meta.path.tolist(), 256, cache_file)
if DEDUP_CSV is not None and Path(DEDUP_CSV).exists():
    meta = R.attach_groups(meta, str(DEDUP_CSV)); GROUP_SOURCE = f"frozen file {DEDUP_CSV}"
else:
    meta["dup_group"] = R.audit_groups(cache, DEVICE); GROUP_SOURCE = "recomputed on HyperKvasir (same rule)"
(WORK / "splits" / "classes.json").write_text(json.dumps(classes))
meta.drop(columns="path").to_csv(WORK / "splits" / "images.csv", index=False)
print(len(meta), "images,", len(classes), "classes | groups:", GROUP_SOURCE)
print("images in multi-image duplicate groups: %.1f %%" % (100 * meta.dup_group.duplicated(keep=False).mean()))
print(meta.label.value_counts().to_string())
""")

md("""## 4. Pool (protocol A) and splits
The augmented pool and every split are written to `splits/` before training (the same files are used in
every session).""")
code(r"""
POOL_SEED, FOLD_SEED = 0, 42
pool_csv = WORK / "splits" / "pool_A.csv"
if pool_csv.exists():
    pool = pd.read_csv(pool_csv)
else:
    pool = R.balance(meta, R.PER_CLASS, POOL_SEED); pool.to_csv(pool_csv, index=False)
print(f"protocol A pool: {len(pool)} images ({int((pool.aug > 0).sum())} augmented copies of "
      f"{pool[pool.aug > 0].gid.nunique()} originals; {int((pool.aug == 0).sum())} originals)")

folds = {"A": R.fold_assignment("A", meta, pool, FOLD_SEED),
         "B": R.fold_assignment("B", meta, None, FOLD_SEED),
         "C": R.fold_assignment("C", meta, None, FOLD_SEED)}
reports = []
for prot in ("A", "B", "C"):
    for r in range(N_REPS):
        f = WORK / "splits" / f"{prot}_r{r}.csv"
        if not f.exists():
            R.make_split(prot, r, meta, pool, folds[prot], seed=FOLD_SEED).to_csv(f, index=False)
        d = pd.read_csv(f)
        reports.append(dict(protocol=prot, rep=r, **R.split_report(d)))
split_rep = pd.DataFrame(reports)
split_rep.to_csv(WORK / "summary" / "split_leakage.csv", index=False)
print(split_rep.groupby("protocol").mean(numeric_only=True).drop(columns="rep").round(1).to_string())
""")

code(r"""
# example: one original whose augmented copies fall in training and test under protocol A (figure for the paper)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = pd.read_csv(WORK / "splits" / "A_r0.csv")
both = d.groupby("gid").role.agg(lambda s: {"train", "test"} <= set(s))
ex = both[both].index[:3]
if len(ex):
    fig, axes = plt.subplots(len(ex), 4, figsize=(10, 2.6 * len(ex)), squeeze=False)
    for i, g in enumerate(ex):
        rows = d[d.gid == g].sort_values("role", ascending=False).head(4)
        for j in range(4):
            ax = axes[i, j]; ax.axis("off")
            if j < len(rows):
                rw = rows.iloc[j]
                ax.imshow(R.augmented_image(cache, int(rw.gid), int(rw.aug)))
                ax.set_title(f"{rw.role} (copy {int(rw.aug)})", fontsize=9)
        axes[i, 0].text(-0.05, 0.5, meta.label[g], transform=axes[i, 0].transAxes, rotation=90, va="center", ha="right", fontsize=9)
    fig.suptitle("Protocol A: copies of one original image in training and test", fontsize=10)
    fig.tight_layout(); fig.savefig(WORK / "summary" / "fig_protocol_A_copies.png", dpi=150); plt.close(fig)
    print("saved summary/fig_protocol_A_copies.png")
""")

md("""## 5. Training
Each run is a subprocess on one GPU (two in parallel). A checkpoint is saved after every epoch.""")
code(r"""
def job(prot, model, r, after=(), init=None):
    j = dict(name=f"{prot}_{model}_r{r}", protocol=prot, model=model, rep=r, seed=2022 + r,
             split_csv=str(WORK / "splits" / f"{prot}_r{r}.csv"), classes_json=str(WORK / "splits" / "classes.json"),
             cache_file=str(cache_file), after=list(after))
    if init: j["init"] = init
    return j

jobs = []
if RUN_COMBINED:   # first, so the combined runs can start early
    for prot in ("A", "C"):
        jobs += [job(prot, "effnet", 0), job(prot, "effimix", 0)]
        jobs.append(job(prot, "combined", 0, after=[f"{prot}_effnet_r0", f"{prot}_effimix_r0"],
                        init=dict(effnet=str(WORK / "runs" / f"{prot}_effnet_r0" / "best.pt"),
                                  effimix=str(WORK / "runs" / f"{prot}_effimix_r0" / "best.pt"))))
names = {j["name"] for j in jobs}
for r in range(N_REPS):
    for prot in ("A", "B", "C"):
        if f"{prot}_effnet_r{r}" not in names:
            jobs.append(job(prot, "effnet", r))
print(len(jobs), "runs:", [j["name"] for j in jobs])

env_extra = {"RAMA_RECIPE": json.dumps(RECIPE_OVERRIDE)} if RECIPE_OVERRIDE else {}
if SMOKE: env_extra["RAMA_PRETRAINED"] = "0"
budget = {} if SMOKE else dict(launch_deadline=T_START + LAUNCH_BY * 3600, kill_deadline=T_START + STOP_AT * 3600)
R.run_jobs(jobs, WORK, SRC / "rama_worker.py", max(1, N_GPUS), poll=3 if SMOKE else 30, env_extra=env_extra, **budget)
print("finished runs:", len(list(WORK.glob("runs/*/result.json"))), "of", len(jobs))
""")

md("## 6. Results")
code(r"""
res = R.collect(WORK)
res.to_csv(WORK / "summary" / "runs.csv", index=False)
if len(res):
    tab = R.summary_table(res)
    print(tab.to_string(index=False)); tab.to_csv(WORK / "summary" / "table_protocols.csv", index=False)
    print(f"\nReported in the paper: accuracy {R.PAPER['accuracy']} %, F1 {R.PAPER['f1']} % (23 classes)")
    diffs = pd.concat([R.protocol_differences(res, "effnet", m).assign(metric=m)
                       for m in ("test_macro_f1", "test_accuracy", "test_balanced_accuracy")], ignore_index=True)
    print("\nEfficientNet-B0, paired by repetition:\n", diffs.to_string(index=False))
    diffs.to_csv(WORK / "summary" / "protocol_differences.csv", index=False)
    sv = R.seen_vs_unseen(WORK)
    if len(sv):
        svs = sv.groupby(["split_by", "in_train"])[["n", "accuracy", "macro_f1"]].mean().round(2)
        print("\nProtocol A test images whose source image / duplicate group is in training:\n", svs.to_string())
        sv.to_csv(WORK / "summary" / "protocol_A_seen_vs_unseen.csv", index=False)
    comb = res[res.model.isin(["combined", "effimix"]) | ((res.model == "effnet") & (res.rep == 0))]
    if len(comb):
        print("\nRepetition 0, all models:\n", comb[["name", "test_macro_f1", "test_accuracy", "test_balanced_accuracy", "train_min"]]
              .round(2).to_string(index=False))
    print("\n", split_rep.groupby("protocol")[["test_source_in_train_pct", "test_group_in_train_pct", "test_augmented_pct"]].mean().round(1))
""")

md("## 7. Package the results")
code(r"""
pack = WORK.parent / "rama_results"
if pack.exists(): shutil.rmtree(pack)
pack.mkdir()
for sub in ("summary", "splits", "logs"):
    if (WORK / sub).exists(): shutil.copytree(WORK / sub, pack / sub)
for f in WORK.glob("runs/*"):
    if f.is_dir():
        (pack / "runs" / f.name).mkdir(parents=True, exist_ok=True)
        for x in f.iterdir():
            if x.suffix in (".csv", ".json"): shutil.copy(x, pack / "runs" / f.name / x.name)
z = shutil.make_archive(str(WORK.parent / "rama_results"), "zip", pack)
shutil.rmtree(pack)
print("->", z, f"{Path(z).stat().st_size / 1e6:.1f} MB | weights and checkpoints stay in {WORK / 'runs'} for the next session")
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "04_ramamurthy_reevaluation.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
