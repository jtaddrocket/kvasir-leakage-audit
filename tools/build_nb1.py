"""Build notebook 1: kvasir_leakage_experiments.ipynb"""
import nbformat as nbf
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Near-duplicate leakage in Kvasir-v2 and HyperKvasir — experiments for the paper

This notebook produces every number that is still missing in the manuscript
*"Same image, two labels: auditing near-duplicate leakage, cross-dataset overlap and label inconsistency
in the Kvasir-v2 and HyperKvasir endoscopy benchmarks"*.

| Section | Output | Paper item |
|---|---|---|
| 3 | `repeated_kvasir_filenames.csv` | §3.1, file name found in two class folders |
| 4 | `audit/duplication_summary.json` | Tables 1–3 (recomputed from the frozen groups as a check) |
| 6 | `audit/recomputed_vs_frozen.json`, `audit/edges.npz` | §3.2, the audit re-run from scratch |
| 7 | `review/pairs_to_review.csv`, `review/pairs_*.png` | §3.2.4 precision check (to be labelled by hand) |
| 8–9 | `runs/<protocol>__<model>__f<k>/` | Table 6 (random vs grouped; HK8-leaky vs strict) |
| 10 | `summary/*.csv`, `summary/table6.md` | Table 6, §4.3.2 |

**Inputs to attach (Add data):**
1. Kvasir-v2 — `plhalvorsen/kvasir-v2-a-gastrointestinal-tract-dataset`
2. HyperKvasir — `kelkalot/the-hyper-kvasir-dataset` (only `labeled-images` is used here)
3. Your dataset containing `dedup_groups.csv` and, if available, the frozen split files
   `kv2_random_fold*.csv`, `kv2_grouped_fold*.csv`, `hk23_random_fold*.csv`, `hk23_grouped_fold*.csv`
   (e.g. the `data/` folder of this repository uploaded as a Kaggle dataset). The frozen split files make the folds identical to those behind
   Table 5; without them the folds are regenerated and may differ, because `StratifiedGroupKFold`
   changed between scikit-learn versions.

**Settings:** GPU T4 ×2 (two workers run in parallel; one GPU also works), Internet **on**
(ImageNet and DINOv2 weights). Everything is resumable: finished runs are skipped when you re-run.

**Protocol fixed before running (do not tune on test results):** one training recipe for all models and
protocols (Section 1, `RECIPE`), checkpoint selected by validation macro-F1, seed 42, 5 folds.
""")

md("## 1. Configuration")
code(r"""
import os, sys, json, time, subprocess, shutil
from pathlib import Path

SMOKE = os.environ.get("KVLEAK_SMOKE", "0") == "1"   # tiny synthetic run to test the code (CPU)

WORK = Path(os.environ.get("KVLEAK_WORK", "/kaggle/working/kvleak"))
SRC = WORK / "src"
for sub in ["src", "audit", "review", "splits", "runs", "logs", "summary", "cache"]:
    (WORK / sub).mkdir(parents=True, exist_ok=True)

# ---- data locations (auto-discovered under /kaggle/input when the defaults do not exist) ----
KVASIR_V2_ROOT = os.environ.get("KVLEAK_KV2", "/kaggle/input/kvasir-v2-a-gastrointestinal-tract-dataset")
HK_LABELED_ROOT = os.environ.get("KVLEAK_HK", "/kaggle/input/the-hyper-kvasir-dataset/labeled-images")
DEDUP_CSV = os.environ.get("KVLEAK_DEDUP", "")        # path to dedup_groups.csv
FROZEN_SPLIT_DIR = os.environ.get("KVLEAK_SPLITS", "")  # folder with <protocol>_fold<k>.csv

# ---- what to run ----
RECOMPUTE_AUDIT = True          # re-run the audit from scratch and compare with the frozen groups (~15 min)
EXPORT_REVIEW = True            # export pairs for the manual precision check (needs RECOMPUTE_AUDIT)
MODELS = ["resnet50", "efficientnet_b0", "convnext_tiny", "dinov2_s14_lora"]
PROTOCOLS = ["kv2_random", "kv2_grouped", "hk23_random", "hk23_grouped"]
FOLDS = [0, 1, 2, 3, 4]
FOLD_PRIORITY = True            # run fold 0 of every (protocol, model) first, then fold 1, ...
SEED = 42

RECIPE = dict(img_size=224, epochs=30, batch_size=64, warmup_epochs=1, amp=True,
              scale=(0.6, 1.0), ratio=(3 / 4, 4 / 3), rotation=20.0, hflip=0.5, vflip=0.5,
              brightness=0.15, contrast=0.15, label_smoothing=0.0, grad_clip=1.0, num_workers=2)

if SMOKE:
    MODELS = ["resnet50", "dinov2_s14_lora"]
    FOLDS = [0]
    RECIPE.update(epochs=1, batch_size=8, num_workers=0, amp=False)
print("SMOKE =", SMOKE, "| WORK =", WORK)
""")

md("## 2. Library code\nAll logic lives in `kvleak.py` (audit, splits, models, training, statistics). The notebook only drives it.")
code("%%writefile {SRC}/kvleak.py\n" + (SRC / "kvleak.py").read_text())
code("%%writefile {SRC}/kvleak_worker.py\n" + (SRC / "kvleak_worker.py").read_text())
code(r"""
sys.path.insert(0, str(SRC))
import importlib, numpy as np, pandas as pd, torch
import kvleak as K
importlib.reload(K)
ENV = K.environment_report()
K.save_json(ENV, WORK / "environment.json")
print(json.dumps(ENV, indent=1))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_GPUS = max(1, torch.cuda.device_count())
""")

md("## 3. Index the datasets\nAlso lists every Kvasir-v2 file name that occurs in more than one class folder (manuscript §3.1).")
code(r"""
if SMOKE:
    import smoke_data                       # synthetic data generator, written by the smoke test only
    KVASIR_V2_ROOT, HK_LABELED_ROOT = smoke_data.make(WORK / "smoke_data")
KVASIR_V2_ROOT = K.find_path([KVASIR_V2_ROOT], must_contain="kvasir-dataset-v2") or K.find_path(
    [KVASIR_V2_ROOT], must_contain="kvasir-v2-a-gastrointestinal-tract-dataset")
HK_LABELED_ROOT = K.find_path([HK_LABELED_ROOT], must_contain="labeled-images")
assert KVASIR_V2_ROOT and HK_LABELED_ROOT, "Attach the Kvasir-v2 and HyperKvasir datasets (see the top of the notebook)."
print("Kvasir-v2  :", KVASIR_V2_ROOT)
print("HyperKvasir:", HK_LABELED_ROOT)

kv, repeated = K.index_kvasir_v2(KVASIR_V2_ROOT)
hk = K.index_hyperkvasir(HK_LABELED_ROOT)
print(f"Kvasir-v2: {len(kv)} unique images | HyperKvasir: {len(hk)} images, {hk.label.nunique()} classes")
print(kv.label.value_counts().sort_index().to_string())
repeated.to_csv(WORK / "repeated_kvasir_filenames.csv", index=False)
print("\nFile names found in more than one Kvasir-v2 folder:")
print(repeated[["stem", "label", "path"]].to_string(index=False) if len(repeated) else "  none")
""")

md("## 4. Frozen duplicate groups and Tables 1–3\nThe groups behind the manuscript are read from `dedup_groups.csv`; the statistics are recomputed here as a check.")
code(r"""
if SMOKE and not DEDUP_CSV:
    DEDUP_CSV = ""                                   # the smoke test builds its own groups in Section 6
DEDUP_CSV = K.find_path([DEDUP_CSV], must_contain="dedup_groups.csv", is_file=True)
ALL = pd.concat([kv, hk], ignore_index=True)
ALL["gid"] = np.arange(len(ALL))
if DEDUP_CSV:
    print("Frozen groups:", DEDUP_CSV)
    ALL = K.attach_frozen_groups(ALL, DEDUP_CSV)
    SUMMARY = K.duplication_summary(ALL)
    K.save_json(SUMMARY, WORK / "audit" / "duplication_summary.json")
    PAPER = dict(images_kv2=7999, images_hk=10662, groups_all=13560, kv2_multi_groups=45, kv2_images_in_multi=91,
                 hk_multi_groups=201, hk_images_in_multi=1814, largest_group=214, groups_both=3442,
                 kv2_with_hk_partner=3464, one_to_one_pairs=3415, hk8=7473, hk8_overlap=3382, hk8_strict=4091,
                 groups_conflicting_label8=91)
    chk = pd.DataFrame([(k, PAPER[k], SUMMARY[k], PAPER[k] == SUMMARY[k]) for k in PAPER],
                       columns=["quantity", "manuscript", "recomputed", "match"])
    print(chk.to_string(index=False))
    print("Random-split leakage (%):", {k: SUMMARY[k] for k in SUMMARY if k.startswith("leak")})
else:
    print("No frozen group file found -> groups will come from the audit in Section 6.")
""")

md("## 5. Image cache (256 × 256, uint8)\nImages are decoded once; training and the audit read from this memmap.")
code(r"""
CACHE_FILE = WORK / "cache" / "images_256.npy"
CACHE = K.build_cache(ALL.path.tolist(), 256, CACHE_FILE)
print(CACHE.shape)
""")

md(r"""
## 6. Re-run the audit from scratch (manuscript §3.2)
Central-crop pHash + DINOv2 class-token cosine; duplicate if (h ≤ 10 and s ≥ 0.90) or s ≥ 0.97;
connected components. The result is compared with the frozen groups (adjusted Rand index).
Rejected pairs just outside the thresholds are kept for the precision check.
""")
code(r"""
if RECOMPUTE_AUDIT or not DEDUP_CSV:
    t0 = time.time()
    idx = ALL.gid.values
    bits = K.phash_bits(CACHE, idx, crop=K.AUDIT_RULE["center_crop"])
    emb = K.dinov2_embeddings(CACHE, idx, DEVICE, pretrained=not SMOKE)
    rule = dict(K.AUDIT_RULE, cos_low=-1.0, cos_high=2.0) if SMOKE else K.AUDIT_RULE   # smoke: random weights -> hash only
    res = K.find_edges(bits, emb, device=DEVICE, rule=rule, keep_near=dict(h_max=14, s_min=0.95, s_floor=0.85))
    r, c, h, s = res["edges"]
    groups_new = K.connected_groups(len(ALL), r, c)
    nr, nc, nh, ns = res["near"]
    np.savez_compressed(WORK / "audit" / "edges.npz", r=r, c=c, h=h, s=s, nr=nr, nc=nc, nh=nh, ns=ns)
    print(f"audit: {len(r)} edges, {len(np.unique(groups_new))} groups, {time.time() - t0:.0f}s")
    if DEDUP_CSV:
        cmp = K.compare_partitions(ALL.dup_group.values, groups_new)
        cmp["edges"] = int(len(r))
        K.save_json(cmp, WORK / "audit" / "recomputed_vs_frozen.json")
        print("recomputed vs frozen:", cmp)
    else:
        ALL["dup_group"] = groups_new
        ALL[["path", "dataset", "label", "label8", "dup_group"]].to_csv(WORK / "audit" / "dedup_groups.csv", index=False)
        SUMMARY = K.duplication_summary(ALL)
        K.save_json(SUMMARY, WORK / "audit" / "duplication_summary.json")
""")

md(r"""
## 7. Export pairs for the manual precision check (manuscript §3.2.4)
Three strata, shuffled so the reviewer cannot see which is which: **A** 150 random accepted edges,
**B** 50 pairs inside large groups (≥ 20 images, mostly bowel-preparation classes), **C** 50 rejected pairs
just outside the thresholds. Open `review/pairs_*.png`, fill the column `is_duplicate` (1 = same scene,
0 = different) in `review/pairs_to_review.csv`, and send the CSV back. No clinical knowledge is needed.
""")
code(r"""
if EXPORT_REVIEW and (RECOMPUTE_AUDIT or not DEDUP_CSV):
    E = np.load(WORK / "audit" / "edges.npz")
    pairs = K.sample_pairs_for_review((E["r"], E["c"], E["h"], E["s"]), (E["nr"], E["nc"], E["nh"], E["ns"]),
                                      groups_new, sizes=dict(A=150, B=50, C=50), seed=SEED)
    pairs["path_i"] = ALL.path.values[pairs.i]
    pairs["path_j"] = ALL.path.values[pairs.j]
    key = pairs[["pair_id", "stratum"]]
    key.to_csv(WORK / "review" / "strata_key_DO_NOT_OPEN_BEFORE_REVIEW.csv", index=False)
    pairs.drop(columns=["stratum", "hamming", "cosine"]).to_csv(WORK / "review" / "pairs_to_review.csv", index=False)
    pd.DataFrame(pairs[["pair_id", "hamming", "cosine"]]).to_csv(WORK / "review" / "pair_scores.csv", index=False)
    sheets = K.render_pair_sheets(pairs, CACHE, ALL, WORK / "review")
    print(len(pairs), "pairs;", len(sheets), "contact sheets in", WORK / "review")
""")

md(r"""
## 8. Splits and external test set
For each protocol and fold the frozen split file is used if present; otherwise the split is regenerated
with the paper's algorithm. Every grouped split is checked so that no duplicate group crosses a boundary.
`hk8_external.csv` is HyperKvasir mapped to the 8 Kvasir-v2 classes, with `strict = True` for images that
share no group with any Kvasir-v2 image (HK8-strict); HK8-leaky is the whole file.
""")
code(r"""
if not SMOKE:
    _f = K.find_path([str(Path(FROZEN_SPLIT_DIR) / "kv2_grouped_fold0.csv") if FROZEN_SPLIT_DIR else ""],
                     must_contain="kv2_grouped_fold0.csv", is_file=True)
    FROZEN_SPLIT_DIR = str(Path(_f).parent) if _f else None
else:
    FROZEN_SPLIT_DIR = None
print("Frozen split folder:", FROZEN_SPLIT_DIR or "none (regenerating)")

split_report = []
for proto in PROTOCOLS:
    classes = K.protocol_classes(ALL, proto)
    (WORK / "splits" / f"{proto}_classes.json").write_text(json.dumps(classes))
    for k in FOLDS:
        sp, origin = K.load_or_make_split(ALL, proto, k, FROZEN_SPLIT_DIR)
        rep = K.check_split(sp, K.PROTOCOLS[proto]["grouped"])
        cols = ["gid", "path", "dataset", "label", "label8", "dup_group", "y", "role"]
        sp[cols].to_csv(WORK / "splits" / f"{proto}_fold{k}.csv", index=False)
        split_report.append(dict(protocol=proto, fold=k, origin=origin, **rep["sizes"],
                                 leak_pct=100 * rep["leak_test_vs_trainval"], groups_crossing=rep["groups_crossing"]))
split_report = pd.DataFrame(split_report)
split_report.to_csv(WORK / "splits" / "split_report.csv", index=False)
print(split_report.to_string(index=False))

kv_groups = set(ALL.loc[ALL.dataset == "kvasir_v2", "dup_group"])
hk8 = ALL[(ALL.dataset == "hyperkvasir") & ALL.label8.notna()].copy()
hk8["y"] = hk8.label8.map({c: i for i, c in enumerate(K.KV8_CLASSES)}).astype(int)
hk8["strict"] = ~hk8.dup_group.isin(kv_groups)
hk8[["gid", "path", "dataset", "label", "label8", "dup_group", "y", "strict"]].to_csv(WORK / "splits" / "hk8_external.csv", index=False)
print(f"HK8-leaky {len(hk8)} images, HK8-strict {int(hk8.strict.sum())}")
""")

md(r"""
## 9. Train (parallel over GPUs, resumable)
One job per (protocol, model, fold). Models trained on Kvasir-v2 are also evaluated on HK8.
Progress is written to `logs/worker_*.log`. If the session stops, re-run this cell: finished runs are skipped.
Approximate T4 time per run: ResNet-50 10 min, EfficientNet-B0 8 min, ConvNeXt-T 18 min, DINOv2-S LoRA 14 min
(HyperKvasir runs about 1.3× longer).
""")
code(r"""
jobs = []
order = [(k, p, m) for k in FOLDS for p in PROTOCOLS for m in MODELS] if FOLD_PRIORITY else \
        [(k, p, m) for p in PROTOCOLS for m in MODELS for k in FOLDS]
for k, proto, model in order:
    j = dict(run=f"{proto}__{model}__f{k}", protocol=proto, model=model, fold=k, seed=SEED,
             split_csv=str(WORK / "splits" / f"{proto}_fold{k}.csv"),
             classes_json=str(WORK / "splits" / f"{proto}_classes.json"), cache_file=str(CACHE_FILE),
             external={"hk8": str(WORK / "splits" / "hk8_external.csv")} if proto.startswith("kv2") else {})
    jobs.append(j)
(WORK / "jobs.json").write_text(json.dumps(jobs, indent=1))
(WORK / "recipe.json").write_text(json.dumps(RECIPE))
todo = [j for j in jobs if not (WORK / "runs" / j["run"] / "result.json").exists()]
print(f"{len(jobs)} jobs, {len(todo)} to run, {N_GPUS} GPU(s)")

def alive(pid):
    try:
        os.kill(pid, 0); return True
    except OSError:
        return False

PIDS = WORK / "logs" / "workers.pid"
running = [int(x) for x in PIDS.read_text().split()] if PIDS.exists() else []
running = [p for p in running if alive(p)]
procs = []
if running:
    print("workers already running (pids", running, ") -> monitoring only, not starting new ones")
for g in range(0 if running else N_GPUS):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g) if torch.cuda.is_available() else "")
    cmd = [sys.executable, str(SRC / "kvleak_worker.py"), "--work", str(WORK), "--jobs", str(WORK / "jobs.json"),
           "--gpu", str(g), "--shard", str(g), "--n_shards", str(N_GPUS), "--pretrained", str(int(not SMOKE)),
           "--recipe_json", str(WORK / "recipe.json")]
    procs.append(subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=open(WORK / "logs" / f"worker_{g}.err", "a")))
if procs:
    PIDS.write_text(" ".join(str(p.pid) for p in procs))
pids = [p.pid for p in procs] or running

def last_line(g):
    f = WORK / "logs" / f"worker_{g}.log"
    lines = f.read_text().splitlines() if f.exists() else []
    return lines[-1] if lines else "(no output yet)"

while any(alive(p) for p in pids) and not all(p.poll() is not None for p in procs if procs):
    time.sleep(60 if not SMOKE else 5)
    done = len(list((WORK / "runs").glob("*/result.json")))
    n_err = sum(l.startswith("[error]") for g in range(N_GPUS) if (WORK / "logs" / f"worker_{g}.log").exists()
                for l in (WORK / "logs" / f"worker_{g}.log").read_text().splitlines())
    print(time.strftime("%H:%M:%S"), f"{done}/{len(jobs)} runs finished, {n_err} errors |",
          " | ".join(f"GPU{g}: {last_line(g)[-70:]}" for g in range(N_GPUS)), flush=True)
print("exit codes:", [p.returncode for p in procs])
errs = [l for g in range(N_GPUS) for l in (WORK / "logs" / f"worker_{g}.log").read_text().splitlines() if l.startswith("[error]")]
print("errors:", errs or "none")
""")

md("## 10. Results for Table 6 and §4.3.2")
code(r"""
R = K.collect_results(WORK / "runs")
R.to_csv(WORK / "summary" / "all_runs.csv", index=False)
T = K.mean_sd_table(R)
T.to_csv(WORK / "summary" / "macro_f1_mean_sd.csv", index=False)
print(T.to_string(index=False))

gaps = []
for a, b in [("kv2_random", "kv2_grouped"), ("hk23_random", "hk23_grouped")]:
    g = K.paired_protocol_gap(R, a, b)
    if len(g):
        g.insert(0, "comparison", f"{a} - {b}")
        gaps.append(g)
GAPS = pd.concat(gaps) if gaps else pd.DataFrame()
GAPS.to_csv(WORK / "summary" / "random_minus_grouped.csv", index=False)
print("\nRandom minus grouped (mean over folds, t-interval across folds):")
print(GAPS.to_string(index=False) if len(GAPS) else "  not enough runs yet")

HK = K.hk8_leaky_vs_strict(WORK / "runs", n_boot=200 if SMOKE else 2000)
HK.to_csv(WORK / "summary" / "hk8_leaky_vs_strict_per_run.csv", index=False)
if len(HK):
    HKm = HK.groupby(["protocol", "model"])[["hk8_leaky", "hk8_strict", "hk8_overlap_only", "overlap_minus_strict"]].agg(["mean", "std"])
    HKm.to_csv(WORK / "summary" / "hk8_leaky_vs_strict_mean_sd.csv")
    print("\nHK8: leaky vs strict vs overlapping images only (models trained on Kvasir-v2):")
    print(HKm.round(4).to_string())
""")
code(r"""
# Markdown version of Table 6 (mean ± SD over folds), ready to paste into the manuscript
def cell(proto, model, ev):
    s = T[(T.protocol == proto) & (T.model == model) & (T["eval"] == ev)]
    if not len(s):
        return "–"
    m, sd, n = s["mean"].iloc[0], s["std"].iloc[0], int(s["count"].iloc[0])
    return f"{m:.3f} ± {sd:.3f}" if n > 1 else f"{m:.3f}"

def hk_cell(model, col):
    if not len(HK):
        return "–"
    s = HK[(HK.protocol == "kv2_grouped") & (HK.model == model)][col]
    return f"{s.mean():.3f} ± {s.std():.3f}" if len(s) > 1 else (f"{s.mean():.3f}" if len(s) else "–")

lines = ["| Model | KV2 S-rand | KV2 S-group | HK23 S-rand | HK23 S-group | HK8-leaky | HK8-strict |",
         "|---|---|---|---|---|---|---|"]
for m in MODELS:
    lines.append(f"| {m} | {cell('kv2_random', m, 'test')} | {cell('kv2_grouped', m, 'test')} | "
                 f"{cell('hk23_random', m, 'test')} | {cell('hk23_grouped', m, 'test')} | "
                 f"{hk_cell(m, 'hk8_leaky')} | {hk_cell(m, 'hk8_strict')} |")
(WORK / "summary" / "table6.md").write_text("\n".join(lines))
print("\n".join(lines))
""")

md(r"""
## 11. Package the outputs
Send back `kvleak_results.zip` (small: no images, no weights) and, after labelling,
`review/pairs_to_review.csv`.
""")
code(r"""
pack = WORK / "kvleak_results"
if pack.exists():
    shutil.rmtree(pack)
pack.mkdir()
for sub in ["audit", "summary", "splits", "logs"]:
    if (WORK / sub).exists():
        shutil.copytree(WORK / sub, pack / sub, ignore=shutil.ignore_patterns("*.npz") if sub == "audit" else None)
for f in ["environment.json", "repeated_kvasir_filenames.csv", "jobs.json", "recipe.json"]:
    if (WORK / f).exists():
        shutil.copy(WORK / f, pack / f)
runs_out = pack / "runs"
for d in (WORK / "runs").glob("*"):
    (runs_out / d.name).mkdir(parents=True, exist_ok=True)
    for f in d.glob("*.csv"):
        shutil.copy(f, runs_out / d.name / f.name)
    if (d / "result.json").exists():
        shutil.copy(d / "result.json", runs_out / d.name / "result.json")
shutil.copytree(WORK / "review", pack / "review", ignore=shutil.ignore_patterns("*.png", "strata_key*"))
shutil.make_archive(str(WORK.parent / "kvleak_results"), "zip", pack)
print("->", WORK.parent / "kvleak_results.zip")
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "01_audit_and_protocols.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
