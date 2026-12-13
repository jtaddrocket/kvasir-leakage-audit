"""Build notebook 3: kvasir_leakage_supplement.ipynb (supplementary analyses for the JIIM manuscript)."""
import nbformat as nbf
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Kvasir-v2 / HyperKvasir leakage audit — supplementary analyses

Companion to the manuscript *"Same Image, Two Labels"* and to notebook 1 (`kvasir_leakage_experiments.ipynb`).
It adds the checks a reviewer of a dataset audit expects (cf. the brain-tumour MRI audit in JIIM, 2026):

| Section | Output (in `/kaggle/working/kvsupp`) | Use in the manuscript |
|---|---|---|
| 4 | `manifest/manifest.csv`, `exact_duplicates.csv`, `fingerprints.json` | Supplementary table: versions, checksums, byte-identical files |
| 5 | `audit/features.npz`, `audit/default_vs_frozen.json` | Audit re-run (must reproduce the frozen groups) |
| 6 | `baseline/random_pairs.csv` | Thresholds vs chance similarity |
| 7 | `sensitivity/thresholds.csv`, `..._per_class.csv` | Robustness to the three thresholds |
| 8 | `sensitivity/backbone.json`, `backbone_per_class.csv` | Robustness to the embedding network (ResNet-50) |
| 9 | `orientation/orientation_only_pairs.csv` | Duplicates hidden by rotation / flipping |
| 10–11 | `review/review_sheet_*.png`, `rater1.csv`, `rater2.csv` | Blinded two-rater precision / miss check |
| 12 | `official/leak_*.csv` | Leakage of the **official** HyperKvasir splits |
| 13 | `runs/hkoff_*`, `official/training_report.csv` | Effect of that leakage: official split vs de-duplicated training |
| 14 | `figures/fig_examples.png` | Example duplicate pairs |

**Inputs (Add data):** Kvasir-v2 (`plhalvorsen/kvasir-v2-a-gastrointestinal-tract-dataset`), HyperKvasir
(`kelkalot/the-hyper-kvasir-dataset`), and your dataset with `dedup_groups.csv` (e.g. the `data/` folder of this repository uploaded as a Kaggle dataset).
The official HyperKvasir split files are downloaded from GitHub (`simula/hyper-kvasir/official_splits`), so turn
**Internet on**; alternatively attach `2_fold_split.csv` and `5_fold_split.csv` as a dataset.

**Settings:** GPU T4 ×2, Internet on. Run time ≈ 1–1.5 h (≈ 30 min without Section 13).
Everything is resumable: features and finished runs are reused when you re-run.
""")

md("## 1. Configuration")
code(r"""
import os, sys, json, time, subprocess, shutil
from pathlib import Path

SMOKE = os.environ.get("KVLEAK_SMOKE", "0") == "1"   # tiny synthetic run to test the code (CPU)

WORK = Path(os.environ.get("KVLEAK_WORK", "/kaggle/working/kvsupp"))
SRC = WORK / "src"
for sub in ["src", "manifest", "audit", "baseline", "sensitivity", "orientation", "review", "official",
            "splits", "runs", "logs", "figures", "cache"]:
    (WORK / sub).mkdir(parents=True, exist_ok=True)

KVASIR_V2_ROOT = os.environ.get("KVLEAK_KV2", "/kaggle/input/kvasir-v2-a-gastrointestinal-tract-dataset")
HK_LABELED_ROOT = os.environ.get("KVLEAK_HK", "/kaggle/input/the-hyper-kvasir-dataset/labeled-images")
DEDUP_CSV = os.environ.get("KVLEAK_DEDUP", "")       # dedup_groups.csv (auto-searched under /kaggle/input)
REVIEW_LABEL_DIR = ""                                # folder with filled rater1.csv / rater2.csv (Section 11)

# ---- what to run ----
RUN_BACKBONE = True       # Section 8 (ResNet-50 embeddings, ~3 min)
RUN_ORIENTATION = True    # Section 9 (8 orientations of DINOv2, ~6 min)
RUN_OFFICIAL_TRAINING = True   # Section 13 (8 training runs, ~30 min on 2 GPUs)
OFFICIAL_MODELS = ["resnet50", "dinov2_s14_lora"]
SEED = 42
N_RANDOM_PAIRS = 200_000
REVIEW_SIZES = dict(A_accepted=100, B_large_group=50, C1_below_s_low=25, C2_below_s_high=25, C3_above_h=25)
# threshold sensitivity: vary one threshold at a time around the paper's rule, plus a strict and a loose rule
GRID = ([dict(h=h, s_low=0.90, s_high=0.97) for h in (6, 8, 10, 12, 14)] +
        [dict(h=10, s_low=sl, s_high=0.97) for sl in (0.85, 0.875, 0.925, 0.95)] +
        [dict(h=10, s_low=0.90, s_high=sh) for sh in (0.95, 0.96, 0.98, 0.99)] +
        [dict(h=8, s_low=0.925, s_high=0.98), dict(h=12, s_low=0.875, s_high=0.96)])
S_FLOOR = 0.85            # candidate pairs: every pair with cosine >= 0.85 (covers every rule of the grid)
RECIPE = dict(img_size=224, epochs=30, batch_size=64, warmup_epochs=1, amp=True,
              scale=(0.6, 1.0), ratio=(3 / 4, 4 / 3), rotation=20.0, hflip=0.5, vflip=0.5,
              brightness=0.15, contrast=0.15, label_smoothing=0.0, grad_clip=1.0, num_workers=2)
if SMOKE:
    N_RANDOM_PAIRS = 5000
    REVIEW_SIZES = {k: 4 for k in REVIEW_SIZES}
    RECIPE.update(epochs=1, batch_size=8, num_workers=0, amp=False)
print("SMOKE =", SMOKE, "| WORK =", WORK)
""")

md("## 2. Library code\n`kvleak.py` is the code of notebook 1 (audit rule, cache, models, training); `kvsupp.py` adds the analyses of this notebook.")
code("%%writefile {SRC}/kvleak.py\n" + (SRC / "kvleak.py").read_text())
code("%%writefile {SRC}/kvleak_worker.py\n" + (SRC / "kvleak_worker.py").read_text())
code("%%writefile {SRC}/kvsupp.py\n" + (SRC / "kvsupp.py").read_text())
code(r"""
sys.path.insert(0, str(SRC))
import importlib, numpy as np, pandas as pd, torch
import kvleak as K, kvsupp as S
importlib.reload(K); importlib.reload(S)
ENV = K.environment_report()
K.save_json(ENV, WORK / "environment.json")
print(json.dumps(ENV, indent=1))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_GPUS = max(1, torch.cuda.device_count())
""")

md("## 3. Index the datasets and attach the frozen duplicate groups")
code(r"""
if SMOKE:
    import smoke_data
    KVASIR_V2_ROOT, HK_LABELED_ROOT = smoke_data.make(WORK / "smoke_data")
KVASIR_V2_ROOT = K.find_path([KVASIR_V2_ROOT], must_contain="kvasir-dataset-v2") or K.find_path(
    [KVASIR_V2_ROOT], must_contain="kvasir-v2-a-gastrointestinal-tract-dataset")
HK_LABELED_ROOT = K.find_path([HK_LABELED_ROOT], must_contain="labeled-images")
assert KVASIR_V2_ROOT and HK_LABELED_ROOT, "Attach the Kvasir-v2 and HyperKvasir datasets."
kv, repeated = K.index_kvasir_v2(KVASIR_V2_ROOT)
hk = K.index_hyperkvasir(HK_LABELED_ROOT)
ALL = pd.concat([kv, hk], ignore_index=True)
ALL["gid"] = np.arange(len(ALL))
DEDUP_CSV = None if SMOKE else K.find_path([DEDUP_CSV], must_contain="dedup_groups.csv", is_file=True)
if DEDUP_CSV:
    ALL = K.attach_frozen_groups(ALL, DEDUP_CSV)
    FROZEN = ALL.dup_group.values.copy()
else:
    FROZEN = None
print(f"Kvasir-v2 {len(kv)} | HyperKvasir {len(hk)} | frozen groups: {DEDUP_CSV or 'none'}")
""")

md(r"""
## 4. File manifest, checksums and byte-identical duplicates
SHA-256 of every file (both copies of a file name that occurs in two Kvasir-v2 class folders are hashed),
image size, and one fingerprint per dataset (SHA-256 of the sorted list `relative path:file hash`), which
identifies the exact copy of each dataset that was analysed.
""")
code(r"""
idx_all = pd.concat([ALL[["path", "dataset", "label"]],
                     repeated[~repeated.path.isin(ALL.path)][["path", "dataset", "label"]]], ignore_index=True)
MAN = S.build_manifest(idx_all, {"kvasir_v2": KVASIR_V2_ROOT, "hyperkvasir": HK_LABELED_ROOT})
MAN.drop(columns=["path"]).to_csv(WORK / "manifest" / "manifest.csv", index=False)
FP = S.dataset_fingerprints(MAN)
FP["sources"] = {"kvasir_v2": KVASIR_V2_ROOT, "hyperkvasir": HK_LABELED_ROOT, "accessed": time.strftime("%Y-%m-%d")}
K.save_json(FP, WORK / "manifest" / "fingerprints.json")
EXACT, EXACT_SUM = S.exact_duplicates(MAN)
EXACT.drop(columns=["path"]).to_csv(WORK / "manifest" / "exact_duplicates.csv", index=False)
K.save_json(EXACT_SUM, WORK / "manifest" / "exact_duplicates_summary.json")
print(json.dumps(FP, indent=1))
print("byte-identical files:", json.dumps(EXACT_SUM))
if len(repeated):
    rep_hash = MAN[MAN.path.isin(repeated.path)][["relpath", "label", "sha256"]]
    print("repeated Kvasir-v2 file name -> identical bytes?", rep_hash.sha256.nunique() == 1)
    print(rep_hash.to_string(index=False))
""")

md(r"""
## 5. Audit features and candidate pairs
Central-crop pHash and DINOv2 embeddings exactly as in the paper. All pairs with cosine ≥ 0.85 are kept as
candidates; the paper's rule applied to them must reproduce the frozen groups.
""")
code(r"""
FEAT = WORK / "audit" / "features.npz"
CACHE_FILE = WORK / "cache" / "images_256.npy"
CACHE = K.build_cache(ALL.path.tolist(), 256, CACHE_FILE)
if FEAT.exists():
    z = np.load(FEAT); BITS, EMB = z["bits"], z["emb"]
else:
    t0 = time.time()
    BITS = K.phash_bits(CACHE, ALL.gid.values, crop=K.AUDIT_RULE["center_crop"])
    EMB = (S.pixel_embeddings(CACHE, ALL.gid.values) if SMOKE else
           K.dinov2_embeddings(CACHE, ALL.gid.values, DEVICE).numpy())
    np.savez_compressed(FEAT, bits=BITS, emb=EMB)
    print(f"features in {time.time() - t0:.0f}s")
t0 = time.time()
CAND = S.candidate_pairs(BITS, EMB, S_FLOOR, DEVICE)
print(f"{len(CAND[0]):,} candidate pairs with s >= {S_FLOOR} ({time.time() - t0:.0f}s)")
G_DEF, n_edges = S.groups_from_rule(len(ALL), CAND, S.RULE["h"], S.RULE["s_low"], S.RULE["s_high"])
cmp = dict(edges=n_edges, groups=int(len(np.unique(G_DEF))))
if FROZEN is not None:
    cmp.update(K.compare_partitions(FROZEN, G_DEF))
K.save_json(cmp, WORK / "audit" / "default_vs_frozen.json")
print("paper rule on candidates:", cmp)
GROUPS = FROZEN if FROZEN is not None else G_DEF
ALL["dup_group"] = GROUPS
""")

md(r"""
## 6. Random-pair baseline
How often do **unrelated** images satisfy the rule? 200,000 random pairs each of three kinds: any two images,
two images of the same class, and a Kvasir-v2 / HyperKvasir pair of the same class. `non_dup` rows exclude
pairs that the audit placed in the same group.
""")
code(r"""
BASE = S.random_pair_baseline(ALL, BITS, EMB, GROUPS, n=N_RANDOM_PAIRS, seed=SEED)
BASE.to_csv(WORK / "baseline" / "random_pairs.csv", index=False)
pd.set_option("display.width", 250)
print(BASE.round(5).to_string(index=False))
for _, r in BASE[BASE.subset == "non_dup"].iterrows():
    print(f"{r.pairs}: {r.accepted_pairs} of {r.n} non-duplicate random pairs accepted"
          f" (95% upper bound if 0: {100 * S.wilson_upper_zero(int(r.n)):.4f}%)")
""")

md("## 7. Threshold sensitivity\nOne threshold varied at a time around the paper's rule (h ≤ 10 ∧ s ≥ 0.90) ∨ s ≥ 0.97, plus a strict and a loose rule.")
code(r"""
OFF2 = S.load_official_split(2, WORK / "official") if not SMOKE else None
if SMOKE:   # synthetic stand-in for the official split
    OFF2 = pd.DataFrame(dict(file=ALL[ALL.dataset == "hyperkvasir"].path.map(lambda p: Path(p).name),
                             official_class="x", split=np.arange((ALL.dataset == "hyperkvasir").sum()) % 2))
rows, per_class = [], []
for rule in GRID:
    t0 = time.time()
    g, ne = S.groups_from_rule(len(ALL), CAND, rule["h"], rule["s_low"], rule["s_high"])
    st, pc = S.grouping_stats(ALL, g, OFF2)
    tag = f"h<={rule['h']}, s>={rule['s_low']}, or s>={rule['s_high']}"
    is_paper = rule == dict(h=10, s_low=0.90, s_high=0.97)
    rows.append(dict(rule=tag, paper_rule=is_paper, **rule, edges=ne,
                     ari_vs_paper=K.compare_partitions(G_DEF, g)["ari"], **st))
    per_class.append(dict(rule=tag, **pc))
paper_st, paper_pc = S.grouping_stats(ALL, G_DEF, OFF2)
rows.append(dict(rule="paper rule", paper_rule=True, **S.RULE, edges=n_edges, ari_vs_paper=1.0, **paper_st))
per_class.append(dict(rule="paper rule", **paper_pc))
SENS = pd.DataFrame(rows)
SENS.to_csv(WORK / "sensitivity" / "thresholds.csv", index=False)
pd.DataFrame(per_class).to_csv(WORK / "sensitivity" / "thresholds_per_class.csv", index=False)
print(SENS.round(3).to_string(index=False))
""")

md(r"""
## 8. Second backbone: ResNet-50 instead of DINOv2
The rule is re-applied with ResNet-50 (ImageNet) cosine similarity. Because cosine scales differ between
networks, the two cosine thresholds are **count-matched**: chosen so that ResNet-50 accepts as many pairs at
each threshold as DINOv2 does. The uncalibrated version (same numeric thresholds) is reported as well.
""")
code(r"""
if RUN_BACKBONE:
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    FEAT_R = WORK / "audit" / "features_resnet50.npz"
    if FEAT_R.exists():
        EMB_R = np.load(FEAT_R)["emb"]
    else:
        EMB_R = (S.pixel_embeddings(CACHE, ALL.gid.values, side=8, colour=True) if SMOKE else
                 S.resnet50_embeddings(CACHE, ALL.gid.values, DEVICE))
        np.savez_compressed(FEAT_R, emb=EMB_R)
    r_, c_, h_, s_ = CAND
    n_low = int(((h_ <= S.RULE["h"]) & (s_ >= S.RULE["s_low"])).sum())
    n_high = int((s_ >= S.RULE["s_high"]).sum())
    # candidate floor for ResNet-50: keep about 3x as many pairs as DINOv2's candidate set
    ri, rj = S.sample_random_pairs(ALL, 400_000 if not SMOKE else 5000, "any", SEED)
    _, s_rand = S.pair_scores(BITS, EMB_R, ri, rj)
    n_pairs = len(ALL) * (len(ALL) - 1) / 2
    floor_r = float(np.quantile(s_rand, max(0.0, 1 - 3 * len(r_) / n_pairs)))
    CAND_R = S.candidate_pairs(BITS, EMB_R, floor_r, DEVICE)
    hR, sR = CAND_R[2], CAND_R[3]
    s_low_r = S.count_matched_threshold(sR[hR <= S.RULE["h"]], n_low)
    s_high_r = S.count_matched_threshold(sR, n_high)
    out = dict(candidate_floor=floor_r, n_candidates=int(len(CAND_R[0])), s_low_matched=s_low_r, s_high_matched=s_high_r)
    res_pc = {"dinov2 (paper)": paper_pc}
    for tag, (sl, sh) in {"resnet50_count_matched": (s_low_r, s_high_r), "resnet50_same_thresholds": (S.RULE["s_low"], S.RULE["s_high"])}.items():
        g, ne = S.groups_from_rule(len(ALL), CAND_R, S.RULE["h"], sl, sh)
        st, pc = S.grouping_stats(ALL, g, OFF2)
        res_pc[tag] = pc
        m_d = S.accept(h_, s_, S.RULE["h"], S.RULE["s_low"], S.RULE["s_high"])
        acc_d = set(zip(r_[m_d].tolist(), c_[m_d].tolist()))
        m = S.accept(CAND_R[2], CAND_R[3], S.RULE["h"], sl, sh)
        acc_r = set(zip(CAND_R[0][m].tolist(), CAND_R[1][m].tolist()))
        classes = sorted(paper_pc)
        rho = spearmanr([paper_pc[k] for k in classes], [pc.get(k, 0) for k in classes])
        out[tag] = dict(thresholds=[sl, sh], edges=ne, edge_jaccard=len(acc_d & acc_r) / max(1, len(acc_d | acc_r)),
                        ari_vs_dinov2=K.compare_partitions(G_DEF, g)["ari"],
                        spearman_per_class_overlap=float(rho.correlation), spearman_p=float(rho.pvalue), **st)
    # how well does ResNet-50 cosine separate DINOv2-accepted edges from random same-class pairs?
    acc_mask = S.accept(h_, s_, S.RULE["h"], S.RULE["s_low"], S.RULE["s_high"])
    _, s_acc = S.pair_scores(BITS, EMB_R, r_[acc_mask], c_[acc_mask])
    si, sj = S.sample_random_pairs(ALL, 50_000 if not SMOKE else 2000, "same_class", SEED + 1)
    keep = GROUPS[si] != GROUPS[sj]
    _, s_rnd = S.pair_scores(BITS, EMB_R, si[keep], sj[keep])
    out["auroc_resnet_accepted_vs_random_same_class"] = float(roc_auc_score(
        np.r_[np.ones(len(s_acc)), np.zeros(len(s_rnd))], np.r_[s_acc, s_rnd])) if len(s_acc) else float("nan")
    K.save_json(out, WORK / "sensitivity" / "backbone.json")
    pd.DataFrame(res_pc).T.to_csv(WORK / "sensitivity" / "backbone_per_class.csv")
    print(json.dumps(out, indent=1, default=float))
    print(pd.DataFrame(res_pc).T.round(1).to_string())
""")

md(r"""
## 9. Orientation check
Some datasets redistribute images rotated or mirrored. Every image is embedded in the 8 orientations of the
square (4 rotations × optional horizontal flip); pairs whose best-orientation cosine reaches 0.97 while the
upright cosine does not, and which the audit did not already group, are listed for inspection.
""")
code(r"""
if RUN_ORIENTATION:
    FEAT_O = WORK / "audit" / "features_dinov2_8orient.npy"
    if FEAT_O.exists():
        E8 = np.load(FEAT_O)
    else:
        t0 = time.time()
        E8 = S.oriented_dinov2_embeddings(CACHE, ALL.gid.values, DEVICE, pretrained=not SMOKE)
        np.save(FEAT_O, E8)
        print(f"8-orientation embeddings in {time.time() - t0:.0f}s")
    OR = S.orientation_only_pairs(E8, GROUPS, S.RULE["s_high"], DEVICE)
    if len(OR):
        OR["dataset_i"], OR["dataset_j"] = ALL.dataset.values[OR.i], ALL.dataset.values[OR.j]
        OR["label_i"], OR["label_j"] = ALL.label.values[OR.i], ALL.label.values[OR.j]
        OR["path_i"], OR["path_j"] = ALL.path.values[OR.i], ALL.path.values[OR.j]
    OR.to_csv(WORK / "orientation" / "orientation_only_pairs.csv", index=False)
    summ = dict(pairs=int(len(OR)), images=int(len(set(OR.i) | set(OR.j))) if len(OR) else 0,
                cross_dataset=int((OR.dataset_i != OR.dataset_j).sum()) if len(OR) else 0,
                by_orientation=OR.best_orientation.value_counts().to_dict() if len(OR) else {},
                edges_of_paper_rule=n_edges)
    K.save_json(summ, WORK / "orientation" / "summary.json")
    print(summ)
    if len(OR):
        print(OR.head(20)[["dataset_i", "label_i", "dataset_j", "label_j", "s_identity", "s_best", "best_orientation"]].to_string(index=False))
        sheets = S.render_review_sheets(OR.head(20).assign(pair_id=np.arange(1, min(20, len(OR)) + 1)), CACHE, WORK / "orientation")
""")

md(r"""
## 10. Blinded two-rater review sample
Strata (shuffled together; the sheet shows only the pair number):
**A** 100 accepted edges; **B** 50 random pairs of members of groups with ≥ 20 images (does the graph chain
different scenes?); **C1–C3** 25 rejected pairs each, just outside one threshold. `review/band_population.json`
holds the number of pairs in every band, used to turn the reviewed rates into estimated counts.

**Instructions for each rater (independently, without discussing):** open `review/review_sheet_*.png` and fill
column `label` of your own copy (`rater1.csv` or `rater2.csv`) with **D** = same image (identical, cropped,
re-compressed or colour-shifted), **F** = same scene, different frame (e.g. a neighbouring video frame or a
slightly different view of the same spot), **N** = not the same scene, **U** = unsure. Do not open
`review/key_DO_NOT_OPEN.csv`. No clinical knowledge is needed.
""")
code(r"""
KEYF = WORK / "review" / "key_DO_NOT_OPEN.csv"
if not KEYF.exists():
    PAIRS, POP = S.review_sample(CAND, GROUPS, REVIEW_SIZES, seed=SEED)
    PAIRS["path_i"], PAIRS["path_j"] = ALL.path.values[PAIRS.i], ALL.path.values[PAIRS.j]
    PAIRS["dataset_i"], PAIRS["dataset_j"] = ALL.dataset.values[PAIRS.i], ALL.dataset.values[PAIRS.j]
    PAIRS["label_i"], PAIRS["label_j"] = ALL.label.values[PAIRS.i], ALL.label.values[PAIRS.j]
    PAIRS.to_csv(KEYF, index=False)
    K.save_json(dict(population=POP, bands=S.REVIEW_BANDS, sizes=REVIEW_SIZES), WORK / "review" / "band_population.json")
    for r in ("rater1", "rater2"):
        pd.DataFrame(dict(pair_id=PAIRS.pair_id, label="", comment="")).to_csv(WORK / "review" / f"{r}.csv", index=False)
    sheets = S.render_review_sheets(PAIRS, CACHE, WORK / "review")
    print(len(PAIRS), "pairs,", len(sheets), "sheets; band population:", POP)
else:
    print("review sample already exists:", KEYF)
""")

md("## 11. Review analysis (run after the raters have filled `rater1.csv` / `rater2.csv`)\nSet `REVIEW_LABEL_DIR` in Section 1 to the folder holding the filled files (or leave them in `review/`).")
code(r"""
lab_dir = Path(REVIEW_LABEL_DIR) if REVIEW_LABEL_DIR else WORK / "review"
r1f, r2f = lab_dir / "rater1.csv", lab_dir / "rater2.csv"
filled = lambda f: f.exists() and pd.read_csv(f).label.notna().all() and (pd.read_csv(f).label.astype(str).str.strip() != "").all()
if filled(r1f):
    key = pd.read_csv(KEYF)
    pop = json.loads((WORK / "review" / "band_population.json").read_text())["population"]
    tab, agr = S.analyse_review(key, pd.read_csv(r1f), pd.read_csv(r2f) if filled(r2f) else None, pop)
    tab.to_csv(WORK / "review" / "review_results.csv", index=False)
    K.save_json(agr, WORK / "review" / "review_agreement.json")
    print(tab.to_string(index=False)); print(agr)
else:
    print("rater files not filled yet -> skipped")
""")

md(r"""
## 12. Leakage of the official HyperKvasir splits
HyperKvasir ships official 2-fold and 5-fold splits (`simula/hyper-kvasir/official_splits`), used by the
dataset paper and by later work. Share of test images whose duplicate group also occurs in the other folds:
""")
code(r"""
OFF5 = S.load_official_split(5, WORK / "official") if not SMOKE else None
for nf, off in [(2, OFF2), (5, OFF5)]:
    if off is None:
        continue
    lk = S.official_split_leak(ALL, off)
    lk.to_csv(WORK / "official" / f"leak_{nf}fold.csv", index=False)
    print(f"official {nf}-fold split:\n{lk.to_string(index=False)}\n  mean {lk.pct.mean():.2f}%")
if OFF2 is not None:
    bycls = S.official_leak_by_class(ALL, OFF2)
    bycls.to_csv(WORK / "official" / "leak_2fold_by_class.csv")
    print(bycls.head(12).round(3).to_string())
""")

md(r"""
## 13. What does that leakage do? Official split vs de-duplicated training
For each official fold, two models are trained with the paper's recipe: one on the official training fold
(a stratified random tenth held out for checkpoint selection), and one on the same fold after removing every
training image whose duplicate group occurs in the test fold. Both are evaluated on the **same** official test
fold, so the leaked (flagged) test images can be compared image by image (McNemar).
""")
code(r"""
if RUN_OFFICIAL_TRAINING and OFF2 is not None:
    classes = K.protocol_classes(ALL, "hk23_grouped")
    (WORK / "splits" / "hk23_classes.json").write_text(json.dumps(classes))
    jobs = []
    for k in (0, 1):
        for variant in ("official", "dedup"):
            sp = S.official_split_frames(ALL, OFF2, classes, k, dedup=(variant == "dedup"), seed=SEED)
            f = WORK / "splits" / f"hkoff_{variant}_fold{k}.csv"
            sp.to_csv(f, index=False)
            print(f"{variant} fold {k}: " + ", ".join(f"{r} {n}" for r, n in sp.role.value_counts().items()),
                  f"| flagged test images {int((sp.subset == 'flagged').sum())}")
            for m in (OFFICIAL_MODELS if not SMOKE else ["resnet50"]):
                jobs.append(dict(run=f"hkoff_{variant}__{m}__f{k}", protocol=f"hkoff_{variant}", model=m, fold=k, seed=SEED,
                                 split_csv=str(f), classes_json=str(WORK / "splits" / "hk23_classes.json"),
                                 cache_file=str(CACHE_FILE), external={}))
    (WORK / "jobs.json").write_text(json.dumps(jobs, indent=1))
    (WORK / "recipe.json").write_text(json.dumps(RECIPE))
    todo = [j for j in jobs if not (WORK / "runs" / j["run"] / "result.json").exists()]
    print(f"{len(jobs)} jobs, {len(todo)} to run on {N_GPUS} GPU(s)")
    if todo:
        procs = []
        for g in range(N_GPUS):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g) if torch.cuda.is_available() else "")
            cmd = [sys.executable, str(SRC / "kvleak_worker.py"), "--work", str(WORK), "--jobs", str(WORK / "jobs.json"),
                   "--gpu", str(g), "--shard", str(g), "--n_shards", str(N_GPUS), "--pretrained", str(int(not SMOKE)),
                   "--recipe_json", str(WORK / "recipe.json")]
            procs.append(subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=open(WORK / "logs" / f"worker_{g}.err", "a")))
        while any(p.poll() is None for p in procs):
            time.sleep(60 if not SMOKE else 5)
            done = sum((WORK / "runs" / j["run"] / "result.json").exists() for j in jobs)
            last = []
            for g in range(N_GPUS):
                f = WORK / "logs" / f"worker_{g}.log"
                ls = f.read_text().splitlines() if f.exists() else []
                last.append(ls[-1][-70:] if ls else "(starting)")
            print(time.strftime("%H:%M:%S"), f"{done}/{len(jobs)} finished |", " | ".join(last), flush=True)
        errs = [l for g in range(N_GPUS) for l in (WORK / "logs" / f"worker_{g}.log").read_text().splitlines() if l.startswith("[error]")]
        if errs:
            print("ERRORS:", errs)
            for g in range(N_GPUS):
                print((WORK / "logs" / f"worker_{g}.log").read_text()[-3000:])
    REP, PER = S.official_training_report(WORK / "runs", OFFICIAL_MODELS if not SMOKE else ["resnet50"], (0, 1))
    REP.to_csv(WORK / "official" / "training_report.csv", index=False)
    PER.to_csv(WORK / "official" / "training_per_run.csv", index=False)
    print(PER.round(4).to_string(index=False)); print(REP.round(4).to_string(index=False))
""")

md("## 14. Example figure\nOne pair per kind: within Kvasir-v2, inside the largest HyperKvasir group, across datasets with the same label, and across datasets with conflicting esophagitis / Z-line labels.")
code(r"""
r_, c_, h_, s_ = CAND
acc = S.accept(h_, s_, S.RULE["h"], S.RULE["s_low"], S.RULE["s_high"])
EX = S.pick_examples(ALL, GROUPS, (r_[acc], c_[acc], h_[acc], s_[acc]), seed=SEED)
pd.DataFrame(EX).assign(path_i=lambda d: ALL.path.values[d.i], path_j=lambda d: ALL.path.values[d.j]).to_csv(
    WORK / "figures" / "fig_examples_pairs.csv", index=False)
if EX:
    f = S.render_examples(EX, ALL.path.values, WORK / "figures" / "fig_examples.png")
    print("saved", f)
""")

md("## 15. Package the results\nDownload `kvsupp_results.zip` (≈ a few MB; the image cache and features are left out).")
code(r"""
pack = WORK.parent / "kvsupp_pack"
if pack.exists():
    shutil.rmtree(pack)
for sub in ["manifest", "audit", "baseline", "sensitivity", "orientation", "review", "official", "figures", "logs"]:
    shutil.copytree(WORK / sub, pack / sub, ignore=shutil.ignore_patterns("*.npy", "*.npz"))
(pack / "runs").mkdir()
for d in (WORK / "runs").glob("*"):
    if (d / "result.json").exists():
        shutil.copytree(d, pack / "runs" / d.name, ignore=shutil.ignore_patterns("*.pt"))
for f in ["environment.json", "jobs.json", "recipe.json"]:
    if (WORK / f).exists():
        shutil.copy(WORK / f, pack / f)
shutil.make_archive(str(WORK.parent / "kvsupp_results"), "zip", pack)
shutil.rmtree(pack)
print("->", WORK.parent / "kvsupp_results.zip", f"{(WORK.parent / 'kvsupp_results.zip').stat().st_size / 2**20:.1f} MB")
""")

nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "03_audit_validation_and_official_splits.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out, len(C), "cells")
