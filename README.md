# Kvasir-v2 / HyperKvasir near-duplicate leakage audit

Code, duplicate groups, split files, per-image predictions and analysis scripts for the article

> **Same Image, Two Labels: Auditing Near-Duplicate Leakage, Cross-Dataset Overlap and Label Inconsistency in the Kvasir-v2 and HyperKvasir Endoscopy Benchmarks.**
> Tien Dat Nguyen, Van-Toi Nguyen. *Journal of Imaging Informatics in Medicine* (submitted).

The repository has two uses:

1. **Use the audit.** `data/dedup_groups.csv` assigns each of the 18,661 images (7,999 Kvasir-v2, 10,662 labelled HyperKvasir) to a near-duplicate group. Use it to build group-aware splits or to remove HyperKvasir images that overlap Kvasir-v2 from an external test set (HK8-strict).
2. **Check or reproduce the paper.** Every table and figure can be recomputed on a CPU from the released results in a few minutes (`analysis/`). The four Kaggle notebooks in `notebooks/` re-run the audit and all training experiments from the raw images.

No dataset images and no model weights are included. The only exception is the paper's example figure (`figures/fig_examples.png`), which shows a few images from the public datasets.

## Repository layout

```
data/
  dedup_groups.csv              frozen duplicate groups: path, dataset, label, label8 (Kvasir-v2 class), dup_group
  splits/protocols/             S-rand / S-group folds for Kvasir-v2 (kv2_*) and HyperKvasir (hk23_*), HK8 external set
                                with the HK8-strict flag (hk8_external.csv), split_report.csv
  splits/ssr_alc/               leakage-controlled splits of the SSR-ALC re-evaluation (condition C2)
  splits/ramamurthy/            protocol A/B/C splits of the Ramamurthy et al. re-evaluation (5 repetitions each)
  splits/{2,5}_fold_split.csv   official HyperKvasir splits as audited
  manifest/                     SHA-256 of every file, dataset fingerprints, byte-identical copies
  review/                       blinded two-rater review: pair key, both raters' labels, band sizes
src/                            Python modules used by the notebooks (identical to the code embedded in them)
notebooks/                      01-04 Kaggle notebooks (see below)
tools/                          scripts that generate the notebooks from src/
results/
  01_protocols/                 notebook 01: 80 runs (4 architectures x 4 protocols x 5 folds), per-image predictions
  02_ssr_alc/                   notebook 02: SSR-ALC audit, C0/C1/C2 predictions, logs, configs
  03_audit_validation/          notebook 03: random-pair baseline, threshold/backbone/orientation sensitivity,
                                official HyperKvasir splits (leakage and the 8 training runs)
  04_ramamurthy/                notebook 04: protocol A/B/C runs, per-image predictions, summary tables
analysis/                       CPU scripts that turn results/ into the numbers, tables and figures of the paper
figures/                        the five figures of the paper
```

The `path` columns hold the Kaggle paths used during the experiments (`/kaggle/input/datasets/<owner>/<dataset>/...`). `data/manifest/manifest.csv` gives the path relative to each dataset root (`relpath`) together with its SHA-256.

## Data

Download the datasets from their original sources and cite them:

- **Kvasir-v2**: Pogorelov et al., MMSys 2017 (https://datasets.simula.no/kvasir/). Kaggle mirror used: `plhalvorsen/kvasir-v2-a-gastrointestinal-tract-dataset`.
- **HyperKvasir**: Borgli et al., *Scientific Data* 7:283, 2020 (https://datasets.simula.no/hyper-kvasir/). Kaggle mirror used: `kelkalot/the-hyper-kvasir-dataset`.

Both mirrors were accessed on 9 December 2026. The two dataset fingerprints, which are the SHA-256 of the sorted list of relative paths and file checksums, are listed in `data/manifest/fingerprints.json`. Compare your copy against `data/manifest/manifest.csv` before using the groups.

Kvasir-v2 contains one file name (`2164dff2-d611-4570-8c60-ce88f8b2f7f3.jpg`) in both `dyed-lifted-polyps` and `dyed-resection-margins`. Only the copy in `dyed-resection-margins` is kept, which leaves 7,999 images.

## Quick start: use the groups

```python
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

g = pd.read_csv("data/dedup_groups.csv")
hk = g[g.dataset == "hyperkvasir"].reset_index(drop=True)
folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(hk, hk.label, groups=hk.dup_group)

# leakage-free external test set for a model trained on Kvasir-v2 (HK8-strict, 4,091 images)
kv_groups = set(g[g.dataset == "kvasir_v2"].dup_group)
hk8_strict = g[(g.dataset == "hyperkvasir") & g.label8.notna() & ~g.dup_group.isin(kv_groups)]
```

`StratifiedGroupKFold` gives different folds in other scikit-learn versions. To reproduce the paper's folds, use the frozen files in `data/splits/`.

## Reproduce the tables and figures (CPU, about 5 minutes)

```bash
pip install -r requirements.txt
python analysis/01_audit_stats.py         # Tables 1, 2, 6
python analysis/02_leakage_rates.py       # Table 3, per-class HK8 overlap (Table 1)
python analysis/03_paired_oof.py          # paired S-rand vs S-group comparison, Table 8 (columns 2-4)
python analysis/04_leak_effects.py        # Table 8 (columns 5-6), HK8-leaky vs HK8-strict (about 3 min)
python analysis/05_review_stats.py        # Table 4, agreement statistics, missed duplicates
python analysis/06_ssr_c1.py              # Table 10 (C1)
python analysis/07_ssr_c2.py              # Table 10 (C2), McNemar and change of the class-standardised gap
python analysis/08_ramamurthy_recall.py   # Fig. 4
python analysis/09_error_anatomy.py       # Table 12, AUROC/sensitivities, HK8 per-class errors
python analysis/10_fig_error_anatomy.py   # Fig. 5
python analysis/11_make_figs.py           # Figs. 1 and 3
```

The scripts write their tables to `analysis/outputs/` and their figures to `figures/`. The regenerated figures are pixel-identical to the published ones. Bootstrap intervals use fixed seeds; the review-agreement intervals in `05_review_stats.py` can differ from the paper in the second decimal because the paper used a different seed.

| Paper | Source |
|---|---|
| Table 1 | `analysis/01_audit_stats.py`, `analysis/02_leakage_rates.py` |
| Table 2 | `analysis/01_audit_stats.py`; `results/01_protocols/audit/duplication_summary.json` |
| Table 3 | `analysis/02_leakage_rates.py`; `data/splits/protocols/split_report.csv` |
| Table 4 | `analysis/05_review_stats.py` |
| Table 5 | `results/03_audit_validation/sensitivity/thresholds.csv`, `backbone.json` |
| Table 6 | `analysis/01_audit_stats.py` |
| Table 7 | `results/01_protocols/summary/macro_f1_mean_sd.csv` (also `table6.md`), `hk8_leaky_vs_strict_*.csv` |
| Table 8 | `analysis/03_paired_oof.py`, `analysis/04_leak_effects.py` |
| Table 9 | `results/03_audit_validation/official/training_report.csv`, `leak_2fold*.csv`, `leak_5fold.csv` |
| Table 10 | `analysis/06_ssr_c1.py`, `analysis/07_ssr_c2.py`; `results/02_ssr_alc/summary/` |
| Table 11 | `results/04_ramamurthy/summary/table_protocols.csv`, `protocol_differences.csv`, `split_leakage.csv`, `protocol_A_seen_vs_unseen.csv` |
| Table 12 | `analysis/09_error_anatomy.py` |
| Table 13 | summary of Tables 7, 8, 10 and 11 |
| Random-pair baseline, orientation check | `results/03_audit_validation/baseline/`, `orientation/` |
| Byte-identical copies | `data/manifest/exact_duplicates.csv` |
| Fig. 1, Fig. 3 | `analysis/11_make_figs.py` |
| Fig. 2 | notebook 03, Section 14 (`figures/fig_examples.png`) |
| Fig. 4 | `analysis/08_ramamurthy_recall.py` |
| Fig. 5 | `analysis/10_fig_error_anatomy.py` |

## Re-run the experiments (Kaggle, 2 x NVIDIA T4)

Each notebook is self-contained: it writes the modules of `src/` with `%%writefile` and saves its results as a zip. Attach the two Kaggle datasets above and a dataset that contains `data/dedup_groups.csv` (for example, this repository's `data/` folder uploaded as a Kaggle dataset). Turn Internet on, because the notebooks download ImageNet/DINOv2 weights, the official HyperKvasir splits and the SSR-ALC code. Set `SMOKE = True` for a quick CPU test of the pipeline.

| Notebook | What it does | Output |
|---|---|---|
| `01_audit_and_protocols` | Re-runs the audit from the raw images (reproduces all 10,110 edges and the frozen groups, ARI 1.0) and trains ResNet-50, EfficientNet-B0, ConvNeXt-T and DINOv2 ViT-S/14 + LoRA on KV2/HK23 under S-rand and S-group (80 runs), evaluating every Kvasir-v2 model on HK8 | `kvleak_results.zip` -> `results/01_protocols` |
| `02_ssr_alc_reevaluation` | Stage A audit of the SSR-ALC splits and pre-training data, pre-training C0, transfer C1 (as published) and C2 (overlap removed). Clones github.com/mokarrameh/SSR_ALC at commit e49ca38 and needs the HyperKvasir unlabelled images | `ssr_results.zip` -> `results/02_ssr_alc` |
| `03_audit_validation_and_official_splits` | Checksums, random-pair baseline, threshold/backbone/orientation sensitivity, review sample, official HyperKvasir splits and 8 training runs on the official two-fold split, example figure (about 1-1.5 h) | `kvsupp_results.zip` -> `results/03_audit_validation` |
| `04_ramamurthy_reevaluation` | EfficientNet-B0, Effimix and combined model of Ramamurthy et al. (2022) under protocols A (augment, then split), B (split, then augment) and C (split by duplicate group) | `rama_results.zip` -> `results/04_ramamurthy` |

Kaggle stops a session after 12 hours. Notebooks 02 and 04 start no new job after 9 hours and stop running jobs at 11 hours. To continue, attach the previous version of the notebook as an input and run it again: finished runs are reused, and interrupted runs resume from their last epoch checkpoint.

Deviations from the published SSR-ALC pipeline (also stated in the paper):

- pre-training uses the released split without the 56 non-public ileum images;
- the unlabelled batch is 128 instead of 256;
- per-image predictions are written to disk;
- data loaders are re-iterated instead of being cached in memory.

The Effimix branch and the combined model of Ramamurthy et al. were re-implemented from the paper's description, because no code is available. The input size (224 px) is an assumption.

## Notes

- `data/review/key_DO_NOT_OPEN.csv` was the sealed answer key during the blinded review. The review is finished, so it is released together with both raters' labels.
- `results/01_protocols/summary/table6.md` is named after the table number in an earlier draft; it corresponds to Table 7 of the article.
- Neither dataset provides patient identifiers, so group-aware splits remove near-duplicates, not all images of the same patient.

## Licence

Code: MIT (see `LICENSE`). The derived metadata in `data/` (groups, splits, checksums, review labels) and the results are released under CC BY 4.0. The images belong to the original datasets and remain under their own terms: cite Pogorelov et al. (2017) and Borgli et al. (2020) when you use them.

## Citation

See `CITATION.cff`. The DOI of the article will be added after publication.
