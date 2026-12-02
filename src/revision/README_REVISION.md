# Revision experiments (IEEE Access, Reviewer 1)

All scripts write to one results folder on Google Drive and **resume**: a
finished (cell, dataset, seed) is never rerun after a Colab disconnect. Just
rerun the same cell.

## Why everything is rerun

The published MBR-Hybrid per-seed numbers are not bit-reproducible across
environments (the original `train.train_enhanced` gives GBSG seed 0
AUC 0.7948 here vs 0.7746 published; the base model matches exactly). All
paired comparisons must come from one environment, so the headline,
ablation and control cells are rerun together. `environment.json` records
the versions; report them in the paper.

**Use one environment and one thread setting for every run.** Results also
shift slightly with the CPU thread count (GBSG MBR mean 0.7855 with default
threads vs 0.7850 with `OMP_NUM_THREADS=1`), so always set
`OMP_NUM_THREADS=1` (Colab: `%env OMP_NUM_THREADS=1` before any run) and do
not mix runs from different machines or package versions in one results
folder.

## Parallel runs

Results go to one file per group and dataset (`<group>__<dataset>.csv`,
`noise20__<dataset>.csv`), so different datasets of the same group, or
different groups, can run at the same time in separate processes or
notebooks. Never run the same group and dataset twice at once.
`analyze_revision.py` works on partial results at any point.

## Colab cells

```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/Multi-Basis-Residual-Hybrid-quantum-classical-architecture
!git fetch origin revision && git checkout revision && git pull
!pip install -q -r requirements.txt
%env OMP_NUM_THREADS=1
OUT = '/content/drive/MyDrive/mbr_revision'
```

Run in this order (each line is safe to rerun):

```python
!python src/revision/run_revision.py --group headline  --out $OUT   # base, MBR (+states), MBR best-of-3 inits
!python src/revision/run_revision.py --group controls  --out $OUT   # full 2x2x2 grid, residual-only, product state,
                                                                     # trainable maps, spectral RFF, each fixed setting
!python src/revision/run_revision.py --group protocol  --out $OUT   # leaky vs fixed protocol, 7-model classical
!python src/revision/run_revision.py --group reupload  --out $OUT   # re-uploading circuit (GBSG, WDBC, ECG)
!python src/revision/run_revision.py --group sampleeff --out $OUT   # matched controls in the size sweep
!python src/revision/noise_eval20.py --out $OUT                      # needs 'headline' states
!python src/revision/expressibility_multiseed.py --out $OUT
!python src/revision/analyze_revision.py --out $OUT                  # all tables -> $OUT/tables/
!python src/revision/closed_form_check.py                            # closed form vs statevector
```

Split long groups across sessions with `--datasets GBSG SEER` etc.

## Dataset audits (need the raw Kaggle files)

```python
!python src/revision/dataset_audit.py ecg --raw data/raw/ecg --out $OUT/audit
!python src/revision/dataset_audit.py mri --raw data/raw/mri/extracted --out $OUT/audit
# then rerun the protocol on unpadded ECG features:
!python src/revision/run_revision.py --group headline --datasets ECG_TRIM --out $OUT
!python src/revision/run_revision.py --group controls --datasets ECG_TRIM --cells residual_only rff_g0.3 rff_g1.0 rff_g3.0 fmlp_h16 fmlp_h32 fmlp_h64 --out $OUT
!python src/revision/run_revision.py --group protocol --datasets ECG_TRIM --out $OUT
```

## What answers which comment

| Reviewer 1 comment | Output |
|---|---|
| 1(a) residual-only | `residual_only` in T_paired |
| 1(b) leave-one-out M(Z,1,mod) | `loo_Z_res_mod` (plus the two other LOO cells) |
| 1(c) CRZ removed | `product_state` |
| 1(d) trainable classical map | `trainable_rff`, `trainable_phase` |
| 1(e) spectrum-matched surrogate | `rff_spectral` (integer frequencies) |
| Closed form | `closed_form_check.py` |
| Non-simulable architecture | T_reupload |
| Equivalence / CIs / raw p | T_paired: diff CI, p_two, p_two_holm, p_a_gt_b, p_tost_* |
| Asymmetric tuning | each `rff_g*`, `fmlp_h*` row; `mbr_best_of_3` rows |
| Pre-fix quantification | T_protocol |
| ECG padding / MRI provenance | audit_ecg.txt, audit_mri.txt, ECG_TRIM reruns |
| Sample efficiency matched control | T_sampleeff |
| Noise (20 seeds, full test) | T_noise |
| Expressibility variability | T_expressibility |
| Brier score | `brier` columns in T_cells |

## Results of the revision runs

`results_revision/` holds the per-seed results behind every number of the
revised paper (one `<group>__<dataset>.csv` per group and dataset,
`noise20__<dataset>.csv`, the audit outputs in `audit/`, and the derived
tables in `tables/`). Trained model states and per-sample predictions are
not included (about 70 MB). Every table and figure of the revised paper is
rebuilt from these files with

```
OMP_NUM_THREADS=1 python src/revision/make_paper_assets.py --out results_revision --paper <paper folder>
```
