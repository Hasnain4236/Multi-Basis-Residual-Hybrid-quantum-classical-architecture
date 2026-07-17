# Quantum or Engineering? A Controlled Benchmark of Multi-Basis Residual Hybrid Architectures

A controlled benchmarking study, not a "quantum wins" paper. We take a published few-qubit
hybrid quantum-classical architecture, widen its measurement bottleneck (multi-basis
readout + a classical residual/skip connection + a modernized training recipe — together
called **MBR-Hybrid**), and then ask the harder question: *is whatever gain shows up actually
quantum, or just better engineering?* We answer it with matched-dimension classical controls
(random Fourier features and a frozen random-weight MLP, both sized to the same output
dimensionality as the quantum layer), 20-seed statistics with Holm-Bonferroni-corrected
significance and 95% confidence intervals, finite-shot and calibrated-noise evaluation, and
two data-leakage audits. It replicates across five datasets and three modalities (tabular
clinical, ECG signal, MRI image).

**Finding: no measurable quantum-specific advantage under the evaluated conditions.**
MBR-Hybrid clearly beats the base architecture it modifies — but a classical model with no
quantum circuit at all, matched only in output dimensionality, reproduces the gain almost
exactly on every dataset tested. We report this as a methodological result: a checklist
(the **MBR Diagnostic Protocol**, Section 1 of the paper) for telling a real quantum
advantage apart from a dimensionality/engineering artifact, illustrated with real experiments
where the naive comparison would have said "quantum wins" and the controlled comparison says
otherwise.

**Read [`ABOUTME.md`](ABOUTME.md) for the full plain-language walkthrough of the
architecture and findings, or the complete manuscript at
[`results/paper/MBR_Hybrid_paper.docx`](results/paper/MBR_Hybrid_paper.docx).**

## Results at a glance

Mean test ROC-AUC, **20 seeds**, 95% CI, base architecture vs. MBR-Hybrid vs. a tuned
classical ceiling (best by validation AUC among logistic regression / random forest /
gradient boosting / RBF-SVM / XGBoost / CatBoost / parameter-matched MLP):

| Dataset | Modality | Qubits | Base | MBR-Hybrid | Classical |
|---|---|---|---|---|---|
| GBSG | tabular | 3 | 0.664 ± 0.025 | 0.776 ± 0.012 | 0.784 ± 0.012 |
| SEER | tabular | 2 | 0.681 ± 0.012 | 0.849 ± 0.007 | 0.853 ± 0.007 |
| WDBC | tabular | 4 | 0.852 ± 0.013 | 0.988 ± 0.003 | 0.992 ± 0.003 |
| ECG  | signal  | 4 | 0.863 ± 0.008 | 0.944 ± 0.004 | 0.962 ± 0.003 |
| MRI  | image   | 4 | 0.883 ± 0.011 | 0.970 ± 0.003 | 0.991 ± 0.001 |

MBR-Hybrid beats the base architecture on every dataset, significant after Holm-Bonferroni
correction. It does not beat the classical ceiling on any dataset. The critical result is the
**matched-dimension classical control**: sized to the same output dimensionality as the
quantum layer, with no quantum circuit at all, it is statistically indistinguishable from
MBR-Hybrid on every dataset tested (Table 4 / `fig5_significance_heatmap.png`) — see
[`ABOUTME.md`](ABOUTME.md) for what that means and why it matters.

![Headline comparison](results/figures/fig1_headline.png)
![Significance heatmap](results/figures/fig5_significance_heatmap.png)

## Quickstart

```bash
git clone https://github.com/Hasnain4236/Multi-Basis-Residual-Hybrid-quantum-classical-architecture.git
cd Multi-Basis-Residual-Hybrid-quantum-classical-architecture
pip install -r requirements.txt

cd src
python run_all.py             # headline: base vs MBR-Hybrid vs classical, 20 seeds, myQLM-verified,
                                #  + finite-shot / calibrated-noise robustness checks
python run_ablation.py        # which of the 3 changes drives the gain + 2 matched-dimension controls
                                #  (random Fourier features, frozen random-weight MLP)
python sample_efficiency.py   # does MBR-Hybrid need less labeled data? (no)
python stats_20seed.py        # Holm-Bonferroni significance, 95% CIs, effect sizes -> results/table*.csv
python expressibility.py      # Sim et al. (2019) circuit expressibility (KL vs. Haar)
python scaling_projection.py  # does the quantum parameter share grow with qubit count?
python resource_costs.py      # params, train/inference time, real-hardware + energy projections
```

All five datasets' feature tables ship in `data/datasets/` — no external downloads required
to reproduce every number in the paper. Each experiment script accepts an optional list of
dataset names (e.g. `python run_all.py ECG MRI`) to rerun a subset.

## Repository structure

```
src/            all source code (quantum layer, myQLM verification, training, ablation,
                 sample-efficiency sweep, classical baselines, noise/shot evaluation,
                 expressibility, scaling projection, resource costs, figure/report generation)
data/datasets/   ready-to-train feature tables for all 5 datasets
results/raw/     every individual run's metrics, 20 seeds x every configuration
results/*.csv    aggregated statistics (headline CIs, ablation, significance, sample
                 efficiency, noise robustness, resource costs, expressibility, scaling)
results/figures/ the figures used in the paper
results/paper/   the full manuscript (docx)
results/logs/    console logs of every experiment run, for full transparency
```

See [`ABOUTME.md`](ABOUTME.md) for what each script does and how the architecture works.

## Verification

Training uses PennyLane's exact statevector simulator; every trained quantum model is
independently re-executed on [Atos myQLM](https://myqlm.github.io/) and cross-checked
against the training engine (`src/myqlm_verify.py`). Across 1,000 cross-checked test
samples over all 5 datasets, the two agree to within `7×10⁻⁷` and produce identical
predictions 100% of the time. Finite-shot (1024-shot) and calibrated-noise (SPAM +
depolarizing, at the base paper's BASELINE/TARGET/DESIRED hardware calibration points)
robustness is evaluated separately in `src/noise_eval.py`.

## Citation

If you use this code, please cite the base architecture this work reproduces and extends:

> Bravo-Montes, J. A., Martín-Toledano, A., Velasco-Gallego, C., Botella, G., del Barrio,
> A. A., & García-Herrero, F. (2026). Design of a hybrid quantum machine learning
> architecture and analysis of quantum noise effects. *Scientific Reports*, 16, 13496.
> https://doi.org/10.1038/s41598-026-42216-5

Full attribution for datasets, methodology, and prior work is in [`ABOUTME.md`](ABOUTME.md).

## License

Code in this repository is MIT licensed — see [`LICENSE`](LICENSE). It independently
re-implements the circuit family from the paper above; no code from that paper's own
repository is included here.
