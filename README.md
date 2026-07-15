# Multi-Basis Residual Hybrid (MBR-Hybrid) — Quantum-Classical Architecture

A hybrid quantum-classical classifier that widens the measurement bottleneck of a published
few-qubit architecture — and a controlled study of whether the resulting accuracy gain is
actually quantum. It replicates across five datasets and three data modalities (tabular
clinical, ECG signal, MRI image). Two controls indicate the gain is real but not
quantum-specific: a classical model of matched output dimensionality reproduces it almost
exactly, and there's no sample-efficiency advantage in the low-label regime either.

**Read [`ABOUTME.md`](ABOUTME.md) for the full plain-language walkthrough of the
architecture and findings, or the complete manuscript at
[`results/paper/MBR_Hybrid_paper.pdf`](results/paper/MBR_Hybrid_paper.pdf).**

## Results at a glance

Mean test ROC-AUC, 5 seeds, base architecture vs. MBR-Hybrid vs. a tuned classical ceiling
(best of logistic regression / random forest / gradient boosting):

| Dataset | Modality | Qubits | Base | MBR-Hybrid | Classical |
|---|---|---|---|---|---|
| GBSG | tabular | 3 | 0.662 | 0.768 | 0.781 |
| SEER | tabular | 2 | 0.686 | 0.851 | 0.861 |
| WDBC | tabular | 4 | 0.858 | 0.985 | 0.993 |
| ECG  | signal  | 4 | 0.850 | 0.940 | 0.966 |
| MRI  | image   | 4 | 0.907 | 0.971 | 0.995 |

MBR-Hybrid beats the base architecture on every dataset (p = 0.0625, 5/5 seeds, the
strongest signal available at this sample size). It does not beat classical ML on any
dataset. A matched-dimension classical control (same output size, same downstream pipeline,
no quantum circuit) performs statistically indistinguishably from the real quantum layer
everywhere it was tested — see [`ABOUTME.md`](ABOUTME.md) for what that means and why it
matters.

![Headline comparison](results/figures/fig1_headline.png)

## Quickstart

```bash
git clone https://github.com/Hasnain4236/Multi-Basis-Residual-Hybrid-quantum-classical-architecture.git
cd Multi-Basis-Residual-Hybrid-quantum-classical-architecture
pip install -r requirements.txt

cd src
python run_all.py            # headline: base vs MBR-Hybrid vs classical, 5 seeds, myQLM-verified
python run_ablation.py        # which of the 3 changes drives the gain + matched-dimension control
python sample_efficiency.py   # does MBR-Hybrid need less labeled data? (no)
```

All five datasets' feature tables ship in `data/datasets/` — no external downloads required
to reproduce every number in the paper. Each experiment script accepts an optional list of
dataset names (e.g. `python run_all.py ECG MRI`) to rerun a subset.

## Repository structure

```
src/            all source code (quantum layer, myQLM verification, training, ablation,
                 sample-efficiency sweep, classical baselines, figure/report generation)
data/datasets/   ready-to-train feature tables for all 5 datasets
results/raw/     every individual run's metrics, 5 seeds x every configuration
results/figures/ the figures used in the paper
results/paper/   the full manuscript (docx + pdf)
results/logs/    console logs of every experiment run, for full transparency
```

See [`ABOUTME.md`](ABOUTME.md) for what each script does and how the architecture works.

## Verification

Training uses PennyLane's exact statevector simulator; every trained quantum model is
independently re-executed on [Atos myQLM](https://myqlm.github.io/) and cross-checked
against the training engine (`src/myqlm_verify.py`). Across 1,000 cross-checked test
samples over all 5 datasets, the two agree to within `7×10⁻⁷` and produce identical
predictions 100% of the time.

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
