# About this project

This repository is a hybrid quantum-classical machine learning architecture called
**MBR-Hybrid** (Multi-Basis Residual Hybrid), and — just as importantly — a rigorous,
honest test of whether it is actually *quantum* that makes it work.

It started as a reproduction of a published hybrid quantum classifier for breast-cancer
detection, then became a study of three specific architecture improvements, then became a
question the field usually skips: **if you improve a hybrid quantum model, how do you know
the improvement has anything to do with quantum mechanics, and not just with better
classical engineering wrapped around it?** This document walks through the architecture,
how it was tested, and what we actually found — including the parts that didn't go the way
a "quantum wins" headline would want.

The full write-up, with every figure, table, and statistical test, is in
[`results/paper/MBR_Hybrid_paper.pdf`](results/paper/MBR_Hybrid_paper.pdf) — this document
is the plain-language version.

---

## 1. The problem this architecture addresses

A hybrid classical-quantum classifier wires a small quantum circuit into an otherwise
ordinary neural network. Classical data goes in, a few qubits process it, and a classical
network makes the final prediction. The appeal is that quantum circuits can represent data
in ways classical layers can't — in principle. The catch, in practice, is that near-term
quantum hardware only supports a handful of qubits, and the standard design (encode each
input, run a shallow trainable circuit, measure one number — the Pauli-Z expectation — per
qubit) creates a severe bottleneck: a dataset with 30 input features might get compressed
down to 4 numbers before the classical network ever sees it. Most of what the quantum
circuit computed is thrown away at that measurement step.

The base architecture we start from (from Bravo-Montes et al., 2026, cited in full below)
is exactly this design, and it's a clean, well-characterized baseline. The question this
project asks is: **can you widen that bottleneck without adding a single qubit, and if you
do, is the improvement actually coming from the quantum part?**

## 2. The MBR-Hybrid architecture

MBR-Hybrid makes three changes to the base circuit, all at the *same* qubit count — nothing
about the quantum circuit's size or depth changes, only what is measured and how the
surrounding classical model is trained.

![MBR-Hybrid architecture](results/figures/fig4_architecture.png)

**1. Multi-basis measurement.** Instead of measuring only `⟨Z⟩` on each qubit, the circuit
measures `⟨X⟩`, `⟨Y⟩`, and `⟨Z⟩` on every qubit, plus the correlation `⟨Z·Z⟩` between each
pair of neighboring qubits. This grows the quantum output from `n` numbers to `3n + (n-1)`
— for example, 4 → 15 at four qubits — without touching the circuit itself. More of the
already-computed quantum state gets read out; less is thrown away.

**2. Residual (skip) connection.** The classical network is also given a small, direct,
linearly-projected (PCA) view of the raw input, concatenated with the quantum features
before the first classical layer. The quantum circuit no longer has to act as a lossless
compressor of the entire input — it becomes an additive feature extractor sitting *next to*
a guaranteed information path, the same idea as a residual connection in a classical deep
network.

**3. A modern training recipe.** The classical head gets batch normalization, GELU
activations, and dropout; the circuit's trainable weights are initialized across the full
`[-π, π]` range instead of near zero (so early gradients are actually informative); the
optimizer switches from plain Adam to AdamW with a cosine-annealed learning rate; the loss
function is class-weighted to handle imbalanced labels; and training stops early on
validation ROC-AUC (not loss), restoring whichever checkpoint scored best.

Applied together, these three changes are what we call MBR-Hybrid throughout.

## 3. How it was tested

Both the base architecture and MBR-Hybrid were trained and compared on **five real
datasets across three completely different data modalities**:

| Dataset | Modality | Qubits | Samples | Task |
|---|---|---|---|---|
| GBSG | tabular (clinical) | 3 | 686 | node-positive breast cancer prognosis |
| SEER | tabular (clinical) | 2 | 4,024 | invasive breast cancer outcome |
| WDBC | tabular (clinical) | 4 | 569 | breast mass malignancy |
| ECG | 1-D signal | 4 | 3,000 | normal vs. abnormal heartbeat (PTB Diagnostic ECG) |
| MRI | 2-D image | 4 | 3,000 | tumor vs. no-tumor (brain MRI) |

Raw ECG waveforms and MRI images are far too high-dimensional to feed a 2-4 qubit circuit
directly, so each is reduced to a compact feature vector by a fixed, non-trainable
classical front-end before it ever reaches the quantum layer — 18 time-/frequency-domain
statistics per heartbeat (`src/prepare_ecg.py`), and 30 texture/histogram/edge/shape
features per MRI slice (`src/prepare_mri.py`). This front-end is identical for every
architecture compared in this study, so it can't bias any comparison.

Every result is reported as mean ± standard deviation over **5 random seeds**, with paired
statistical significance testing (Wilcoxon signed-rank) rather than eyeballing single runs.

### Verified against a real quantum emulator

Training uses [PennyLane](https://pennylane.ai)'s exact statevector simulator for speed,
but every one of the 50 trained quantum models in this study was independently re-executed
on [Atos myQLM](https://myqlm.github.io/) — building the identical circuit natively in
`qat.lang.AQASM` and `qat.core.Observable`, running it on myQLM's `CLinalg` statevector QPU
— and cross-checked against the training engine's own outputs. Across 1,000 cross-checked
test samples, the two agree to within `7×10⁻⁷` on every expectation value and produce
identical predictions 100% of the time. (See `src/myqlm_verify.py`.)

## 4. What we found

**The good news: MBR-Hybrid works, consistently.** It beats the reproduced base
architecture's test ROC-AUC on every single one of the five datasets, winning all 5 of 5
random seeds each time:

| Dataset | Base AUC | MBR-Hybrid AUC | Gain |
|---|---|---|---|
| GBSG | 0.662 | 0.768 | **+0.105** |
| SEER | 0.686 | 0.851 | **+0.165** |
| WDBC | 0.858 | 0.985 | **+0.126** |
| ECG | 0.850 | 0.940 | **+0.090** |
| MRI | 0.907 | 0.971 | **+0.064** |

**The honest news: this gain is not attributable to anything quantum-specific, and we
checked, hard.** Two controls, run on every dataset:

- **A matched-dimension classical control.** We built a classical Random Fourier Features
  layer sized to exactly match the quantum layer's output dimension, wired it into the
  *identical* residual connection, classical head, and training recipe, and compared it to
  the real quantum layer, paired by seed. On every one of the five datasets, the two are
  statistically indistinguishable (p ≥ 0.31 everywhere, p = 1.0 — a literal coin flip — on
  two of them). A classical, non-trainable, fixed nonlinear map of the same size reproduces
  the gain exactly.

- **A sample-efficiency sweep.** Quantum feature maps are sometimes expected to generalize
  better than classical models from very little labeled data. We tested this directly,
  training both architectures on training sets shrunk from 5% to 100% of their original
  size. Across 175 seed-level comparisons, classical machine learning wins or ties 152 of
  them — and on MRI, classical wins all 35 of 35, from the smallest training set tested up
  to the full dataset.

**What this means:** the improvement is real and useful, but it comes from having more
output dimensions, a residual information path, and better-regularized training — not from
quantum entanglement or interference. This isn't a discouraging footnote; it's the actual
scientific contribution of this repository. Most published "hybrid QML beats/matches
classical" results don't run the matched-dimension control that would answer this question,
and when you do run it, here, the quantum-specific claim doesn't survive contact with it.
We think that check should be standard practice, and this repo ships everything needed to
run it on your own architecture.

## 5. Repository map

```
src/
  qlayer.py              quantum layer (PennyLane) — reproduces the base circuit exactly,
                          with a switch between single-Z and multi-basis measurement
  myqlm_verify.py         rebuilds the identical circuit natively in myQLM and cross-checks it
  hybrid_model.py         the two classical heads (plain, and BatchNorm+GELU+Dropout) plus
                          the RFF matched-dimension classical control
  data.py                 loading, [-π,π] normalization, splitting, PCA skip-feature construction
  train.py                training loops (base architecture recipe, and MBR-Hybrid recipe)
  classical_baseline.py   LogReg / RandomForest / GBoost ceiling
  prepare_ecg.py          raw PTB ECG beats -> 18-feature vectors
  prepare_mri.py          raw brain MRI images -> 30-feature vectors
  run_all.py              headline battery: base vs MBR-Hybrid vs classical, all 5 seeds, myQLM-verified
  run_ablation.py         component ablation + the matched-dimension classical control
  sample_efficiency.py    training-set-size sweep
  make_paper_figures.py   regenerates every figure in the paper from the raw results
  make_paper_docx.py      regenerates the full manuscript (results/paper/) from the raw results
  make_full_report.py     aggregates raw results into summary tables + significance tests

data/datasets/            GBSG.csv, SEER.csv, WDBC.csv, ECG.csv, MRI.csv — ready-to-train
                           feature tables (raw Kaggle downloads are not vendored; see below)
results/raw/               every individual run's metrics (runs.csv, ablation.csv, sample_efficiency.csv)
results/figures/           the four figures used in the paper
results/paper/              the full manuscript, docx and pdf
results/logs/              full console logs of every experiment run
```

## 6. Reproducing this from scratch

```bash
pip install -r requirements.txt

# GBSG / SEER / WDBC / ECG / MRI feature tables are already included in data/datasets/.
# To regenerate ECG.csv / MRI.csv from the original raw Kaggle data instead:
#   kaggle datasets download -d shayanfazeli/heartbeat -f ptbdb_normal.csv -p data/raw/ecg
#   kaggle datasets download -d shayanfazeli/heartbeat -f ptbdb_abnormal.csv -p data/raw/ecg
#   kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset -p data/raw/mri
#   python src/prepare_ecg.py
#   python src/prepare_mri.py

cd src
python run_all.py                 # headline: base vs MBR-Hybrid vs classical, 5 seeds, myQLM-verified
python run_ablation.py             # component ablation + matched-dimension control
python sample_efficiency.py        # training-set-size sweep
python make_paper_figures.py       # regenerate figures from results/raw/
python make_full_report.py         # aggregate tables + significance tests
```

Each script accepts an optional list of dataset names (`python run_all.py ECG MRI`) to rerun
a subset without disturbing the other datasets' results.

## 7. Attribution

- **Base architecture**: Bravo-Montes, J. A., Martín-Toledano, A., Velasco-Gallego, C.,
  Botella, G., del Barrio, A. A., & García-Herrero, F. (2026). *Design of a hybrid quantum
  machine learning architecture and analysis of quantum noise effects.* Scientific Reports,
  16, 13496. https://doi.org/10.1038/s41598-026-42216-5 — this repository independently
  re-implements the circuit family that paper describes (no code from its own repository is
  included here) and reproduces its GBSG/SEER/WDBC results as a baseline before applying and
  testing MBR-Hybrid.
- **Matched-dimension control methodology**: motivated by Bowles, J., Ahmed, S., & Schuld,
  M. (2024). *Better than classical? The subtle art of benchmarking quantum machine learning
  models.* arXiv:2403.07059.
- **Quantum feature map theory**: Schuld, M., & Killoran, N. (2019). *Quantum machine
  learning in feature Hilbert spaces.* Physical Review Letters, 122, 040504.
- **ECG dataset**: PTB Diagnostic ECG Database, via the Kaggle "heartbeat" mirror
  (shayanfazeli/heartbeat), originally from Bousseljot et al., PhysioNet.
- **MRI dataset**: Brain Tumor MRI Dataset, Kaggle (masoudnickparvar/brain-tumor-mri-dataset).
- **Verification backend**: [Atos myQLM](https://myqlm.github.io/), substituted for the
  Qaptiva 802 appliance used in the original paper, which was not available for this study.

Full citation list, methodology, and every statistical test are in
[`results/paper/MBR_Hybrid_paper.pdf`](results/paper/MBR_Hybrid_paper.pdf).
