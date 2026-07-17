# About this project

This repository is a hybrid quantum-classical machine learning architecture called
**MBR-Hybrid** (Multi-Basis Residual Hybrid) — and, more importantly, a controlled
benchmarking study built around a question the field usually skips: **if you improve a
hybrid quantum model, how do you know the improvement has anything to do with quantum
mechanics, and not just with better classical engineering wrapped around it?**

It started as a reproduction of a published hybrid quantum classifier for breast-cancer
detection, then became a study of three specific architecture improvements, then became
this: a methodology paper that uses MBR-Hybrid as a worked example of how to (and how not
to) tell a real quantum advantage apart from a dimensionality or engineering artifact. This
document walks through the architecture, the protocol we used to test it, and what we
actually found — including the parts that didn't go the way a "quantum wins" headline
would want.

The full write-up, with every figure, table, and statistical test, is in
[`results/paper/MBR_Hybrid_paper.docx`](results/paper/MBR_Hybrid_paper.docx) — this
document is the plain-language version.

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

The base architecture we start from (Bravo-Montes et al., 2026, cited in full below) is
exactly this design, and it's a clean, well-characterized baseline. The question this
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
already-computed quantum state gets read out; less is thrown away. On real hardware this
isn't free: `X`, `Y`, and `Z` need separate basis-rotated circuit executions. But because
`Z` and the neighbor `Z·Z` correlators commute and are diagonal in the same basis, they come
from the *same* execution — so the real cost is a flat **3x** (three measurement settings:
X-basis, Y-basis, Z-basis), not the raw 3.5–3.75x observable-count ratio a naive count would
suggest (Table 6 / `resource_costs.py`).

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

## 3. The MBR Diagnostic Protocol

Because the central finding of this study is that a naive comparison and a controlled
comparison give *opposite* answers, we packaged the checklist we used as a reusable
protocol — apply it before claiming a "quantum advantage":

1. **Build a matched-dimension classical control.** Before comparing your hybrid model to a
   generic classical baseline, build a *purely classical* stand-in for the quantum layer,
   sized to output exactly the same number of features, wired into the identical downstream
   pipeline (same residual connection, same head, same training recipe). If this control
   matches your quantum model, the gain is about dimensionality/engineering, not quantum
   mechanics.
2. **Audit for leakage before trusting any gain.** Check that preprocessing statistics
   (normalization, scaling) are fit on the training partition only, and that model/checkpoint
   selection uses a validation split, never the test split. Both are easy to get wrong
   silently and both were found and fixed during this study (Section 5 below) — the numbers
   changed materially once corrected.
3. **Report under realistic execution conditions, not just the exact simulator.** Evaluate
   under finite-shot sampling and a calibrated hardware noise model, not only the noiseless
   statevector simulator used for training, and report the resulting metric delta explicitly.

## 4. How it was tested

Both the base architecture and MBR-Hybrid were trained and compared on **five real datasets
across three completely different data modalities**:

| Dataset | Modality | Qubits | Samples | Task |
|---|---|---|---|---|
| GBSG | tabular (clinical) | 3 | 686 | node-positive breast cancer prognosis |
| SEER | tabular (clinical) | 2 | 4,024 | invasive breast cancer outcome |
| WDBC | tabular (clinical) | 4 | 569 | breast mass malignancy |
| ECG | 1-D signal | 4 | 3,000 | normal vs. abnormal heartbeat (PTB Diagnostic ECG) |
| MRI | 2-D image | 4 | 3,000 | tumor vs. no-tumor (brain MRI) |

Raw ECG waveforms and MRI images are far too high-dimensional to feed a 2–4 qubit circuit
directly, so each is reduced to a compact feature vector by a fixed, non-trainable classical
front-end before it ever reaches the quantum layer — 18 time-/frequency-domain statistics
per heartbeat, including Hjorth mobility/complexity descriptors (Hjorth, 1970;
`src/prepare_ecg.py`), and 30 texture/histogram/edge/shape features per MRI slice, including
Haralick GLCM texture features (Haralick, Shanmugam & Dinstein, 1973; `src/prepare_mri.py`).
This front-end is identical for every architecture compared in this study, so it can't bias
any comparison — though it is a fixed, hand-engineered feature extractor, not a learned
embedding, and that is a real limitation on how far these ECG/MRI results generalize to
end-to-end learned pipelines (see Limitations in the manuscript).

Every result is reported as mean ± standard deviation over **20 random seeds**, with 95%
confidence intervals, paired Wilcoxon signed-rank significance testing, Holm-Bonferroni
correction across every family of comparisons (30 tests: 6 comparison types × 5 datasets),
and rank-biserial effect sizes — not eyeballing single runs or a handful of seeds.

### Two leakage bugs, found and fixed

While tightening the statistics, we audited the pipeline for the two most common sources of
silently-optimistic results and found both were present:

- **Preprocessing leakage.** Feature normalization was originally fit on the *entire*
  dataset before the train/val/test split. Fixed so the `[-π, π]` scale is fit on the
  training partition only, then applied unchanged to validation and test (`src/data.py`).
- **Model-selection leakage.** The classical baseline's winning model was originally chosen
  by *test-set* AUC. Fixed to select by validation AUC, with test-set numbers reported only
  for the validation-selected winner (`src/classical_baseline.py`,
  `src/sample_efficiency.py`).

All headline numbers in this repository are post-fix. We also checked for **patient-level
leakage** — that no single patient/sample contributes rows to both a train and a test split
— which is not applicable here, as every one of the five datasets is one-row-per-patient.

### Stronger classical baselines and two independent controls

The classical ceiling is now the best (by validation AUC) of **seven** models: logistic
regression, random forest, gradient boosting, RBF-SVM, XGBoost, CatBoost, and a
parameter-matched MLP (hidden width solved so its parameter count matches MBR-Hybrid's,
`src/param_matching.py`) — not just the three original tree/linear baselines. The
matched-dimension quantum-vs-classical question is answered by **two independent controls**,
both sized to exactly match the quantum layer's output dimension and wired into the
identical residual connection, classical head, and training recipe: Random Fourier Features
(RFF) and a **frozen, random-weight MLP** (untrained nonlinear projection — `hybrid_model.py:
FrozenMLPLayer`).

### Verified against a real quantum emulator

Training uses [PennyLane](https://pennylane.ai)'s exact statevector simulator for speed, but
every trained quantum model in this study was independently re-executed on
[Atos myQLM](https://myqlm.github.io/) — building the identical circuit natively in
`qat.lang.AQASM` and `qat.core.Observable`, running it on myQLM's `CLinalg` statevector QPU
— and cross-checked against the training engine's own outputs. Across 1,000 cross-checked
test samples, the two agree to within `7×10⁻⁷` on every expectation value and produce
identical predictions 100% of the time (`src/myqlm_verify.py`).

### Finite-shot and calibrated-noise evaluation

Beyond the noiseless simulator, a subset of trained models (5 of the 20 seeds, 100
subsampled test points, for tractability) is re-evaluated under **1024-shot finite sampling**
and under a **calibrated depolarizing + SPAM noise model** at three hardware calibration
points taken directly from the base paper's own Table 2 (BASELINE / TARGET / DESIRED),
implemented via PennyLane's `default.mixed` density-matrix device
(`src/noise_calibration.py`, `src/noise_eval.py`). Across all five datasets, both
architectures lose at most ~0.02 AUC under the most pessimistic (BASELINE) calibration —
small and roughly symmetric between base and MBR-Hybrid, i.e. multi-basis readout does not
introduce a disproportionate noise penalty (Table 6, `table6_noise_robustness.csv`).

## 5. What we found

**The good news: MBR-Hybrid works, consistently.** It beats the reproduced base
architecture's test ROC-AUC on every one of the five datasets, every one of 20 seeds,
significant after Holm-Bonferroni correction (p_holm ≈ 5.7×10⁻⁵ on all five):

| Dataset | Base AUC | MBR-Hybrid AUC | Gain |
|---|---|---|---|
| GBSG | 0.664 ± 0.025 | 0.776 ± 0.012 | **+0.113** |
| SEER | 0.681 ± 0.012 | 0.849 ± 0.007 | **+0.169** |
| WDBC | 0.852 ± 0.013 | 0.988 ± 0.003 | **+0.136** |
| ECG  | 0.863 ± 0.008 | 0.944 ± 0.004 | **+0.082** |
| MRI  | 0.883 ± 0.011 | 0.970 ± 0.003 | **+0.087** |

**The honest news: this gain is not attributable to anything quantum-specific, and we
checked, hard.** Applying the MBR Diagnostic Protocol above:

- **Both matched-dimension classical controls land statistically indistinguishably from the
  real quantum layer, on every dataset.** After Holm-Bonferroni correction across all 30
  comparisons, MBR-Hybrid vs. RFF control and MBR-Hybrid vs. Frozen-MLP control are
  non-significant everywhere except one partial exception on WDBC (Frozen-MLP,
  p_holm ≈ 0.057 — borderline, not surviving correction). See `table4_significance_holm.csv`
  and the full comparison matrix in `results/figures/fig5_significance_heatmap.png`.
- **Sample-efficiency sweep.** Quantum feature maps are sometimes expected to generalize
  better than classical models from very little labeled data. Training both architectures
  on training sets shrunk from 5% to 100% of their original size (700 seed-level
  comparisons total), classical machine learning wins or ties the large majority of them,
  and on some datasets (e.g. SEER at small training fractions) classical wins with strong,
  Holm-significant effect sizes (`table5_sample_efficiency_holm.csv`).
- **Circuit expressibility is low.** Following Sim, Johnson & Aspuru-Guzik (2019), we
  measured each dataset's circuit expressibility (KL divergence of the fidelity distribution
  from Haar-random; lower is more expressive/closer to Haar). All five circuits sit at
  KL ≈ 0.03–0.08 — expressive relative to a maximally simple product-state circuit, but this
  alone does not translate into a classically-unmatched empirical advantage
  (`table_expressibility.csv`).
- **The quantum parameter share does not grow with qubit count.** Holding the classical head
  fixed and projecting the ansatz analytically from 2 to 32 qubits, the quantum layer's share
  of total trainable parameters grows only from 0.06% to 0.48% — the architecture stays
  overwhelmingly classical by parameter count at every scale tested
  (`table_scaling_projection.csv`).

**What this means:** the improvement is real and useful, but it comes from having more
output dimensions, a residual information path, and better-regularized training — not from
quantum entanglement or interference. This isn't a discouraging footnote; it's the actual
scientific contribution of this repository. Most published "hybrid QML beats/matches
classical" results don't run the matched-dimension controls that would answer this question,
and when you do run them, here, the quantum-specific claim doesn't survive contact with it.
We report this as **"no measurable quantum-specific advantage under the evaluated
conditions"** — a statement about this architecture, these datasets, and this qubit range,
not a universal claim about quantum machine learning — and we think the protocol above
should be standard practice. This repo ships everything needed to run it on your own
architecture.

### Resource costs (Table 7 / `table7_resource_costs.csv`)

MBR-Hybrid's classical head dominates the parameter count (thousands of classical
parameters vs. single digits of quantum ansatz parameters, consistent with the scaling
result above). Reported alongside trainable-parameter counts: measured training time,
batch and single-sample inference latency, an estimated parameter-shift circuit-evaluation
count if trained on real hardware instead of a simulator, and back-of-envelope real-hardware
wall-clock and energy projections (using a 100μs/shot execution-time assumption typical of
published superconducting-qubit timescales, 1024 shots/evaluation, and a ~20kW QC system
power draw vs. ~200W for the classical training workstation) — all explicitly labeled as
order-of-magnitude estimates from stated assumptions, not measurements. A noise-aware
training-cost estimate (parameter-shift evaluations costed at the benchmarked noisy
density-matrix simulation time rather than exact-statevector backprop) is also included.

## 6. Repository map

```
src/
  qlayer.py               quantum layer (PennyLane) — reproduces the base circuit exactly,
                           with a switch between single-Z and multi-basis measurement, plus
                           finite-shot and calibrated-noise forward passes
  myqlm_verify.py          rebuilds the identical circuit natively in myQLM and cross-checks it
  hybrid_model.py          the classical heads (plain, and BatchNorm+GELU+Dropout), the RFF
                           and frozen-random-MLP matched-dimension classical controls
  data.py                  loading, train/val/test split, train-only [-π,π] normalization,
                           PCA skip-feature construction
  train.py                 training loops (base architecture recipe, and MBR-Hybrid recipe)
  classical_baseline.py    LogReg / RandomForest / GBoost / RBF-SVM / XGBoost / CatBoost /
                           parameter-matched MLP ceiling, selected by validation AUC
  param_matching.py        solves for classical model sizes that match MBR-Hybrid's param count
  noise_calibration.py     hardware noise-calibration points (from the base paper's Table 2)
  noise_eval.py            finite-shot and calibrated-noise robustness evaluation
  expressibility.py        Sim et al. (2019) circuit expressibility (KL vs. Haar)
  scaling_projection.py    analytical qubit-count vs. parameter-share projection
  resource_costs.py        parameter counts, timing, real-hardware/energy projections
  stats_20seed.py          20-seed aggregation: means, 95% CIs, Holm-Bonferroni, effect sizes
  prepare_ecg.py            raw PTB ECG beats -> 18-feature vectors
  prepare_mri.py            raw brain MRI images -> 30-feature vectors
  run_all.py                headline battery: base vs MBR-Hybrid vs classical, 20 seeds,
                           myQLM-verified, + noise/shot robustness
  run_ablation.py           component ablation + both matched-dimension classical controls
  sample_efficiency.py      training-set-size sweep
  make_paper_figures.py     regenerates every figure in the paper from the raw results
  make_paper_docx.py        regenerates the full manuscript (results/paper/) from the raw results
  make_full_report.py       aggregates raw results into summary tables

data/datasets/             GBSG.csv, SEER.csv, WDBC.csv, ECG.csv, MRI.csv — ready-to-train
                           feature tables (raw Kaggle downloads are not vendored; see below)
results/raw/                every individual run's metrics (runs.csv, ablation.csv,
                           sample_efficiency.csv), 20 seeds x every configuration
results/*.csv               aggregated statistics: headline CIs, ablation CIs, significance
                           (Holm-Bonferroni), sample-efficiency significance, noise
                           robustness, resource costs, expressibility, scaling projection
results/figures/             the figures used in the paper, including the Table 4
                           significance heatmap
results/paper/               the full manuscript (docx)
results/logs/                full console logs of every experiment run
```

## 7. Reproducing this from scratch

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
python run_all.py                 # headline: base vs MBR-Hybrid vs classical, 20 seeds,
                                   #   myQLM-verified, + noise/shot robustness
python run_ablation.py             # component ablation + both matched-dimension controls
python sample_efficiency.py        # training-set-size sweep
python stats_20seed.py             # 95% CIs, Holm-Bonferroni significance, effect sizes
python expressibility.py           # circuit expressibility (KL vs. Haar)
python scaling_projection.py       # quantum parameter share vs. qubit count
python resource_costs.py           # params, timing, real-hardware/energy projections
python make_paper_figures.py       # regenerate figures from results/raw/
python make_full_report.py         # aggregate tables
```

Each script accepts an optional list of dataset names (`python run_all.py ECG MRI`) to rerun
a subset without disturbing the other datasets' results.

## 8. Attribution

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
- **Circuit expressibility methodology**: Sim, S., Johnson, P. D., & Aspuru-Guzik, A. (2019).
  *Expressibility and entangling capability of parameterized quantum circuits for hybrid
  quantum-classical algorithms.* Advanced Quantum Technologies, 2(12), 1900070.
- **ECG feature methodology**: Hjorth, B. (1970). *EEG analysis based on time domain
  properties.* Electroencephalography and Clinical Neurophysiology, 29(3), 306–310.
- **MRI feature methodology**: Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973).
  *Textural features for image classification.* IEEE Transactions on Systems, Man, and
  Cybernetics, SMC-3(6), 610–621.
- **ECG dataset**: PTB Diagnostic ECG Database, via the Kaggle "heartbeat" mirror
  (shayanfazeli/heartbeat), originally from Bousseljot et al., PhysioNet.
- **MRI dataset**: Brain Tumor MRI Dataset, Kaggle (masoudnickparvar/brain-tumor-mri-dataset).
- **Verification backend**: [Atos myQLM](https://myqlm.github.io/), substituted for the
  Qaptiva 802 appliance used in the original paper, which was not available for this study.

Full citation list, methodology, and every statistical test are in
[`results/paper/MBR_Hybrid_paper.docx`](results/paper/MBR_Hybrid_paper.docx).
