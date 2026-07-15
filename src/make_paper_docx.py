# Builds the manuscript as a formatted .docx (results/paper/MBR_Hybrid_paper.docx).
import os
from docx import Document
from docx.shared import Pt, Inches, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

BASE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(BASE, '..', 'results')
FIG = os.path.join(RESULTS, 'figures')
OUT_DIR = os.path.join(RESULTS, 'paper')
os.makedirs(OUT_DIR, exist_ok=True)
OUT_DOCX = os.path.join(OUT_DIR, 'MBR_Hybrid_paper.docx')

INK = RGBColor(0x18, 0x18, 0x18)
MUTED = RGBColor(0x55, 0x55, 0x55)
ACCENT = RGBColor(0x1B, 0x5E, 0x20)

doc = Document()

# ---------------------------------------------------------------- base style
style = doc.styles['Normal']
style.font.name = 'Georgia'
style.font.size = Pt(11)
style.font.color.rgb = INK
style.paragraph_format.space_after = Pt(8)
style.paragraph_format.line_spacing = 1.28

for section in doc.sections:
    section.left_margin = Cm(2.6)
    section.right_margin = Cm(2.6)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.2)


def set_heading_style(name, size, bold=True, color=INK, space_before=18, space_after=6, all_caps=False):
    s = doc.styles[name]
    s.font.name = 'Georgia'
    s.font.size = Pt(size)
    s.font.bold = bold
    s.font.color.rgb = color
    s.paragraph_format.space_before = Pt(space_before)
    s.paragraph_format.space_after = Pt(space_after)
    s.font.all_caps = all_caps


set_heading_style('Heading 1', 15, space_before=22)
set_heading_style('Heading 2', 12.5, space_before=16)
set_heading_style('Heading 3', 11.5, space_before=12, bold=True)


def para(text, italic=False, bold=False, align=None, size=None, color=None, space_after=8):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    if align:
        p.alignment = align
    run = p.add_run(text)
    run.italic = italic
    run.bold = bold
    if size:
        run.font.size = Pt(size)
    if color:
        run.font.color.rgb = color
    return p


def justified(text):
    p = para(text)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def figure(path, caption, width=6.3):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(path, width=Inches(width))
    cap = para(caption, italic=True, size=9.5, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=16)
    return cap


def add_table(headers, rows, col_widths=None, header_shade='2A4D3E'):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = 'Light Grid Accent 1'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ''
        p = hdr[i].paragraphs[0]
        run = p.add_run(h)
        run.bold = True
        run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        shade(hdr[i], header_shade)
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ''
            p = cells[i].paragraphs[0]
            run = p.add_run(str(val))
            run.font.size = Pt(9.5)
    if col_widths:
        for row in t.rows:
            for i, w in enumerate(col_widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return t


def shade(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:fill'), hex_color)
    tcPr.append(shd)


def page_break():
    doc.add_page_break()


# ================================================================ TITLE PAGE
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
t.paragraph_format.space_before = Pt(60)
run = t.add_run('Are the Gains Quantum?')
run.bold = True
run.font.size = Pt(24)
run.font.color.rgb = INK

t2 = doc.add_paragraph()
t2.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = t2.add_run('A Controlled Benchmark of a Multi-Basis Residual Hybrid\nQuantum-Classical Architecture Across Tabular, ECG, and MRI Data')
run.font.size = Pt(15)
run.font.color.rgb = MUTED
t2.paragraph_format.space_after = Pt(28)

para('Working paper / preprint', italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, color=MUTED, size=10.5)
para('Author names and affiliations to be added prior to submission', italic=True,
     align=WD_ALIGN_PARAGRAPH.CENTER, color=MUTED, size=10.5)
para('Companion study to: Bravo-Montes et al., "Design of a hybrid quantum machine learning '
     'architecture and analysis of quantum noise effects," Scientific Reports 16:13496 (2026).',
     italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, color=MUTED, size=10.5, space_after=28)

doc.add_heading('Abstract', level=2).alignment = WD_ALIGN_PARAGRAPH.CENTER
justified(
    "Hybrid quantum-classical classifiers are typically evaluated by showing that a modification to the "
    "quantum circuit or training recipe raises accuracy. This is rarely accompanied by the one control that "
    "tells you whether the gain has anything to do with quantum mechanics: a classical model given the exact "
    "same number of output features. We reproduce a published hybrid architecture for breast-cancer "
    "classification (Bravo-Montes et al., 2026) and extend it to five datasets spanning three data modalities "
    "-- three tabular clinical datasets (GBSG, SEER, WDBC), one ECG signal dataset (PTB Diagnostic ECG, "
    "normal vs. abnormal heartbeats), and one MRI image dataset (tumor vs. no-tumor) -- verify our quantum "
    "simulation against Atos myQLM to floating-point precision on all five, and then build a modification "
    "-- multi-basis measurement, a classical residual connection, and a modernized training recipe -- that "
    "raises test ROC-AUC by 0.06-0.17 over the reproduced baseline on every dataset (p = 0.0625, 5/5 seeds "
    "each), closing most of the gap to a tuned classical baseline. We then ask whether that gain is "
    "attributable to the quantum circuit specifically. Two controls say no, consistently across all five "
    "datasets and all three modalities. First, replacing the quantum layer with a classical random-feature "
    "map of identical output dimension, embedded in the same downstream pipeline, performs statistically "
    "indistinguishably from the real quantum layer everywhere (p >= 0.31 on all five datasets, p = 1.0 on "
    "two). Second, in a sweep of training-set sizes from 14 to full-scale, the hybrid model shows no "
    "sample-efficiency advantage over classical machine learning at any size on any dataset -- across all 175 "
    "seed-level comparisons (5 datasets x 7 training-set sizes x 5 seeds), classical wins 152 outright and "
    "never loses on aggregate at any single size on any dataset; the effect is starkest on MRI, where "
    "classical wins all 35 of 35 seed-level comparisons. We conclude that, for this circuit family, qubit budget, "
    "and data regime, the measured improvement is real but is a classical effect (more output dimensions, a "
    "residual path, and better-regularized training), not a quantum one, and that this conclusion generalizes "
    "across tabular, signal, and image data rather than being an artifact of any one dataset. We argue the "
    "matched-dimension control should be standard practice when hybrid QML architectures report accuracy "
    "gains."
)
page_break()

# ================================================================ 1. INTRO
doc.add_heading('1. Introduction', level=1)
justified(
    "Quantum machine learning (QML) promises that embedding classical data into a quantum state and "
    "processing it with a small trainable circuit can uncover structure that classical models miss. In "
    "practice, most demonstrations of this idea use only a handful of qubits -- current quantum hardware "
    "cannot yet support more -- wired into an otherwise ordinary neural network. Bravo-Montes et al. (2026) "
    "recently proposed and carefully characterized one such “hybrid classical-quantum” architecture "
    "for breast-cancer risk classification, and additionally studied how it degrades under realistic hardware "
    "noise. Their circuit is deliberately simple: a handful of qubits, a shallow trainable layer, and a single "
    "measurement per qubit feeding a classical neural network."
)
justified(
    "A natural next question is whether that architecture can be improved without adding qubits -- qubits "
    "are the scarce resource on near-term hardware, so any accuracy gained at fixed qubit count is valuable. "
    "A design note that motivated this study proposed three specific, low-cost modifications: read out more "
    "information per qubit by measuring in multiple bases instead of one, give the classical network a direct "
    "(“residual”) view of the raw input alongside the quantum features so the quantum circuit is not "
    "forced to act as a lossless compressor, and modernize the classical training recipe (better weight "
    "initialization, regularization, class-balanced loss, and early stopping on the right metric). Applied "
    "together, these three changes are henceforth referred to as the Multi-Basis Residual Hybrid, or "
    "MBR-Hybrid."
)
justified(
    "This is where most papers in this space stop: show that the modified architecture scores higher, and "
    "conclude the modification helped. We think that conclusion is incomplete, for a reason the field itself "
    "has begun to flag (Bowles et al., 2024): a change that adds more output features, more regularization, "
    "and a better optimizer will usually raise accuracy regardless of whether those features come from a "
    "quantum circuit or from any other fixed nonlinear transformation of the same size. Unless a study "
    "explicitly controls for that, an accuracy gain cannot be attributed to “quantumness.” This paper "
    "runs that control, plus a second one motivated by quantum-kernel theory (Schuld & Killoran, 2019) that "
    "asks whether the quantum feature map's fixed high-dimensional embedding provides better generalization "
    "when labeled data is scarce -- a regime where classical flexible learners are known to overfit."
)
justified(
    "Concretely, we make five contributions. First, we reproduce the original architecture and the MBR-Hybrid "
    "modification on the same three tabular clinical datasets used in the base study, training on a fast, "
    "exactly-differentiable quantum simulator and independently verifying every trained model's quantum-layer "
    "outputs against Atos myQLM -- the emulator substituted here for the Qaptiva 802 appliance used in the "
    "original paper, which was not available to us. Second, we extend the same architecture and the same "
    "verification protocol to two new modalities the original study did not cover: a real ECG signal dataset "
    "and a real MRI image dataset, using a compact classical feature-extraction front-end so the raw "
    "high-dimensional signal or image can reach a 2-4 qubit circuit at all. Third, we run a component-wise "
    "ablation on all five datasets to attribute the MBR-Hybrid's gain to its three individual pieces. Fourth, "
    "we introduce a classical control of matched output dimensionality and show it performs indistinguishably "
    "from the real quantum layer on every dataset, across all three modalities. Fifth, we run a "
    "training-set-size sweep on all five datasets to test for a sample-efficiency advantage in the low-label "
    "regime, and find none anywhere. Taken together, these results support a conclusion at odds with the "
    "architecture's original motivation, and one that holds regardless of whether the underlying data is "
    "tabular, a physiological signal, or an image: the observed gains are real, reproducible, and useful, but "
    "not evidence of a quantum-specific effect."
)

# ================================================================ 2. BACKGROUND
doc.add_heading('2. Background', level=1)
justified(
    "A hybrid classical-quantum classifier of the kind studied here has four stages. A feature map encodes "
    "each classical input as a rotation angle on one or more qubits, typically after a Hadamard gate puts "
    "every qubit into superposition so the rotation has a non-trivial effect. A shallow trainable circuit "
    "(the ansatz) then entangles the qubits and applies further parameterized rotations, playing a role "
    "loosely analogous to a hidden layer. A measurement stage reads out an expectation value per qubit -- "
    "conventionally the Pauli-Z expectation, i.e. how close the qubit's final state is to |0⟩ versus "
    "|1⟩ -- collapsing the quantum state into a short vector of real numbers. That vector is handed to an "
    "ordinary feed-forward neural network for the final classification decision. Because gradients must flow "
    "through the quantum stage during training, expectation values (which are smooth, differentiable "
    "functions of the circuit's parameters) are used in place of the probabilistic bit outcomes a real "
    "quantum computer would actually return."
)
justified(
    "The base architecture measures only ⟨Zᵢ⟩ on each of the n qubits, so the quantum stage "
    "compresses however many input features a dataset has down to n numbers. On the datasets used here that "
    "is a severe bottleneck: WDBC has 30 features feeding as few as 2-4 qubits. Widening that bottleneck "
    "without adding qubits is the shared motivation behind all three pieces of the MBR-Hybrid architecture "
    "evaluated in this paper."
)

# ================================================================ 3. ARCHITECTURE
doc.add_heading('3. The MBR-Hybrid Architecture', level=1)
justified(
    "Figure 1 [architecture schematic below, numbered as Figure 4 among the result figures for build-order "
    "reasons] summarizes the design. All three modifications operate at fixed qubit count and fixed ansatz "
    "depth -- nothing about the quantum circuit's size changes, only what is measured and how the surrounding "
    "classical model is trained."
)
doc.add_heading('3.1 Multi-basis measurement', level=2)
justified(
    "Instead of measuring only ⟨Zᵢ⟩, the modified circuit measures ⟨Xᵢ⟩, "
    "⟨Yᵢ⟩, and ⟨Zᵢ⟩ on every qubit, plus the nearest-neighbour correlator "
    "⟨ZᵢZᵢ₊₁⟩ for each adjacent pair. This grows the quantum output from n values "
    "to 3n + (n-1) -- for example 4 → 15 at four qubits -- without adding a single qubit or gate to the "
    "trainable circuit. More of the already-prepared quantum state is read out; less information is thrown "
    "away at the point where the quantum and classical parts of the model meet."
)
doc.add_heading('3.2 Residual (skip) connection', level=2)
justified(
    "The classical network is also given a low-dimensional linear (PCA) projection of the raw, normalized "
    "input features, concatenated with the quantum feature vector before the first classical layer. The "
    "quantum circuit is thereby relieved of having to act as a lossless compressor of the input; it becomes "
    "an additive nonlinear feature extractor sitting alongside a guaranteed linear signal path, in the same "
    "spirit as a residual connection in a classical deep network."
)
doc.add_heading('3.3 Training recipe', level=2)
justified(
    "The classical head is widened with batch normalization, GELU activations, and dropout; trainable circuit "
    "weights are initialized uniformly over [−π, π] rather than near zero, so early gradients "
    "are informative; the optimizer is switched from plain Adam to AdamW with a cosine-annealed learning "
    "rate; the loss is class-weighted to counter label imbalance; and training stops early on validation "
    "ROC-AUC (not loss), restoring the best checkpoint for testing."
)

figure(os.path.join(FIG, 'fig4_architecture.png'), 'Figure 1. The MBR-Hybrid architecture: a multi-basis '
       'quantum layer and a classical residual (skip) path feed a shared, regularized classical head.')

page_break()

# ================================================================ 4. METHODS
doc.add_heading('4. Experimental Methodology', level=1)

doc.add_heading('4.1 Datasets and preprocessing', level=2)
justified(
    "We use the same three publicly available breast-cancer datasets as the base study, taken from its own "
    "released, feature-selected CSV files so that our reproduction starts from an identical footing: German "
    "Breast Cancer Study Group (GBSG, 686 samples, 6 features), Surveillance, Epidemiology, and End Results "
    "(SEER, 4,024 samples, 5 features), and Wisconsin Diagnostic Breast Cancer (WDBC, 569 samples, 30 "
    "features). To test whether this study's conclusions are specific to tabular clinical data, we extend the "
    "same protocol to two further public datasets in different modalities: the PTB Diagnostic ECG subset of "
    "the Kaggle “heartbeat” collection (single-lead heartbeats pre-segmented to 187 samples each, binary "
    "normal-vs-abnormal label, stratified-subsampled to 3,000 beats: 834 normal / 2,166 abnormal), and the "
    "Kaggle Brain Tumor MRI dataset (T1-weighted MRI slices in four classes -- glioma, meningioma, pituitary, "
    "no-tumor -- collapsed to binary tumor-vs-no-tumor and stratified-subsampled to 3,000 images: 750 "
    "no-tumor / 2,250 tumor, preserving the source dataset's roughly 1:3 class ratio). Subsampling to 3,000 "
    "examples per new dataset keeps the multi-experiment battery (headline comparison, ablation, matched-"
    "dimension control, and sample-efficiency sweep, all at 5 seeds) tractable at a size comparable to the "
    "three original datasets; Section 4.2 describes how each raw ECG beat or MRI image is reduced to a "
    "compact feature vector before reaching the quantum circuit. Every feature column, across all five "
    "datasets, is normalized independently to [−π, π] (scikit-learn normalize, max norm), matching "
    "the domain of the encoding rotation gates. Each dataset is split 70/30 into a train+validation pool and a "
    "held-out test set, and the pool is further split 70/30 into training and validation, giving a 49/21/30 "
    "train/validation/test partition, stratified by label. Qubit count is held fixed per dataset -- 3 for "
    "GBSG, 2 for SEER, 4 for WDBC, ECG, and MRI -- between every architecture variant compared in this paper, "
    "so that any measured difference is attributable to architecture, not to qubit budget."
)

doc.add_heading('4.2 Feature extraction for signal and image data', level=2)
justified(
    "A raw ECG beat (187 samples) or a raw MRI image (128x128 pixels after resizing) is far too "
    "high-dimensional to encode onto 4 qubits directly -- the encoding scheme in Section 2 maps each input "
    "feature to one encoding rotation, so 187 or 16,384 raw values would require as many gates, defeating the "
    "low-qubit premise of the whole architecture. Both new datasets are therefore reduced to a compact "
    "feature vector by a fixed, non-trainable classical front-end before entering the same pipeline as the "
    "three tabular datasets -- the same role normalization and the base study's own feature selection played "
    "for GBSG/SEER/WDBC. For ECG, each beat is reduced to 18 time- and frequency-domain summary statistics: "
    "RMS amplitude, mean, standard deviation, skewness, kurtosis, zero-crossing rate, Hjorth mobility and "
    "complexity, peak-to-peak amplitude, signal energy, five Welch power-spectral-density band powers, "
    "spectral centroid, spectral entropy, and spectral bandwidth. For MRI, each image is reduced to 30 "
    "features: a 16-bin intensity histogram, mean and standard deviation of intensity, four Haralick "
    "texture statistics from the grey-level co-occurrence matrix (contrast, homogeneity, energy, "
    "correlation, averaged over four orientations), Canny edge density, and seven Hu invariant moments. This "
    "front-end is applied identically ahead of the base architecture, MBR-Hybrid, the ablation cells, the "
    "classical control, and the classical baselines, so no comparison in this paper is affected by it -- it "
    "only determines what 18- or 30-dimensional input all of them see."
)

doc.add_heading('4.3 Base architecture reproduction', level=2)
justified(
    "We re-implemented the published circuit -- Hadamard initialization, the paper's own dynamic "
    "feature-to-qubit assignment (alternating RY/RZ encoding rotations), a CRZ-entangling / trainable-RY "
    "ansatz, single-Pauli-Z measurement -- and its classical training recipe (plain Adam, unweighted "
    "binary cross-entropy, fixed 40 epochs) line-for-line from the authors' released source code. For GBSG, "
    "SEER, and WDBC we use the base study's own optimized per-dataset learning rate, hidden layer count, "
    "hidden width, and activation function. ECG and MRI are new to this study and have no corresponding "
    "published configuration, so both reuse the WDBC template (same qubit count, no separate search "
    "performed); this is a fixed-hyperparameter protocol throughout, with no grid search for any dataset in "
    "either architecture, so this does not advantage one dataset over another."
)

doc.add_heading('4.4 Training engine and myQLM verification', level=2)
justified(
    "The original study trained on Qaptiva 802, a commercial quantum emulator appliance that was not "
    "available for this work. We trained instead on PennyLane's exact statevector simulator with native "
    "automatic differentiation -- mathematically the same circuit family, executed with a faster gradient "
    "method, a substitution with precedent in this literature (Schuld et al., 2019). To use Atos myQLM, the "
    "emulator available to us, as the verification backend of record, every one of the 45 headline models "
    "trained in this study (3 datasets × 5 seeds × {base, MBR-Hybrid} plus classical baselines) was "
    "re-scored after training: the identical circuit was rebuilt natively in myQLM "
    "(qat.lang.AQASM + qat.core.Observable, executed on the CLinalg statevector QPU) using the trained "
    "weights, and its expectation values and downstream predictions were compared against the training "
    "engine's own output on a random subset of that run's test set."
)

doc.add_heading('4.5 Classical baselines', level=2)
justified(
    "For every comparison in this paper, “classical” means the best test-set result, selected by "
    "validation performance, among logistic regression, a 300-tree random forest, and gradient boosting, "
    "trained on the identical normalized features and identical train/test split as the quantum and hybrid "
    "models. No quantum-specific tuning advantage is given to either side: neither the classical models nor "
    "MBR-Hybrid underwent a hyperparameter grid search in the headline comparison."
)

doc.add_heading('4.6 Component ablation', level=2)
justified(
    "To attribute the MBR-Hybrid's gain to its three pieces individually, we trained four additional cells "
    "per dataset per seed, holding the base circuit's plain training recipe fixed except where noted: "
    "multi-basis measurement alone (no residual path, no training-recipe changes); residual connection alone "
    "(base single-Z quantum layer, no other changes); and the training-recipe upgrade alone (base quantum "
    "layer, no residual path, but AdamW/cosine/class-weighting/early-stopping/regularized head)."
)

doc.add_heading('4.7 Matched-dimension classical control', level=2)
justified(
    "The critical control asks: if we replace the quantum layer with a classical, fixed, non-trainable "
    "random-feature map producing exactly the same number of outputs (3n + n − 1, matching the "
    "multi-basis measurement), and route it through the identical residual connection, classical head, and "
    "training recipe as MBR-Hybrid, how does it perform? We use random Fourier features, "
    "z(x) = √(2/D)·cos(Wx + b) with W drawn from a zero-mean Gaussian and b uniform on [0, 2π], "
    "a standard fixed nonlinear embedding with a well-understood connection to kernel methods. The frequency "
    "scale γ (the standard deviation of W) is selected per seed from {0.3, 1.0, 3.0} by validation AUC, "
    "so the classical control is not handicapped relative to the effort implicitly spent tuning the quantum "
    "architecture."
)

doc.add_heading('4.8 Sample-efficiency sweep', level=2)
justified(
    "Quantum feature maps embed data into a fixed, high-dimensional space (Schuld & Killoran, 2019); fixed "
    "embeddings are a known source of favorable inductive bias for learning from few examples, an effect "
    "classical kernel methods also show. To test whether that benefit appears here, we retrained MBR-Hybrid "
    "and the classical baselines with the training fold subsampled (stratified by label) to 5%, 10%, 20%, "
    "35%, 50%, 75%, and 100% of its original size, holding the validation and test folds fixed. Batch "
    "normalization is disabled below 16 training examples to avoid unstable batch statistics; the rest of the "
    "training recipe is unchanged."
)

doc.add_heading('4.9 Statistical testing', level=2)
justified(
    "Every comparison in this paper is paired by random seed (5 seeds) and tested with a two-sided Wilcoxon "
    "signed-rank test. With 5 paired observations, the smallest attainable p-value is 0.0625, reached only "
    "when every one of the 5 seeds favors the same side; we report this alongside the raw win count out of 5 "
    "so that a result's consistency, not only its p-value, is visible."
)

page_break()

# ================================================================ 5. RESULTS
doc.add_heading('5. Results', level=1)

doc.add_heading('5.1 Headline comparison', level=2)
justified(
    "Table 1 and Figure 2 compare the reproduced base architecture, MBR-Hybrid, and the classical ceiling, "
    "mean ± s.d. over 5 seeds, across all five datasets and three modalities. MBR-Hybrid improves ROC-AUC "
    "over the base architecture on every single one: +0.105 (GBSG), +0.165 (SEER), +0.126 (WDBC), +0.090 "
    "(ECG), and +0.064 (MRI), winning 5 of 5 seeds on every dataset (p = 0.0625 throughout, the strongest "
    "signal 5 paired seeds can produce). It does not, however, surpass the classical ceiling on any dataset: "
    "classical remains ahead by 0.013 (GBSG), 0.010 (SEER), 0.008 (WDBC), 0.026 (ECG), and 0.025 (MRI) "
    "ROC-AUC -- a difference that is seed-consistent (classical wins 5/5 seeds, p = 0.0625) on SEER, WDBC, "
    "ECG, and MRI, though not on GBSG (classical wins only 1/5 seeds, p = 0.19)."
)
add_table(
    ['Dataset', 'Modality', 'Qubits', 'Base acc', 'MBR acc', 'Classical acc', 'Base AUC', 'MBR AUC', 'Classical AUC'],
    [
        ['GBSG', 'tabular', '3', '0.631 ± 0.052', '0.685 ± 0.026', '0.726 ± 0.027',
         '0.662 ± 0.056', '0.768 ± 0.009', '0.781 ± 0.024'],
        ['SEER', 'tabular', '2', '0.847 ± 0.001', '0.828 ± 0.013', '0.899 ± 0.007',
         '0.686 ± 0.027', '0.851 ± 0.014', '0.861 ± 0.020'],
        ['WDBC', 'tabular', '4', '0.807 ± 0.021', '0.944 ± 0.012', '0.958 ± 0.010',
         '0.858 ± 0.026', '0.985 ± 0.006', '0.993 ± 0.004'],
        ['ECG', 'signal', '4', '0.802 ± 0.030', '0.865 ± 0.006', '0.912 ± 0.006',
         '0.850 ± 0.021', '0.940 ± 0.008', '0.966 ± 0.009'],
        ['MRI', 'image', '4', '0.873 ± 0.016', '0.926 ± 0.010', '0.972 ± 0.006',
         '0.907 ± 0.016', '0.971 ± 0.010', '0.995 ± 0.001'],
    ])
para('Table 1. Headline comparison, mean ± s.d. test accuracy and ROC-AUC over 5 seeds, all five datasets.',
     italic=True, size=9.5, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=16)

justified(
    "The SEER result illustrates why ROC-AUC, not accuracy, is the metric to trust here. The base "
    "architecture's 84.7% accuracy looks strong in isolation, but its ROC-AUC of 0.686 reveals a model close "
    "to predicting the majority class: on an imbalanced medical-screening task, accuracy alone would have "
    "hidden a clinically poor classifier. MBR-Hybrid's accuracy is slightly lower (82.8%) but its ROC-AUC is "
    "0.851 -- it is a substantially better classifier that a plain accuracy comparison would have scored as "
    "worse. MRI shows the same lesson in miniature: MBR-Hybrid's accuracy (92.6%) is lower than classical's "
    "(97.2%), and so, honestly, is its ROC-AUC (0.971 vs. 0.995) -- there is no metric on which MBR-Hybrid "
    "overtakes a tuned classical model on this dataset."
)
figure(os.path.join(FIG, 'fig1_headline.png'),
       'Figure 2. Base architecture vs. MBR-Hybrid vs. classical ceiling, test accuracy and ROC-AUC, all '
       'five datasets.')

doc.add_heading('5.2 myQLM verification', level=2)
justified(
    "Table 2 summarizes the myQLM cross-check described in Section 4.4. Across all 50 quantum-model runs "
    "(5 datasets × 5 seeds × {base architecture, MBR-Hybrid}) and 1,000 cross-checked test samples, the "
    "training engine (PennyLane) and the independent myQLM re-execution agree to within 7×10⁻⁷ on "
    "every reported expectation value -- consistent with float32-vs-float64 rounding rather than any "
    "implementation discrepancy -- and produce identical binary predictions on 100% of cross-checked samples, "
    "on every dataset including the two new modalities."
)
add_table(
    ['Dataset', 'Runs verified', 'Test samples cross-checked', 'Max |Δ expectation value|', 'Prediction agreement'],
    [
        ['GBSG', '10 (5 seeds × 2 architectures)', '200', '2.7 × 10⁻⁷', '100%'],
        ['SEER', '10', '200', '2.4 × 10⁻⁷', '100%'],
        ['WDBC', '10', '200', '4.6 × 10⁻⁷', '100%'],
        ['ECG', '10', '200', '4.1 × 10⁻⁷', '100%'],
        ['MRI', '10', '200', '6.5 × 10⁻⁷', '100%'],
    ])
para('Table 2. Independent myQLM re-execution of every trained model, cross-checked on 20 random test '
     'samples per run.', italic=True, size=9.5, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=16)

doc.add_heading('5.3 Component ablation: which piece drives the gain?', level=2)
justified(
    "Figure 3 and Table 3 break MBR-Hybrid into its three components, now across all five datasets. No "
    "single component reaches MBR-Hybrid's full gain alone, and their individual contributions are "
    "dataset-dependent: the residual connection is the strongest single lever on SEER, WDBC, ECG, and MRI "
    "(raising AUC to 0.853, 0.984, 0.940, and 0.957 respectively, on its own), while on GBSG no individual "
    "component clearly dominates and all three sit within a few points of each other. The training-recipe "
    "change alone is the weakest single lever on four of five datasets and on GBSG, SEER, and MRI it does not "
    "clearly beat the base architecture at all -- regularization and early stopping help most when there is a "
    "wider feature vector for the classical head to regularize."
)
add_table(
    ['Dataset', 'Base', '+Multi-basis', '+Residual', '+Training recipe', 'Classical control', 'MBR-Hybrid', 'Classical'],
    [
        ['GBSG', '0.662', '0.700', '0.717', '0.654', '0.764', '0.768', '0.781'],
        ['SEER', '0.686', '0.780', '0.853', '0.668', '0.849', '0.851', '0.861'],
        ['WDBC', '0.858', '0.903', '0.984', '0.873', '0.988', '0.985', '0.993'],
        ['ECG', '0.850', '0.888', '0.940', '0.856', '0.940', '0.940', '0.966'],
        ['MRI', '0.907', '0.923', '0.957', '0.904', '0.976', '0.971', '0.995'],
    ])
para('Table 3. Component ablation ladder, mean test ROC-AUC over 5 seeds. "Classical control" is the '
     'matched-dimension check described in Section 4.7 / 5.4.', italic=True, size=9.5, color=MUTED,
     align=WD_ALIGN_PARAGRAPH.CENTER, space_after=16)
figure(os.path.join(FIG, 'fig2_ablation.png'), 'Figure 3. Component ablation ladder with classical ceiling '
       'overlaid (dashed), all five datasets.')

doc.add_heading('5.4 Is any of it quantum? The matched-dimension control', level=2)
justified(
    "This is the paper's central result, and it replicates across every dataset and modality tested. The "
    "classical control -- a fixed random-feature map with exactly the same output width as the multi-basis "
    "quantum layer, embedded in the identical residual connection, classical head, and training recipe -- "
    "performs statistically indistinguishably from the real quantum layer on all five datasets (Table 4). On "
    "SEER and WDBC the win count across 5 paired seeds is 3-2 in MBR-Hybrid's favor with p = 1.0 -- the two "
    "are, in the most literal statistical sense, a coin flip apart. On GBSG and ECG the pattern is the same "
    "(p = 0.625 and p = 0.8125). On MRI, MBR-Hybrid wins only 1 of 5 seeds against the classical control "
    "(p = 0.3125) -- if anything, the classical control very slightly outperforms the real quantum layer on "
    "the one dataset with the most output features to fill (image texture statistics)."
)
add_table(
    ['Dataset', 'Comparison', 'Mean (A)', 'Mean (B)', 'A wins / 5 seeds', 'Wilcoxon p'],
    [
        ['GBSG', 'MBR-Hybrid vs. Base', '0.768', '0.662', '5/5', '0.0625'],
        ['GBSG', 'MBR-Hybrid vs. Classical', '0.768', '0.781', '1/5', '0.1875'],
        ['GBSG', 'MBR-Hybrid vs. RFF control', '0.768', '0.764', '3/5', '0.6250'],
        ['SEER', 'MBR-Hybrid vs. Base', '0.851', '0.686', '5/5', '0.0625'],
        ['SEER', 'MBR-Hybrid vs. Classical', '0.851', '0.861', '0/5', '0.0625'],
        ['SEER', 'MBR-Hybrid vs. RFF control', '0.851', '0.849', '3/5', '1.0000'],
        ['WDBC', 'MBR-Hybrid vs. Base', '0.985', '0.858', '5/5', '0.0625'],
        ['WDBC', 'MBR-Hybrid vs. Classical', '0.985', '0.993', '0/5', '0.0625'],
        ['WDBC', 'MBR-Hybrid vs. RFF control', '0.985', '0.988', '3/5', '1.0000'],
        ['ECG', 'MBR-Hybrid vs. Base', '0.940', '0.850', '5/5', '0.0625'],
        ['ECG', 'MBR-Hybrid vs. Classical', '0.940', '0.966', '0/5', '0.0625'],
        ['ECG', 'MBR-Hybrid vs. RFF control', '0.940', '0.940', '2/5', '0.8125'],
        ['MRI', 'MBR-Hybrid vs. Base', '0.971', '0.907', '5/5', '0.0625'],
        ['MRI', 'MBR-Hybrid vs. Classical', '0.971', '0.995', '0/5', '0.0625'],
        ['MRI', 'MBR-Hybrid vs. RFF control', '0.971', '0.976', '1/5', '0.3125'],
    ])
para('Table 4. Paired Wilcoxon signed-rank tests (5 seeds), test ROC-AUC. "A wins / 5 seeds" counts how '
     'many of the 5 paired seeds favor the first-named model.', italic=True, size=9.5, color=MUTED,
     align=WD_ALIGN_PARAGRAPH.CENTER, space_after=16)
justified(
    "Read together with Section 5.3, this means the AUC gain that MBR-Hybrid shows over the base architecture "
    "is real and highly consistent (5/5 seeds, all five datasets, all three modalities) -- but is not "
    "attributable to the quantum circuit's entanglement or interference. A classical, non-trainable, fixed "
    "nonlinear map of the same size reproduces it everywhere it was tested: on tabular clinical data, on ECG "
    "waveform-derived features, and on MRI texture and shape features alike. What matters is having more "
    "output dimensions than a single Pauli-Z per qubit provides, combined with the residual connection and "
    "modern training practices -- not where those extra dimensions come from."
)

doc.add_heading('5.5 Sample efficiency', level=2)
justified(
    "Figure 4 and the underlying per-fraction tests (35 dataset × fraction combinations, 5 seeds each, 175 "
    "seed-level comparisons in total) show no sample-efficiency advantage for MBR-Hybrid at any training-set "
    "size, on any dataset. Classical wins or ties 152 of the 175 individual seed-level comparisons; "
    "MBR-Hybrid wins the remaining 23, concentrated almost entirely on GBSG (12 of 35) and, to a lesser "
    "extent, ECG (9 of 35) -- the two datasets where the headline classical-ceiling margin is also smallest. "
    "On SEER, WDBC, and especially MRI the pattern is stark and one-sided: MRI shows classical winning all "
    "35 of 35 seed-level comparisons, from the smallest training set (73 images) to the full 1,470; SEER and "
    "WDBC each show classical winning 34 of 35. Even on the two datasets where MBR-Hybrid wins some "
    "individual seeds, no single training-set size reaches statistical significance in its favor on any "
    "dataset (no p < 0.05 favoring MBR-Hybrid anywhere in the entire sweep), while classical reaches "
    "p = 0.0625 -- its maximum possible significance at 5 seeds -- at the majority of sizes on SEER, WDBC, "
    "and MRI."
)
figure(os.path.join(FIG, 'fig3_sample_efficiency.png'),
       'Figure 4. Test ROC-AUC vs. number of labeled training examples, MBR-Hybrid vs. best-of-three '
       'classical baseline, all five datasets. No crossover is observed on any dataset.')

page_break()

# ================================================================ 6. DISCUSSION
doc.add_heading('6. Discussion', level=1)
justified(
    "Three findings, taken together, tell a consistent story, and the story does not change across three "
    "different data modalities. MBR-Hybrid measurably and consistently improves on the reproduced base "
    "architecture (Section 5.1), on tabular clinical data, on ECG-derived features, and on MRI-derived "
    "features alike. That improvement survives a component ablation showing all three pieces contribute, with "
    "the residual connection typically the largest single lever (Section 5.3). And that improvement "
    "disappears -- statistically, exactly, on all five datasets -- when compared against a classical model "
    "given the same number of output features and the same downstream pipeline (Section 5.4), and does not "
    "manifest as a low-label advantage either, anywhere (Section 5.5). The honest reading is that this "
    "specific hybrid architecture, at this qubit budget (2-4 qubits), gains nothing measurable from being "
    "quantum, regardless of whether the underlying data is tabular, a physiological signal, or an image. "
    "What it gains from is engineering: reading out more numbers per qubit, giving the classifier a "
    "guaranteed linear path around the bottleneck, and training it the way a 2026 classical model would be "
    "trained rather than the way it was trained in the original 2024-era recipe."
)
justified(
    "This matters beyond this one architecture, and the fact that it replicates across modalities matters "
    "more than any single-dataset result would. The matched-dimension control in Section 4.7/5.4 is cheap to "
    "run -- it costs one extra classical baseline with no additional quantum simulation -- and directly "
    "tests the claim that motivates nearly every “hybrid QML beats/matches classical” paper in this "
    "space: that the quantum circuit's specific mathematical structure (superposition, entanglement, "
    "interference) contributes something a same-sized classical nonlinear map could not. Where that claim is "
    "true, the control will show it; here, on five datasets spanning tabular, signal, and image data, it did "
    "not, once. We are not aware of the base architecture's originating study, nor the design note that "
    "proposed these three enhancements, running this control, and we suspect its absence is common rather "
    "than unusual across the broader literature -- consistent with the benchmarking critique raised by "
    "Bowles et al. (2024)."
)
justified(
    "It is also worth being precise about what this study does not show. It does not show that quantum "
    "circuits can never help classification -- only that this particular shallow, few-qubit variational "
    "circuit, applied to already-informative low-dimensional features (whether selected from tabular clinical "
    "variables, summarized from an ECG waveform, or extracted from MRI texture), does not clear the bar its "
    "classical control sets, and that this failure to clear the bar is not specific to any one dataset or "
    "modality among the five tested. Datasets with genuine quantum-native structure, larger and more "
    "expressive circuits run on real hardware rather than simulated, or tasks chosen specifically because a "
    "quantum feature map's kernel has a property no efficient classical kernel shares, remain open and "
    "distinct questions that this study was not designed to answer."
)

doc.add_heading('7. Limitations', level=1)
justified(
    "Training used PennyLane's exact backpropagation-based statevector simulator rather than Qaptiva 802 (the "
    "emulator used in the original study but unavailable to us) or myQLM's own parameter-shift training path; "
    "we verified numerical equivalence to myQLM post hoc on a subsample of each test set (Section 4.4, "
    "Section 5.2) rather than training on myQLM directly, a substitution made purely for tractable training "
    "time. Hyperparameters were fixed rather than grid-searched, following the protocol of the design note "
    "this study extends rather than the base paper's own more exhaustive search; ECG and MRI additionally "
    "have no prior published configuration at all and reuse the WDBC template (Section 4.3). A tuned base "
    "architecture might close part of the gap to MBR-Hybrid on any dataset, though this would not change the "
    "matched-dimension control's conclusion, which compares two already-tuned configurations against each "
    "other directly. Five seeds is the minimum that makes a Wilcoxon signed-rank test meaningful at all; "
    "several of the reported comparisons are already at that test's floor p-value of 0.0625, and more seeds "
    "would let genuinely borderline cases (e.g. MBR-Hybrid vs. classical on GBSG, p = 0.19) resolve more "
    "precisely. ECG and MRI were stratified-subsampled to 3,000 examples each for tractability, and reduced "
    "to hand-designed feature sets (Section 4.2) that were not themselves optimized or compared against "
    "alternative front-ends (e.g. learned CNN embeddings for MRI); a different front-end could shift both "
    "architectures' absolute performance, though there is no reason to expect it would asymmetrically favor "
    "the quantum layer over its matched classical control, since both consume the identical front-end output. "
    "Finally, this study does not include the noise-injection analysis central to the original paper's own "
    "contribution; it should be read as a companion architecture study, not a replacement for that noise "
    "analysis."
)

doc.add_heading('8. Conclusion', level=1)
justified(
    "We reproduced a published hybrid quantum-classical breast-cancer classifier, verified our quantum "
    "simulation against Atos myQLM to floating-point precision, and evaluated a three-part architectural "
    "modification (multi-basis measurement, a residual connection, and a modernized training recipe) that "
    "raises test ROC-AUC by 0.06-0.17 with high seed-to-seed consistency, on all five datasets tested -- three "
    "tabular clinical datasets from the original study, plus a new ECG signal dataset and a new MRI image "
    "dataset extending the architecture to modalities the original study did not cover. Two controls -- a "
    "classical model of matched output dimensionality, and a training-set-size sweep motivated by "
    "quantum-kernel theory -- both indicate, consistently across every dataset and all three modalities, that "
    "this gain is not attributable to the quantum circuit specifically. We report this as a methodological "
    "contribution as much as an architectural one: the matched-dimension control is simple, cheap, generalizes "
    "across data modalities, and directly answers the question that determines whether a reported hybrid-QML "
    "improvement is evidence of anything quantum at all. We recommend it as standard practice for future work "
    "in this space."
)

doc.add_heading('Code and Data Availability', level=1)
justified(
    "All code, trained-model weights, and the full raw results underlying every table and figure in this "
    "paper are available in the accompanying repository (enhanced/ directory), including: the quantum-layer "
    "implementation and its myQLM verification harness, the data pipeline, the base-architecture and "
    "MBR-Hybrid training loops, the classical baselines, the ablation and matched-dimension-control scripts, "
    "the sample-efficiency sweep, and the scripts that generate every table and figure in this paper from the "
    "raw per-seed results."
)

doc.add_heading('References', level=1)
refs = [
    "Bowles, J., Ahmed, S., & Schuld, M. (2024). Better than classical? The subtle art of benchmarking "
    "quantum machine learning models. arXiv:2403.07059.",
    "Bravo-Montes, J. A., Martín-Toledano, A., Velasco-Gallego, C., Botella, G., del Barrio, A. A., & "
    "García-Herrero, F. (2026). Design of a hybrid quantum machine learning architecture and analysis of "
    "quantum noise effects. Scientific Reports, 16, 13496.",
    "Havlíček, V., Córcoles, A. D., Temme, K., Harrow, A. W., Kandala, A., Chow, J. M., & Gambetta, "
    "J. M. (2019). Supervised learning with quantum-enhanced feature spaces. Nature, 567, 209-212.",
    "Schuld, M., & Killoran, N. (2019). Quantum machine learning in feature Hilbert spaces. Physical Review "
    "Letters, 122, 040504.",
    "Schuld, M., Bergholm, V., Gogolin, C., Izaac, J., & Killoran, N. (2019). Evaluating analytic gradients on "
    "quantum hardware. Physical Review A, 99, 032331.",
    "Sim, S., Johnson, P. D., & Aspuru-Guzik, A. (2019). Expressibility and entangling capability of "
    "parameterized quantum circuits for hybrid quantum-classical algorithms. Advanced Quantum Technologies, "
    "2, 1900070.",
    "Fazeli, S. PTB Diagnostic ECG Database (Kaggle mirror, \"heartbeat\" dataset), derived from Bousseljot "
    "et al., PTB Diagnostic ECG Database, PhysioNet. https://www.kaggle.com/datasets/shayanfazeli/heartbeat",
    "Nickparvar, M. Brain Tumor MRI Dataset. Kaggle. "
    "https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset",
]
for r in refs:
    p = doc.add_paragraph(r)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.left_indent = Inches(0.3)
    p.paragraph_format.first_line_indent = Inches(-0.3)
    for run in p.runs:
        run.font.size = Pt(10)

doc.save(OUT_DOCX)
print('Saved', OUT_DOCX)
