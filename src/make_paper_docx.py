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
REPO_URL = 'https://github.com/Hasnain4236/Multi-Basis-Residual-Hybrid-quantum-classical-architecture'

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


def add_hyperlink(paragraph, url, text, color='1155CC', underline=True, size=None, italic=False):
    part = paragraph.part
    r_id = part.relate_to(url, 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink',
                           is_external=True)
    hyperlink = OxmlElement('w:hyperlink')
    hyperlink.set(qn('r:id'), r_id)
    new_run = OxmlElement('w:r')
    rPr = OxmlElement('w:rPr')
    if color:
        c = OxmlElement('w:color')
        c.set(qn('w:val'), color)
        rPr.append(c)
    if underline:
        u = OxmlElement('w:u')
        u.set(qn('w:val'), 'single')
        rPr.append(u)
    if size:
        sz = OxmlElement('w:sz')
        sz.set(qn('w:val'), str(int(size * 2)))
        rPr.append(sz)
    if italic:
        rPr.append(OxmlElement('w:i'))
    new_run.append(rPr)
    t = OxmlElement('w:t')
    t.text = text
    new_run.append(t)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)
    return hyperlink


def page_break():
    doc.add_page_break()


# ================================================================ TITLE PAGE
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
t.paragraph_format.space_before = Pt(60)
run = t.add_run('Quantum or Engineering?')
run.bold = True
run.font.size = Pt(24)
run.font.color.rgb = INK

t2 = doc.add_paragraph()
t2.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = t2.add_run('A Controlled Benchmark of Multi-Basis Residual Hybrid\nQuantum-Classical Architectures Across Clinical, Signal, and Image Data')
run.font.size = Pt(15)
run.font.color.rgb = MUTED
t2.paragraph_format.space_after = Pt(28)

para('Working paper / preprint -- Revision 2', italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, color=MUTED, size=10.5)
para('Author names and affiliations to be added prior to submission', italic=True,
     align=WD_ALIGN_PARAGRAPH.CENTER, color=MUTED, size=10.5)
para('Companion study to: Bravo-Montes et al., "Design of a hybrid quantum machine learning '
     'architecture and analysis of quantum noise effects," Scientific Reports 16:13496 (2026).',
     italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, color=MUTED, size=10.5)

repo_p = doc.add_paragraph()
repo_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
repo_p.paragraph_format.space_after = Pt(28)
run = repo_p.add_run('Code, data, and reproducibility materials: ')
run.italic = True
run.font.size = Pt(10.5)
run.font.color.rgb = MUTED
add_hyperlink(repo_p, REPO_URL, REPO_URL, size=10.5, italic=True)

doc.add_heading('Abstract', level=2).alignment = WD_ALIGN_PARAGRAPH.CENTER
justified(
    "Hybrid QML architectures are typically evaluated by showing accuracy gains, but without controls that "
    "determine whether those gains are quantum-specific. We propose three diagnostic checks -- "
    "matched-dimension classical controls, leakage-audited preprocessing and model selection, and "
    "seed-adequate significance testing -- and demonstrate their necessity by applying them to a recently "
    "published hybrid quantum-classical breast-cancer classifier (Bravo-Montes et al., 2026). We reproduce "
    "the base architecture, fix two train/test leaks present in its own described protocol (whole-dataset "
    "feature normalization; classical baselines selected by test-set rather than validation score), and "
    "extend the study to five datasets across three modalities (three tabular clinical datasets, one ECG "
    "signal dataset, one MRI image dataset), verifying our quantum simulation against Atos myQLM (200 "
    "trained models, 4,000 cross-checked test samples). A three-part modification -- multi-basis "
    "measurement, a residual connection, and a modernized training recipe (jointly, MBR-Hybrid) -- "
    "significantly improves ROC-AUC over the base architecture on every dataset (20/20 seeds, p_holm<0.001, "
    "rank-biserial r=1.0). Applying the three checks changes the picture substantially: after the leakage "
    "fixes, an expanded seven-model classical baseline is significantly ahead of MBR-Hybrid on only two of "
    "five datasets (previously five of five, before the fixes); and against two independent "
    "matched-dimension controls (random Fourier features, a frozen random-weight MLP), MBR-Hybrid is "
    "statistically indistinguishable on four of five datasets, with one control significantly outperforming "
    "the real quantum layer on the fifth (p_holm=0.005). A 700-comparison training-set-size sweep finds no "
    "regime where the hybrid model has a significant sample-efficiency advantage. Post hoc evaluation under "
    "finite-shot sampling and the base paper's own calibrated hardware noise shows comparable degradation "
    "for both architectures, and resource accounting (parameter counts; measurement, time, and energy costs "
    "projected to real hardware) shows the quantum ansatz contributes under 0.2% of MBR-Hybrid's trainable "
    "parameters. We report no measurable quantum-specific advantage under the evaluated conditions, and "
    "offer the three checks as a reusable protocol -- the MBR Diagnostic Protocol -- for the field."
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
    "conclude the modification helped. We think that conclusion is incomplete for reasons the field itself "
    "has begun to flag (Bowles et al., 2024). First, a change that adds more output features, more "
    "regularization, and a better optimizer will usually raise accuracy regardless of whether those features "
    "come from a quantum circuit or from any other fixed nonlinear transformation of the same size -- unless "
    "a study explicitly controls for that, an accuracy gain cannot be attributed to “quantumness.” "
    "Second, comparisons against classical baselines are only as trustworthy as the protocol that produced "
    "them: selecting the best of several classical models by test-set score, or normalizing features using "
    "statistics computed over the whole dataset before splitting, both quietly inflate or distort whichever "
    "side of the comparison they touch. Third, five seeds -- a common budget in this literature -- cannot "
    "reach conventional statistical significance for a paired non-parametric test no matter how consistent "
    "the effect is. This paper addresses all three: a matched-dimension control (two of them, independently), "
    "leakage-audited preprocessing and model selection, and twenty seeds with Holm-Bonferroni-corrected "
    "significance testing and effect sizes."
)
justified(
    "Concretely, we make seven contributions. First, we reproduce the original architecture and the "
    "MBR-Hybrid modification on the same three tabular clinical datasets used in the base study, training on "
    "a fast, exactly-differentiable quantum simulator and independently verifying every trained model's "
    "quantum-layer outputs against Atos myQLM -- the emulator substituted here for the Qaptiva 802 appliance "
    "used in the original paper, which was not available to us. Second, we extend the same architecture and "
    "verification protocol to two new modalities the original study did not cover: a real ECG signal dataset "
    "and a real MRI image dataset. Third, we identify and fix two train/test leakage patterns -- one in "
    "feature normalization, one in classical-model selection -- present in the base study's own described "
    "protocol and in an earlier version of this study, and report their measured impact. Fourth, we expand "
    "the classical baseline from three models to seven (adding RBF-SVM, XGBoost, CatBoost, and a "
    "parameter-matched MLP), selected by validation rather than test performance. Fifth, we introduce two "
    "independent classical controls of matched output dimensionality (random Fourier features and a frozen "
    "random-weight MLP) and show neither is reliably beaten by the real quantum layer. Sixth, we re-score "
    "every trained quantum model under finite-shot sampling and the base paper's own calibrated hardware-noise "
    "levels, connecting this architecture study back to the base paper's central noise contribution. Seventh, "
    "we report parameter counts, training/inference time, and the real-hardware measurement-cost multiplier "
    "of multi-basis readout. Taken together, these results support a conclusion at odds with the "
    "architecture's original motivation: the observed gains are real, reproducible, and useful, but we find "
    "no measurable quantum-specific advantage under the conditions evaluated here."
)

# ---- MBR Diagnostic Protocol callout box ----
box_table = doc.add_table(rows=1, cols=1)
box_table.alignment = WD_TABLE_ALIGNMENT.CENTER
cell = box_table.rows[0].cells[0]
shade(cell, 'EEF3EE')
cell.width = Inches(6.3)
p0 = cell.paragraphs[0]
p0.paragraph_format.space_before = Pt(8)
r0 = p0.add_run('The MBR Diagnostic Protocol')
r0.bold = True
r0.font.size = Pt(11.5)
r0.font.color.rgb = RGBColor(0x1B, 0x5E, 0x20)
items = [
    ('1. Matched-dimension classical control(s).', 'Replace the quantum layer with a classical, fixed, '
     'non-trainable nonlinear map of the exact same output dimension, routed through an identical '
     'downstream pipeline. Use more than one, with structurally different nonlinearities, if possible '
     '(Section 4.7).'),
    ('2. Leakage-audited preprocessing and model selection.', 'Fit every normalization/PCA/feature-selection '
     'step on the training fold only; select among classical baseline candidates by validation score, never '
     'by test score (Section 4.1.1-4.1.2).'),
    ('3. Seed-adequate significance testing.', 'Use enough random seeds that your paired test can actually '
     'reach conventional significance (n=20 clears this for Wilcoxon signed-rank; n=5 cannot, regardless of '
     'effect size), report effect sizes alongside p-values, and correct for multiple comparisons within each '
     'family of tests (Section 4.11).'),
]
for label, body in items:
    pp = cell.add_paragraph()
    pp.paragraph_format.space_after = Pt(6)
    rl = pp.add_run(label + ' ')
    rl.bold = True
    rl.font.size = Pt(10)
    rb = pp.add_run(body)
    rb.font.size = Pt(10)
cell.paragraphs[-1].paragraph_format.space_after = Pt(8)
doc.add_paragraph().paragraph_format.space_after = Pt(4)
para('We apply all three to a single published architecture in this paper; we offer them as a reusable '
     'checklist for any hybrid QML study reporting an accuracy gain, not as claims specific to MBR-Hybrid.',
     italic=True, size=9.5, color=MUTED, space_after=16)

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
    "Figure 1 (numbered as Figure 4 among the result figures, for build-order reasons) summarizes the "
    "design. All three modifications operate at fixed qubit count and fixed ansatz depth -- nothing about "
    "the quantum circuit's size changes, only what is measured and how the surrounding classical model is "
    "trained."
)
doc.add_heading('3.1 Multi-basis measurement', level=2)
justified(
    "Instead of measuring only ⟨Zᵢ⟩, the modified circuit measures ⟨Xᵢ⟩, "
    "⟨Yᵢ⟩, and ⟨Zᵢ⟩ on every qubit, plus the nearest-neighbour correlator "
    "⟨ZᵢZᵢ₊₁⟩ for each adjacent pair. This grows the quantum output from n values "
    "to 3n + (n-1) -- for example 4 → 15 at four qubits -- without adding a single qubit or gate to the "
    "trainable circuit. More of the already-prepared quantum state is read out; less information is thrown "
    "away at the point where the quantum and classical parts of the model meet. On real hardware this is not "
    "free: X, Y, and Z are non-commuting observables that cannot be read out from a single circuit execution, "
    "so measuring all three requires three separate measurement settings (basis rotations) instead of one "
    "-- the neighbour correlators ⟨ZᵢZᵢ₊₁⟩ are diagonal in the same computational basis as "
    "⟨Zᵢ⟩ and are read out together with it at no extra cost, so the real multiplier is a flat 3x "
    "(three measurement settings vs. one), not the 15/4=3.75x the raw observable count at four qubits would "
    "naively suggest (Section 5.7)."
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
    "weights are initialized uniformly over [−π, π] rather than near zero, so early gradients are "
    "informative; the optimizer is switched from plain Adam to AdamW with a cosine-annealed learning rate; "
    "the loss is class-weighted to counter label imbalance; and training stops early on validation ROC-AUC "
    "(not loss), restoring the best checkpoint for testing."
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
    "no-tumor / 2,250 tumor, preserving the source dataset's roughly 1:3 class ratio). Section 4.2 describes "
    "how each raw ECG beat or MRI image is reduced to a compact feature vector before reaching the quantum "
    "circuit. Each dataset is split 70/30 into a train+validation pool and a held-out test set, and the pool "
    "is further split 70/30 into training and validation, giving a 49/21/30 train/validation/test partition, "
    "stratified by label. Qubit count is held fixed per dataset -- 3 for GBSG, 2 for SEER, 4 for WDBC, ECG, "
    "and MRI -- between every architecture variant compared in this paper, so that any measured difference is "
    "attributable to architecture, not to qubit budget."
)
doc.add_heading('4.1.1 A leakage fix: normalization fit on the training fold only', level=3)
justified(
    "The base study's described preprocessing normalizes each feature column to [−π, π] using the "
    "per-column maximum absolute value computed over the whole dataset, before the train/test split is "
    "performed. An earlier version of this study replicated that protocol faithfully for fair comparison; we "
    "flag it here as a mild train/test leak -- the scale factor applied to the test set is influenced by the "
    "test set's own values -- and fix it: features are now split first (on raw, unnormalized values), and "
    "the max-abs scale factor is fit on the training fold only, then applied unchanged to validation and "
    "test. This is the only methodological change from the base paper's described protocol; the 70/30/49/21 "
    "split structure itself is unchanged. The practical impact on any individual reported metric is small "
    "(the leak is a single scale factor per feature column, not a source of substantial signal), consistent "
    "with results before and after the fix telling the same qualitative story (Section 6)."
)
doc.add_heading('4.1.2 A second leak: classical model selection on the test set', level=3)
justified(
    "A related issue affects how the classical baseline is constructed. Selecting the best-performing model "
    "among several classical candidates by their own test-set score -- as an earlier version of this study "
    "did -- is itself a form of test-set leakage: it is implicit model selection on the evaluation set, which "
    "optimistically biases the reported \"classical ceiling\" upward. Every classical result in this paper "
    "now selects among candidate models using validation-set AUC only, and reports the test-set performance "
    "of that validation-selected model. As Section 5.1 shows, this fix measurably changes the size of the "
    "gap between MBR-Hybrid and the classical ceiling on several datasets -- a concrete illustration of why "
    "this check matters."
)

doc.add_heading('4.2 Feature extraction for signal and image data', level=2)
justified(
    "A raw ECG beat (187 samples) or a raw MRI image (128x128 pixels after resizing) is far too "
    "high-dimensional to encode onto 4 qubits directly -- the encoding scheme in Section 2 maps each input "
    "feature to one encoding rotation, so 187 or 16,384 raw values would require as many gates, defeating the "
    "low-qubit premise of the whole architecture. Both new datasets are therefore reduced to a compact "
    "feature vector by a fixed, non-trainable classical front-end before entering the same pipeline as the "
    "three tabular datasets. For ECG, each beat is reduced to 18 time- and frequency-domain summary "
    "statistics: RMS amplitude, mean, standard deviation, skewness, kurtosis, zero-crossing rate, Hjorth "
    "mobility and complexity, peak-to-peak amplitude, signal energy, five Welch power-spectral-density band "
    "powers, spectral centroid, spectral entropy, and spectral bandwidth. For MRI, each image is reduced to "
    "30 features: a 16-bin intensity histogram, mean and standard deviation of intensity, four Haralick "
    "texture statistics from the grey-level co-occurrence matrix, Canny edge density, and seven Hu invariant "
    "moments. This front-end is applied identically ahead of the base architecture, MBR-Hybrid, the ablation "
    "cells, every classical control, and every classical baseline, so no comparison in this paper is affected "
    "by it -- it only determines what 18- or 30-dimensional input all of them see."
)
justified(
    "These are not arbitrary feature choices. Hjorth parameters (mobility and complexity) are a standard "
    "time-domain descriptor of biomedical time series, originally introduced for EEG and widely applied to "
    "ECG signal characterization since (Hjorth, 1970); Haralick texture features from the grey-level "
    "co-occurrence matrix are a standard descriptor for medical image texture, including tumor "
    "classification, since their original introduction for general image classification (Haralick, "
    "Shanmugam & Dinstein, 1973). We use both as established, off-the-shelf descriptors rather than as "
    "features tuned for this study. A learned front-end (e.g. a CNN embedding for MRI, or a learned "
    "waveform encoder for ECG) would likely shift both architectures' absolute performance, and we do not "
    "claim these hand-designed features are optimal -- only that they are standard, and that the "
    "matched-dimension control (Section 4.7) would still apply under a different front-end, since every "
    "architecture and control compared in this paper consumes the identical front-end output (Section 7)."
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
    "emulator available to us, as the verification backend of record, every one of the 200 quantum-model runs "
    "trained in this study (5 datasets × 20 seeds × {base architecture, MBR-Hybrid}; classical baselines have "
    "no quantum layer to verify) was re-scored after training: the identical circuit was rebuilt natively in "
    "myQLM (qat.lang.AQASM + qat.core.Observable, executed on the CLinalg statevector QPU) using the trained "
    "weights, and its expectation values and downstream predictions were compared against the training "
    "engine's own output on a random subset of that run's test set."
)

doc.add_heading('4.5 Classical baselines', level=2)
justified(
    "For every comparison in this paper, \"classical\" means the test-set result of whichever candidate "
    "scores best on the validation set (Section 4.1.2), among seven models trained on the identical "
    "normalized features and identical train/validation/test split as the quantum and hybrid models: "
    "logistic regression, a 300-tree random forest, gradient boosting, an RBF-kernel SVM (ranked by decision "
    "function rather than calibrated probability, avoiding SVC's expensive internal probability-calibration "
    "cross-validation), XGBoost, CatBoost, and a parameter-matched MLP. The parameter-matched MLP is a "
    "single-hidden-layer classical network whose hidden width is chosen so its total trainable parameter "
    "count approximately equals MBR-Hybrid's own total trainable parameter count for that dataset (quantum "
    "ansatz plus classical head, counted directly from the instantiated model, Section 5.7) -- a direct "
    "answer to \"can an equally-sized, fully classical, end-to-end-trained network do this,\" distinct from "
    "the fixed/frozen matched-dimension controls in Section 4.7. No quantum-specific tuning advantage is "
    "given to either side: none of the classical models, MBR-Hybrid, or the base architecture underwent a "
    "hyperparameter grid search in the headline comparison."
)

doc.add_heading('4.6 Component ablation', level=2)
justified(
    "To attribute the MBR-Hybrid's gain to its three pieces individually, we trained three additional cells "
    "per dataset per seed, holding the base circuit's plain training recipe fixed except where noted: "
    "multi-basis measurement alone (no residual path, no training-recipe changes); residual connection alone "
    "(base single-Z quantum layer, no other changes); and the training-recipe upgrade alone (base quantum "
    "layer, no residual path, but AdamW/cosine/class-weighting/early-stopping/regularized head)."
)

doc.add_heading('4.7 Matched-dimension classical controls', level=2)
justified(
    "The central question this paper asks is: if we replace the quantum layer with a classical, fixed, "
    "non-trainable nonlinear map producing exactly the same number of outputs (3n + n − 1, matching the "
    "multi-basis measurement), and route it through the identical residual connection, classical head, and "
    "training recipe as MBR-Hybrid, how does it perform? We use two independent such controls, so the "
    "finding does not rest on one particular choice of nonlinearity. The first, random Fourier features "
    "(RFF), computes z(x) = √(2/D)·cos(Wx + b) with W drawn from a zero-mean Gaussian and b uniform on "
    "[0, 2π] -- a standard fixed embedding with a well-understood connection to kernel methods, and the "
    "nonlinearity closest in spirit to the RY/RZ encoding's trigonometric structure. Its frequency scale "
    "γ (the standard deviation of W) is selected per seed from {0.3, 1.0, 3.0} by validation AUC. The "
    "second, a frozen random-weight MLP, computes a generic random nonlinear projection (Linear → tanh → "
    "Linear, both layers fixed at initialization, never trained) with no special relationship to the quantum "
    "circuit's structure at all; its hidden width is selected per seed from {16, 32, 64} by validation AUC. "
    "Where RFF asks \"does a cosine-based fixed feature map of the right size reproduce the gain,\" the "
    "frozen MLP asks the same question with a structurally unrelated nonlinearity -- agreement between the "
    "two rules out the finding being an artifact of RFF's particular functional form."
)

doc.add_heading('4.8 Sample-efficiency sweep', level=2)
justified(
    "Quantum feature maps embed data into a fixed, high-dimensional space (Schuld & Killoran, 2019); fixed "
    "embeddings are a known source of favorable inductive bias for learning from few examples, an effect "
    "classical kernel methods also show. To test whether that benefit appears here, we retrained MBR-Hybrid "
    "and a 3-model classical baseline (logistic regression, random forest, gradient boosting -- kept smaller "
    "than the 7-model headline baseline for tractability across the 700-comparison sweep) with the training "
    "fold subsampled (stratified by label) to 5%, 10%, 20%, 35%, 50%, 75%, and 100% of its original size, "
    "holding the validation and test folds fixed. Classical model selection here also uses validation AUC "
    "(Section 4.1.2), computed on the full, non-subsampled validation fold at every training-set size. Batch "
    "normalization is disabled below 16 training examples to avoid unstable batch statistics; the rest of the "
    "training recipe is unchanged."
)

doc.add_heading('4.9 Noise-robustness evaluation', level=2)
justified(
    "The base paper's central contribution is characterizing how hybrid quantum classifiers degrade under "
    "realistic hardware noise. This study's training remains exact and noiseless throughout (Section 4.4) "
    "for tractability, but to connect the architecture comparison back to that contribution, every trained "
    "model is additionally re-scored, post hoc, under two independent noise sources, using the SAME trained "
    "weights (no retraining): finite-shot sampling, and calibrated hardware noise. Finite-shot sampling "
    "replaces exact expectation values with empirical estimates from 1,024 measurement shots (a standard "
    "NISQ-realistic shot budget), computed directly via PennyLane's shot-based simulation. Calibrated noise "
    "reproduces the base paper's own SPAM-plus-depolarizing noise model at its three published calibration "
    "levels (BASELINE, TARGET, DESIRED; Table 2 of the base paper), via PennyLane's default.mixed "
    "density-matrix device: a per-qubit bit-flip before Hadamard initialization (state-preparation error), a "
    "depolarizing channel after every single-qubit gate (single-qubit gate error), a depolarizing channel "
    "applied to both qubits after every CRZ gate (two-qubit gate error -- a standard gate-level approximation "
    "to the full two-qubit depolarizing channel), and a per-qubit bit-flip immediately before measurement "
    "(measurement error). Both evaluations are run on a stratified subsample of 100 test examples per run "
    "(matching the precedent set by the myQLM verification step, Section 4.4) and on 5 of the 20 already-"
    "trained seeds -- both scoped for tractability given noisy/shot simulation's substantially higher "
    "per-circuit cost than exact statevector simulation, and reported as such rather than at the full n=20 "
    "used elsewhere in this paper."
)

doc.add_heading('4.10 Resource-cost accounting', level=2)
justified(
    "For every dataset and architecture, we report: the number of trainable parameters in the quantum "
    "ansatz versus the classical head (counted directly from the instantiated PyTorch model); mean training "
    "time (wall-clock, as logged during the runs in Section 4.4/4.6); batch inference throughput (ms per "
    "sample, batch of 200) and single-sample latency (ms, batch of 1 -- what a clinical deployment actually "
    "experiences per prediction), both averaged over 5 repetitions after warm-up passes; and multi-basis "
    "measurement's real-hardware cost, expressed two ways: the raw output-dimension ratio (3n+n−1)/n, "
    "and the number of distinct measurement settings (basis rotations) actually required, which is lower "
    "than the raw ratio suggests because ⟨Zᵢ⟩ and the neighbour correlators "
    "⟨ZᵢZᵢ₊₁⟩ are diagonal in the same computational basis and are read out together from one "
    "measurement setting -- only the X and Y bases need their own separate circuit executions, so the true "
    "multiplier is a flat 3 (three settings vs. the base architecture's one), independent of qubit count. We "
    "additionally project three back-of-envelope, explicitly-labeled estimates from stated public "
    "assumptions (not measurements): (i) the number of circuit evaluations this study's training would "
    "require on real hardware via the parameter-shift rule (2 evaluations per trainable ansatz weight per "
    "sample, plus 1 forward evaluation per sample, at this study's fixed epoch/batch settings), converted to "
    "wall-clock time assuming a 1,024-shot, ~100us-per-shot readout cycle typical of published "
    "superconducting-device timescales; (ii) the energy this would consume assuming a ~20 kW "
    "superconducting-system power draw (dilution refrigerator plus control electronics, a round mid-estimate "
    "of published figures) against this study's actual simulator energy at a ~200W workstation-CPU draw; and "
    "(iii) the wall-clock cost of noise-aware training specifically -- the same parameter-shift evaluation "
    "count, but through a benchmarked noisy density-matrix simulation (Section 4.9's noise model) rather "
    "than either exact-statevector backprop or real hardware. These illustrate why a fast exact simulator, "
    "cross-checked against myQLM, was the tractable choice for a 20-seed, 5-dataset, multi-architecture "
    "study, and why training under noise (as opposed to only evaluating already-trained models under it, "
    "Section 4.9) was out of scope here."
)

doc.add_heading('4.11 Statistical testing', level=2)
justified(
    "Every comparison in this paper is paired by random seed (20 seeds for the headline/ablation/"
    "sample-efficiency results, each seed independently reseeding both the train/validation/test split and "
    "model initialization; 5 seeds for the noise-robustness evaluation, Section 4.9) and tested with a "
    "two-sided Wilcoxon signed-rank test, alongside the raw win count and a matched-pairs rank-biserial "
    "correlation effect size (r = (R+ − R−)/(R+ + R−), the normalized difference between the summed "
    "ranks of positive and negative paired differences; r near ±1 indicates a highly consistent effect, near "
    "0 indicates the paired differences are indistinguishable from random sign). Every headline mean is "
    "reported with its sample standard deviation and a 95% confidence interval computed from Student's "
    "t-distribution with 19 degrees of freedom. Because this study runs many paired comparisons within two "
    "natural families -- the 30 comparisons in Table 4 (5 datasets x 6 comparison types), and the 35 "
    "comparisons in the sample-efficiency sweep (5 datasets x 7 training-set sizes) -- every p-value in both "
    "families is reported both raw and Holm-Bonferroni corrected within its family, and significance claims "
    "in the text use the corrected value. At n=5 (the noise-robustness evaluation only), the Wilcoxon "
    "signed-rank test's smallest attainable p-value is 0.0625, reached only when every seed agrees; that "
    "evaluation is reported descriptively (mean deviation from exact) rather than as a significance claim."
)

doc.add_heading('4.12 Circuit expressivity', level=2)
justified(
    "A 2-4 qubit, single-layer, 3-7-trainable-parameter circuit is a small object, and a fair question is "
    "whether it is even capable of reaching a large enough region of its Hilbert space to make the "
    "matched-dimension comparisons in Section 4.7 meaningful, or whether it is so restricted that a null "
    "result is unsurprising for reasons that have nothing to do with quantum-vs-classical at all. We answer "
    "this using the expressibility measure of Sim, Johnson & Aspuru-Guzik (2019): sample N=2,000 pairs of "
    "independently random parameter settings (both the data-encoding angles and the trainable ansatz "
    "weights, each uniform on [−π, π]), compute the fidelity F = "
    "|⟨ψ(θ₁)|ψ(θ₂)⟩|² for each pair, and compare the resulting empirical distribution "
    "P_PQC(F) to the analytic fidelity distribution a Haar-random state ensemble would produce, "
    "P_Haar(F) = (d−1)(1−F)^(d−2) with d = 2ⁿ, via KL divergence: "
    "Expr = D_KL(P_PQC ‖ P_Haar). Expr = 0 would mean the circuit's reachable states are "
    "statistically indistinguishable from Haar-random (maximally expressive); larger Expr means a more "
    "restricted, structured reachable set. This measures the full circuit's expressibility (encoding plus "
    "ansatz together, since both are sampled), not the ansatz in isolation, because the achievable output "
    "manifold is what the matched-dimension comparison actually probes."
)

page_break()

# ================================================================ 5. RESULTS
doc.add_heading('5. Results', level=1)

doc.add_heading('5.1 Headline comparison', level=2)
justified(
    "Table 1 and Figure 2 compare the reproduced base architecture, MBR-Hybrid, and the (now leakage-"
    "audited) classical ceiling, mean and 95% CI over 20 seeds, across all five datasets and three "
    "modalities. MBR-Hybrid improves ROC-AUC over the base architecture on every single one: +0.113 (GBSG), "
    "+0.169 (SEER), +0.136 (WDBC), +0.082 (ECG), and +0.086 (MRI), winning 20 of 20 seeds on every dataset "
    "(p_holm < 0.001 throughout, rank-biserial r = 1.0 -- the maximum possible consistency)."
)
justified(
    "Against the classical ceiling, fixing the two leaks described in Section 4.1.1-4.1.2 changes the "
    "picture measurably from an earlier version of this study, and this is itself worth reporting plainly: "
    "selecting the best classical model by its own test score had been quietly inflating the classical "
    "ceiling. With validation-based selection, classical is no longer significantly ahead of MBR-Hybrid on "
    "GBSG (p_holm=1.0, 8/20 seeds), SEER (p_holm=0.90, 6/20 seeds), or WDBC (p_holm=0.26, 3/20 seeds) -- all "
    "three now statistically indistinguishable at conventional thresholds -- while it remains clearly and "
    "significantly ahead on ECG and MRI (p_holm<0.001 both, 0/20 seeds each). See Table 4 for the full "
    "significance and effect-size accounting."
)
add_table(
    ['Dataset', 'Modality', 'Qubits', 'Base acc', 'MBR acc', 'Classical acc', 'Base AUC', 'MBR AUC', 'Classical AUC'],
    [
        ['GBSG', 'tabular', '3', '0.640 [0.618, 0.662]', '0.699 [0.686, 0.712]', '0.729 [0.719, 0.738]',
         '0.664 [0.641, 0.687]', '0.776 [0.766, 0.787]', '0.784 [0.772, 0.795]'],
        ['SEER', 'tabular', '2', '0.847 [0.846, 0.847]', '0.829 [0.822, 0.835]', '0.893 [0.890, 0.896]',
         '0.681 [0.669, 0.693]', '0.849 [0.842, 0.856]', '0.853 [0.846, 0.859]'],
        ['WDBC', 'tabular', '4', '0.792 [0.780, 0.805]', '0.947 [0.938, 0.956]', '0.965 [0.958, 0.972]',
         '0.852 [0.840, 0.865]', '0.988 [0.985, 0.990]', '0.992 [0.988, 0.995]'],
        ['ECG', 'signal', '4', '0.807 [0.799, 0.815]', '0.867 [0.862, 0.873]', '0.912 [0.908, 0.917]',
         '0.863 [0.855, 0.871]', '0.945 [0.941, 0.948]', '0.962 [0.959, 0.964]'],
        ['MRI', 'image', '4', '0.859 [0.851, 0.866]', '0.925 [0.921, 0.929]', '0.971 [0.967, 0.974]',
         '0.883 [0.873, 0.894]', '0.970 [0.966, 0.973]', '0.992 [0.990, 0.993]'],
    ])
para('Table 1. Headline comparison, mean and 95% CI (Student’s t, df=19) of test accuracy and ROC-AUC '
     'over 20 seeds, all five datasets, leakage-fixed protocol. Sample standard deviations are in the raw '
     'results (results/table1_headline_ci.csv).', italic=True, size=9.5, color=MUTED,
     align=WD_ALIGN_PARAGRAPH.CENTER, space_after=16)

justified(
    "The SEER result illustrates why ROC-AUC, not accuracy, is the metric to trust here. The base "
    "architecture's 84.7% accuracy looks strong in isolation, but its ROC-AUC of 0.681 reveals a model close "
    "to predicting the majority class: on an imbalanced medical-screening task, accuracy alone would have "
    "hidden a clinically poor classifier. MBR-Hybrid's accuracy is slightly lower (82.9%) but its ROC-AUC is "
    "0.849 -- it is a substantially better classifier that a plain accuracy comparison would have scored as "
    "worse."
)
figure(os.path.join(FIG, 'fig1_headline.png'),
       'Figure 2. Base architecture vs. MBR-Hybrid vs. classical ceiling, test accuracy and ROC-AUC, all '
       'five datasets, 20 seeds, leakage-fixed protocol.')

doc.add_heading('5.2 myQLM verification', level=2)
justified(
    "Table 2 summarizes the myQLM cross-check described in Section 4.4. Across all 200 quantum-model runs "
    "(5 datasets × 20 seeds × {base architecture, MBR-Hybrid}) and 4,000 cross-checked test samples, the "
    "training engine (PennyLane) and the independent myQLM re-execution agree to within 6×10⁻⁷ on "
    "every reported expectation value -- consistent with float32-vs-float64 rounding rather than any "
    "implementation discrepancy -- and produce identical binary predictions on 100% of cross-checked samples, "
    "on every dataset including the two new modalities."
)
add_table(
    ['Dataset', 'Runs verified', 'Test samples cross-checked', 'Max |Δ expectation value|', 'Prediction agreement'],
    [
        ['GBSG', '40 (20 seeds × 2 architectures)', '800', '3.8 × 10⁻⁷', '100%'],
        ['SEER', '40', '800', '2.6 × 10⁻⁷', '100%'],
        ['WDBC', '40', '800', '5.9 × 10⁻⁷', '100%'],
        ['ECG', '40', '800', '4.4 × 10⁻⁷', '100%'],
        ['MRI', '40', '800', '6.5 × 10⁻⁷', '100%'],
    ])
para('Table 2. Independent myQLM re-execution of every trained model, cross-checked on 20 random test '
     'samples per run.', italic=True, size=9.5, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=16)

doc.add_heading('5.3 Component ablation: which piece drives the gain?', level=2)
justified(
    "Figure 3 and Table 3 break MBR-Hybrid into its three components, now across all five datasets at n=20, "
    "with both matched-dimension controls shown alongside for reference. No single component reaches "
    "MBR-Hybrid's full gain alone, and their individual contributions are dataset-dependent: the residual "
    "connection is the strongest single lever on SEER, WDBC, ECG, and MRI (raising AUC to 0.854, 0.986, "
    "0.939, and 0.958 respectively, on its own), while on GBSG no individual component clearly dominates. "
    "The training-recipe change alone is the weakest single lever on four of five datasets and on GBSG, "
    "SEER, and MRI it does not clearly beat the base architecture at all -- regularization and early "
    "stopping help most when there is a wider feature vector for the classical head to regularize."
)
add_table(
    ['Dataset', 'Base', '+Multi-basis', '+Residual', '+Training recipe', 'RFF control', 'Frozen-MLP control', 'MBR-Hybrid', 'Classical'],
    [
        ['GBSG', '0.664', '0.708', '0.736', '0.657', '0.783', '0.778', '0.776', '0.784'],
        ['SEER', '0.681', '0.777', '0.854', '0.684', '0.851', '0.851', '0.849', '0.853'],
        ['WDBC', '0.852', '0.887', '0.986', '0.874', '0.989', '0.991', '0.988', '0.992'],
        ['ECG', '0.863', '0.907', '0.939', '0.865', '0.943', '0.945', '0.945', '0.962'],
        ['MRI', '0.883', '0.922', '0.958', '0.885', '0.974', '0.976', '0.970', '0.992'],
    ])
para('Table 3. Component ablation ladder, mean test ROC-AUC over 20 seeds. RFF / Frozen-MLP control are '
     'the matched-dimension checks described in Section 4.7 / 5.4.', italic=True, size=9.5, color=MUTED,
     align=WD_ALIGN_PARAGRAPH.CENTER, space_after=16)
figure(os.path.join(FIG, 'fig2_ablation.png'), 'Figure 3. Component ablation ladder including both matched-'
       'dimension controls, with classical ceiling overlaid (dashed), all five datasets, 20 seeds.')

doc.add_heading('5.4 Is any of it quantum? Two independent matched-dimension controls', level=2)
justified(
    "This is the paper's central result, and it now rests on two independent controls rather than one, "
    "across every dataset and modality tested (Table 4). Both a fixed random-Fourier-feature map and a "
    "structurally unrelated frozen random-weight MLP -- each sized to exactly match the multi-basis quantum "
    "layer's output width and routed through the identical residual connection, classical head, and training "
    "recipe -- perform statistically indistinguishably from the real quantum layer on four of five datasets "
    "after Holm correction: GBSG (RFF: 6/20 seeds favor MBR-Hybrid, p_holm=0.48; Frozen-MLP: 10/20, "
    "p_holm=1.0), SEER (RFF: 8/20, p_holm=1.0; Frozen-MLP: 8/20, p_holm=1.0), and ECG (RFF: 13/20, "
    "p_holm=1.0; Frozen-MLP: 7/20, p_holm=1.0 -- both close to an exact coin flip). WDBC is borderline for "
    "the frozen-MLP control (5/20 seeds favor MBR-Hybrid, p_holm=0.057, r=-0.72) though not for RFF "
    "(p_holm=1.0). On the fifth dataset, MRI, the frozen-MLP result sharpens into something stronger than a "
    "null finding: MBR-Hybrid wins only 3 of 20 seeds against the frozen-MLP control, and this is significant "
    "(p_holm=0.005, r=-0.86) -- a classical control significantly *outperforms* the real quantum layer on "
    "the one dataset with the richest classical front-end (30 GLCM/histogram/edge/Hu-moment features feeding "
    "a 15-dimensional multi-basis measurement). At no point, on any of the five datasets, against either "
    "control, does the real quantum layer significantly outperform its matched classical control."
)
add_table(
    ['Dataset', 'Comparison', 'Mean (A)', 'Mean (B)', 'A wins / 20', 'Effect r', 'p (Holm)'],
    [
        ['GBSG', 'MBR-Hybrid vs. Base', '0.776', '0.664', '20/20', '+1.00', '0.0001'],
        ['GBSG', 'MBR-Hybrid vs. Classical', '0.776', '0.784', '8/20', '-0.44', '1.0000'],
        ['GBSG', 'MBR-Hybrid vs. RFF control', '0.776', '0.783', '6/20', '-0.55', '0.4771'],
        ['GBSG', 'MBR-Hybrid vs. Frozen-MLP control', '0.776', '0.778', '10/20', '-0.14', '1.0000'],
        ['SEER', 'MBR-Hybrid vs. Base', '0.849', '0.681', '20/20', '+1.00', '0.0001'],
        ['SEER', 'MBR-Hybrid vs. Classical', '0.849', '0.853', '6/20', '-0.47', '0.9045'],
        ['SEER', 'MBR-Hybrid vs. RFF control', '0.849', '0.851', '8/20', '-0.27', '1.0000'],
        ['SEER', 'MBR-Hybrid vs. Frozen-MLP control', '0.849', '0.851', '8/20', '-0.29', '1.0000'],
        ['WDBC', 'MBR-Hybrid vs. Base', '0.988', '0.852', '20/20', '+1.00', '0.0001'],
        ['WDBC', 'MBR-Hybrid vs. Classical', '0.988', '0.992', '3/20', '-0.62', '0.2589'],
        ['WDBC', 'MBR-Hybrid vs. RFF control', '0.988', '0.989', '6/20', '-0.38', '1.0000'],
        ['WDBC', 'MBR-Hybrid vs. Frozen-MLP control', '0.988', '0.991', '5/20', '-0.72', '0.0568'],
        ['ECG', 'MBR-Hybrid vs. Base', '0.945', '0.863', '20/20', '+1.00', '0.0001'],
        ['ECG', 'MBR-Hybrid vs. Classical', '0.945', '0.962', '0/20', '-1.00', '0.0001'],
        ['ECG', 'MBR-Hybrid vs. RFF control', '0.945', '0.943', '13/20', '+0.07', '1.0000'],
        ['ECG', 'MBR-Hybrid vs. Frozen-MLP control', '0.945', '0.945', '7/20', '-0.09', '1.0000'],
        ['MRI', 'MBR-Hybrid vs. Base', '0.970', '0.883', '20/20', '+1.00', '0.0001'],
        ['MRI', 'MBR-Hybrid vs. Classical', '0.970', '0.992', '0/20', '-1.00', '0.0001'],
        ['MRI', 'MBR-Hybrid vs. RFF control', '0.970', '0.974', '7/20', '-0.54', '0.4771'],
        ['MRI', 'MBR-Hybrid vs. Frozen-MLP control', '0.970', '0.976', '3/20', '-0.86', '0.0050'],
    ])
para('Table 4. Paired Wilcoxon signed-rank tests (20 seeds), test ROC-AUC, rank-biserial effect size r, '
     'Holm-Bonferroni correction across all 30 tests in this family (includes the 10 RFF-/Frozen-MLP-vs-'
     'Classical rows in the raw results, omitted here for space; see results/table4_significance_holm.csv). '
     '"A wins / 20" counts how many of the 20 paired seeds favor the first-named model.',
     italic=True, size=9.5, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=16)
justified(
    "Read together with Section 5.3, this means the AUC gain that MBR-Hybrid shows over the base architecture "
    "is real and maximally consistent (20/20 seeds, all five datasets, r=1.0 throughout) -- but is not "
    "attributable to the quantum circuit's entanglement or interference. Two structurally different "
    "classical, non-trainable, fixed nonlinear maps of the same size reproduce it everywhere it was tested, "
    "and on one dataset one of them significantly exceeds it. What matters is having more output dimensions "
    "than a single Pauli-Z per qubit provides, combined with the residual connection and modern training "
    "practices -- not where those extra dimensions come from."
)
figure(os.path.join(FIG, 'fig5_significance_heatmap.png'),
       'Figure 5. All 30 Table 4 comparisons at a glance: blue = first-named model significantly ahead, '
       'red = second-named model significantly ahead, grey/"ns" = not significant after Holm correction. '
       'Row 1 (MBR-Hybrid vs. Base) is solid blue everywhere; rows 3-4 (the two matched-dimension controls) '
       'are almost entirely "ns" -- the visual signature of this paper\'s central finding.')

doc.add_heading('5.5 Sample efficiency', level=2)
justified(
    "Figure 4 and the underlying per-fraction tests (35 dataset × training-set-size combinations, 20 seeds "
    "each, 700 seed-level comparisons in total, Holm-Bonferroni corrected within each dataset's 7-size sweep) "
    "show no sample-efficiency advantage for MBR-Hybrid at any training-set size, on any dataset. Classical "
    "wins 561 of the 700 individual seed-level comparisons (80%); MBR-Hybrid wins the remaining 139. Across "
    "the full sweep, classical reaches significance (p_holm < 0.05) at 18 of the 35 dataset-size "
    "combinations; MBR-Hybrid reaches significance at zero of them, at any training-set size, on any "
    "dataset. The pattern is dataset-dependent: on GBSG, none of the 7 sizes reach significance in either "
    "direction (all p_holm=1.0) -- the two are indistinguishable throughout the sweep, consistent with "
    "GBSG's headline result (Section 5.1). SEER and WDBC are significant at some but not all sizes (SEER: 4 "
    "of 7, concentrated at smaller training sets; WDBC: 2 of 7). ECG and MRI show the clearest, most "
    "consistent classical advantage: ECG is significant at 5 of 7 sizes (all except the two smallest), and "
    "MRI is significant at every single one of the 7 sizes tested (p_holm ≈ 0.0001 throughout), from "
    "the smallest training set (73 images) to the full 1,470. There is no training-set size, small or large, "
    "at which the fixed high-dimensional quantum embedding shows the generalization advantage that motivates "
    "the quantum-kernel-theory hypothesis in Section 4.8."
)
figure(os.path.join(FIG, 'fig3_sample_efficiency.png'),
       'Figure 4. Test ROC-AUC vs. number of labeled training examples, MBR-Hybrid vs. best-of-three '
       'classical baseline, all five datasets, 20 seeds, leakage-fixed protocol. No crossover is observed '
       'on any dataset.')

doc.add_heading('5.6 Noise robustness: finite-shot sampling and calibrated hardware noise', level=2)
justified(
    "Table 5 re-scores every trained model (5 of the 20 seeds, Section 4.9) under finite-shot sampling "
    "(1,024 shots) and the base paper's own BASELINE/TARGET/DESIRED calibrated noise levels, using the same "
    "trained weights and no retraining. Deviations from exact (infinite-shot, noiseless) ROC-AUC are small "
    "throughout -- mostly within ±0.02 -- and do not show a consistent direction: on WDBC and MRI, noise and "
    "finite-shot sampling slightly *raise* measured AUC on average for both architectures (e.g. MRI "
    "MBR-Hybrid: exact 0.9707, BASELINE-noise 0.9822, +0.0115), consistent with the base paper's own "
    "\"noise-as-regularizer\" observation; on SEER and ECG, deviations are small and mostly negative. Averaged "
    "across all five datasets, mean absolute deviation from exact ROC-AUC under BASELINE noise is 0.0086 for "
    "the base architecture and 0.0099 for MBR-Hybrid -- comparable in magnitude, with MBR-Hybrid not showing "
    "meaningfully more fragility despite its measurement stage needing three measurement settings per "
    "circuit instead of one (Section 5.7). This is a reassuring, if preliminary (n=5 seeds, 100-sample test subsample) "
    "result: the architectural changes studied here do not appear to trade accuracy gains for disproportionate "
    "noise sensitivity, though we did not train under noise (only evaluate already-trained models under it), "
    "and a full noise-aware retraining study -- the base paper's own approach -- remains future work "
    "(Section 7)."
)
add_table(
    ['Dataset', 'Config', 'Exact AUC', 'Shots (Δ)', 'BASELINE (Δ)', 'TARGET (Δ)', 'DESIRED (Δ)'],
    [
        ['GBSG', 'Base', '0.654', '0.655 (+0.001)', '0.663 (+0.009)', '0.660 (+0.006)', '0.660 (+0.006)'],
        ['GBSG', 'MBR-Hybrid', '0.764', '0.773 (+0.010)', '0.775 (+0.011)', '0.775 (+0.011)', '0.775 (+0.011)'],
        ['SEER', 'Base', '0.686', '0.669 (-0.017)', '0.676 (-0.010)', '0.675 (-0.012)', '0.675 (-0.012)'],
        ['SEER', 'MBR-Hybrid', '0.851', '0.864 (+0.014)', '0.864 (+0.013)', '0.863 (+0.012)', '0.863 (+0.012)'],
        ['WDBC', 'Base', '0.863', '0.875 (+0.011)', '0.869 (+0.006)', '0.872 (+0.009)', '0.872 (+0.009)'],
        ['WDBC', 'MBR-Hybrid', '0.985', '0.985 (+0.000)', '0.986 (+0.001)', '0.986 (+0.001)', '0.986 (+0.000)'],
        ['ECG', 'Base', '0.862', '0.857 (-0.005)', '0.851 (-0.011)', '0.856 (-0.006)', '0.856 (-0.006)'],
        ['ECG', 'MBR-Hybrid', '0.942', '0.926 (-0.016)', '0.928 (-0.013)', '0.931 (-0.011)', '0.930 (-0.011)'],
        ['MRI', 'Base', '0.882', '0.881 (-0.001)', '0.889 (+0.007)', '0.896 (+0.013)', '0.899 (+0.016)'],
        ['MRI', 'MBR-Hybrid', '0.971', '0.982 (+0.011)', '0.982 (+0.012)', '0.982 (+0.012)', '0.983 (+0.012)'],
    ])
para('Table 5. Mean test ROC-AUC under exact simulation, 1,024-shot sampling, and calibrated hardware noise '
     '(base paper Table 2 calibration levels), 5 seeds, 100-sample stratified test subsample per run. '
     'Δ = deviation from the exact (noiseless, infinite-shot) column.', italic=True, size=9.5, color=MUTED,
     align=WD_ALIGN_PARAGRAPH.CENTER, space_after=16)

doc.add_heading('5.7 Resource costs', level=2)
justified(
    "Table 6 makes the quantum layer's actual footprint in this architecture explicit. The trainable "
    "quantum ansatz is tiny -- 3 to 7 parameters, depending on qubit count -- against 4,400-5,750 trainable "
    "parameters in the classical head; the quantum contribution is under 0.2% of MBR-Hybrid's total "
    "trainable parameters on every dataset. Multi-basis measurement's real-hardware cost is a flat 3x -- "
    "three measurement settings (X-basis, Y-basis, Z-basis) instead of one -- not the raw output-dimension "
    "ratio of up to 3.75x, because the neighbour correlators are read out together with ⟨Z⟩ from the "
    "same Z-basis measurement setting at no extra cost (Section 4.10). On simulated hardware this cost is "
    "invisible (all observables are read from one stored statevector), which is worth stating plainly: the "
    "accuracy gains reported throughout this paper are real in simulation, but a real-hardware deployment of "
    "MBR-Hybrid would need three times the measurement settings per inference that the base architecture "
    "needs, for the multi-basis measurement component specifically."
)
add_table(
    ['Dataset', 'Qubits', 'Measurements (Base/MBR)', 'Measurement settings (Base/MBR)', 'Ansatz params',
     'Total params (Base/MBR)', 'Train time s (Base/MBR)', 'Batch infer ms/sample (Base/MBR)',
     'Single-sample latency ms (Base/MBR)'],
    [
        ['GBSG', '3', '3 / 11', '1 / 3', '5', '4,486 / 5,510', '4.9 / 4.0', '0.045 / 0.062', '6.08 / 11.52'],
        ['SEER', '2', '2 / 7', '1 / 3', '3', '4,420 / 5,252', '28.7 / 20.7', '0.024 / 0.045', '4.29 / 7.77'],
        ['WDBC', '4', '4 / 15', '1 / 3', '7', '4,552 / 5,768', '11.8 / 8.3', '0.099 / 0.134', '14.26 / 23.10'],
        ['ECG', '4', '4 / 15', '1 / 3', '7', '4,552 / 5,768', '48.4 / 85.7', '0.061 / 0.115', '11.06 / 18.84'],
        ['MRI', '4', '4 / 15', '1 / 3', '7', '4,552 / 5,768', '60.7 / 96.8', '0.089 / 0.149', '13.79 / 22.94'],
    ])
para('Table 6. Resource-cost accounting. "Measurements" is the raw number of expectation values reported '
     '(3n+n-1 for MBR); "measurement settings" is the number of distinct basis-rotation circuit executions '
     'actually required on real hardware (Section 4.10) -- the more representative real-hardware cost '
     'figure. Ansatz params = trainable quantum-circuit weights only (identical between Base and MBR-Hybrid '
     '-- only the measurement and classical head differ). Single-sample latency = batch-of-1 inference time, '
     'the figure relevant to a clinical point-of-care deployment.', italic=True, size=9.5, color=MUTED,
     align=WD_ALIGN_PARAGRAPH.CENTER, space_after=16)

justified(
    "Table 7 converts these into three back-of-envelope, explicitly-assumption-labeled projections "
    "(Section 4.10): the wall-clock time and energy this study's training would need on real superconducting "
    "hardware via the parameter-shift rule, and the wall-clock time noise-aware training would need even in "
    "simulation. The real-hardware training-time projection ranges from 4.2 hours (GBSG) to 25.1 hours (ECG, "
    "MRI) per single run, versus the seconds-to-minutes this study's actual simulator training took; the "
    "projected energy cost is on the order of 10⁵ times this study's actual simulator energy use. "
    "These are not measurements -- they rest on stated public assumptions about shot timing and system power "
    "draw, not on running this architecture on a real device -- but the order of magnitude is the point: at "
    "this study's scale (5 datasets x 20 seeds x multiple architectures x multiple ablation/control cells), "
    "real-hardware or noise-aware-simulation training was never a realistic alternative to the fast exact "
    "simulator (cross-checked against myQLM, Section 4.4) actually used, which is why the noise-robustness "
    "evaluation in Section 5.6 evaluates already-trained models under noise rather than training under it."
)
add_table(
    ['Dataset', 'Param-shift circuit evals (est.)', 'Real-HW train time est.', 'Real-HW energy est. (kWh)',
     'Simulator energy est. (kWh)', 'Noise-aware sim. train time est.'],
    [
        ['GBSG', '147,840', '4.2 hours', '84.1', '0.00022', '<0.1 days'],
        ['SEER', '552,160', '15.7 hours', '314.1', '0.00115', '0.1 days'],
        ['WDBC', '167,400', '4.8 hours', '95.2', '0.00046', '0.1 days'],
        ['ECG', '882,000', '25.1 hours', '501.8', '0.00476', '0.3 days'],
        ['MRI', '882,000', '25.1 hours', '501.8', '0.00538', '0.3 days'],
    ])
para('Table 7. Back-of-envelope real-hardware and energy projections (Section 4.10), explicitly not '
     'measurements. Assumptions: 1,024 shots/evaluation, ~100us/shot, ~20kW system power draw for the '
     'real-hardware columns; ~200W workstation CPU draw for the simulator energy column; noise-aware '
     'simulation time benchmarked directly from this study\'s own noisy density-matrix evaluation '
     '(Section 4.9).', italic=True, size=9.5, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=16)

doc.add_heading('5.8 Circuit expressivity', level=2)
justified(
    "Table 8 reports the Sim et al. (2019) expressibility measure (Section 4.12) for each dataset's circuit "
    "configuration. KL divergence from the Haar-random fidelity distribution ranges from 0.030 (SEER, 2 "
    "qubits) to 0.083 (ECG, 4 qubits) -- a moderately expressive shallow circuit for its depth, in the same "
    "range reported for comparable single-layer hardware-efficient ansätze in the literature the "
    "expressibility measure itself comes from (Sim et al., 2019), neither maximally expressive (which would "
    "require Expr near 0 and considerably more entangling depth than a single CRZ layer provides) nor "
    "trivially restricted (a product-state circuit with no entangling gates at all would show substantially "
    "higher KL divergence than any value reported here). This grounds the matched-dimension comparisons in "
    "Section 5.4: if a quantum-specific advantage exists anywhere for a circuit at this depth, it must exist "
    "at this expressibility level, since deeper, more expressive circuits are not yet runnable on today's "
    "NISQ hardware at meaningful qubit counts -- the shallow-circuit regime evaluated here is not an "
    "arbitrary simplification but the actual regime near-term claims of quantum advantage have to be made "
    "in."
)
add_table(
    ['Dataset', 'Qubits', 'Hilbert dim.', 'Expressibility (KL div.)', 'Mean fidelity', 'S.d. fidelity'],
    [
        ['GBSG', '3', '8', '0.073', '0.125', '0.138'],
        ['SEER', '2', '4', '0.030', '0.245', '0.208'],
        ['WDBC', '4', '16', '0.054', '0.061', '0.072'],
        ['ECG', '4', '16', '0.083', '0.064', '0.079'],
        ['MRI', '4', '16', '0.054', '0.061', '0.072'],
    ])
para('Table 8. Circuit expressibility (Sim et al., 2019), N=2,000 random parameter pairs. Lower KL '
     'divergence = closer to Haar-random = more expressive. WDBC and MRI share identical values because '
     'both use 4 qubits and 30 features -- an identical circuit structure.', italic=True, size=9.5,
     color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=16)

doc.add_heading('5.9 Does the quantum share grow with more qubits?', level=2)
justified(
    "Table 9 answers a natural follow-up question analytically, without retraining anything: holding this "
    "study's fixed classical-head architecture (hidden width 64, depth 2, skip dimension 4) constant and "
    "varying only qubit count, does the quantum ansatz's share of the model's trainable parameters grow "
    "large enough at more qubits to matter? It does not, within any qubit range current hardware or "
    "near-term roadmaps support: the quantum share grows from 0.06% at 2 qubits to only 0.49% at a "
    "(currently unrealistic for this circuit family) 32 qubits, because the classical head's own input width "
    "grows with the multi-basis measurement count too, and the classical head dominates the parameter count "
    "at every scale tested. Unless the classical head is deliberately and substantially shrunk as qubit "
    "count grows -- which this study's fixed-architecture protocol (Section 4.3) does not do, and which "
    "would be a different architecture than the one evaluated here -- the quantum contribution to model "
    "capacity, in the literal parameter-counting sense, remains marginal by construction."
)
add_table(
    ['Qubits', 'MBR measurements', 'Ansatz params', 'Classical head params', 'Quantum share of total'],
    [
        ['2', '7', '3', '5,249', '0.057%'],
        ['4', '15', '7', '5,761', '0.121%'],
        ['8', '31', '15', '6,785', '0.221%'],
        ['16', '63', '31', '8,833', '0.350%'],
        ['32', '127', '63', '12,929', '0.485%'],
    ])
para('Table 9. Analytical qubit-scaling projection, num_features held fixed at 64 (>= the largest qubit '
     'count tested) to isolate the qubit-count effect; this study\'s actual datasets use 3-4 qubits (bold '
     'rows correspond to n=2 and n=4, matching Table 6). No retraining was performed for this table -- '
     'parameter counts are computed directly from the model architecture.', italic=True, size=9.5,
     color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=16)

page_break()

# ================================================================ 6. DISCUSSION
doc.add_heading('6. Discussion', level=1)
justified(
    "Several findings, taken together, tell a consistent story, and fixing two leakage patterns partway "
    "through this study changed the story in an instructive way rather than a purely cosmetic one. "
    "MBR-Hybrid measurably and significantly improves on the reproduced base architecture (Section 5.1; "
    "20/20 seeds, p_holm < 0.001, r=1.0, every dataset) -- this finding was robust to the leakage fixes and "
    "did not change. What did change is the comparison to classical machine learning: an earlier version of "
    "this study, which selected the best classical model by its own test-set score, reported classical "
    "significantly ahead of MBR-Hybrid on all five datasets. With that selection leak fixed (validation-based "
    "selection, Section 4.1.2), classical's advantage survives, significantly, on only two of five datasets "
    "(ECG, MRI); on GBSG, SEER, and WDBC, MBR-Hybrid and the classical ceiling are no longer distinguishable "
    "at conventional significance. This is worth dwelling on: the leak did not fabricate a false pattern out "
    "of nothing, but it did make the classical ceiling look more uniformly dominant than it actually is, on "
    "exactly the kind of small-to-medium tabular data where a few percentage points of test-set-selection "
    "luck matters most. We would not have caught this without the specific check a reviewer asked us to run, "
    "and we think that is itself a useful data point about how easy this class of bug is to miss."
)
justified(
    "The central finding is unaffected by either leakage fix and is now backed by more evidence than before: "
    "the improvement over the base architecture disappears -- statistically, on all five datasets, after "
    "Holm correction -- when compared against either of two independent classical models given the same "
    "number of output features and the same downstream pipeline (Section 5.4), and does not manifest as a "
    "low-label advantage either, anywhere, at any of the 35 dataset-size combinations tested (Section 5.5). "
    "On MRI specifically, the result goes a step further than a null finding: the frozen-MLP control "
    "significantly *beats* the real quantum layer (p_holm=0.005). The honest reading is that this specific "
    "hybrid architecture, at this qubit budget (2-4 qubits), gains nothing measurable from being quantum "
    "under the conditions evaluated here -- these five datasets, this circuit family, noiseless training -- "
    "regardless of whether the underlying data is tabular, a physiological signal, or an image. What it "
    "gains from is engineering: reading out more numbers per qubit, giving the classifier a guaranteed "
    "linear path around the bottleneck, and training it the way a 2026 classical model would be trained "
    "rather than the way it was trained in the original 2024-era recipe. Resource accounting sharpens this "
    "picture further: the quantum ansatz contributes under 0.2% of MBR-Hybrid's trainable parameters "
    "(Section 5.7) -- essentially all of the model's capacity, in the most literal parameter-counting sense, "
    "lives in the classical head."
)
justified(
    "This matters beyond this one architecture, and the fact that it replicates across modalities and "
    "survives a leakage audit matters more than any single-dataset result would. The matched-dimension "
    "control in Section 4.7/5.4 is cheap to run -- it costs one or two extra classical baselines with no "
    "additional quantum simulation -- and directly tests the claim that motivates nearly every “hybrid "
    "QML beats/matches classical” paper in this space: that the quantum circuit's specific mathematical "
    "structure (superposition, entanglement, interference) contributes something a same-sized classical "
    "nonlinear map could not. Where that claim is true, the control will show it; here, on five datasets "
    "spanning tabular, signal, and image data, against two structurally different controls, it did not, "
    "once -- and on one dataset one control actively refutes it. We are not aware of the base architecture's "
    "originating study, nor the design note that proposed these three enhancements, running this control, "
    "and we suspect its absence is common rather than unusual across the broader literature -- consistent "
    "with the benchmarking critique raised by Bowles et al. (2024)."
)
justified(
    "The noise-robustness results (Section 5.6) offer a modest, genuinely useful connection back to the "
    "base paper's own contribution: re-scoring already-trained models under the base paper's calibrated "
    "noise levels and finite-shot sampling shows MBR-Hybrid does not degrade meaningfully more than the base "
    "architecture despite reading out several times more observables per circuit. This is not the same claim "
    "as the base paper's own noise-aware training study, and should not be read as one (Section 7), but it "
    "is evidence against the specific worry that multi-basis measurement's extra shot cost also brings extra "
    "fragility."
)
justified(
    "It is also worth being precise, again, about what this study does not show. It does not show that "
    "quantum circuits can never help classification -- only that this particular shallow, few-qubit "
    "variational circuit, applied to already-informative low-dimensional features (whether selected from "
    "tabular clinical variables, summarized from an ECG waveform, or extracted from MRI texture), does not "
    "clear the bar its classical controls set, under noiseless training and noiseless-or-shot/noise-evaluated "
    "inference, and that this failure to clear the bar is not specific to any one dataset or modality among "
    "the five tested, nor an artifact of leaky preprocessing or an underpowered sample. Datasets with genuine "
    "quantum-native structure, larger and more expressive circuits run on real hardware rather than "
    "simulated, training performed under noise rather than only evaluated under it afterward, or tasks "
    "chosen specifically because a quantum feature map's kernel has a property no efficient classical kernel "
    "shares, remain open and distinct questions that this study was not designed to answer. We report no "
    "measurable quantum-specific advantage under the evaluated conditions, and we mean that scoping "
    "literally, not as a rhetorical hedge."
)

doc.add_heading('7. Limitations', level=1)
justified(
    "Training used PennyLane's exact backpropagation-based statevector simulator rather than Qaptiva 802 (the "
    "emulator used in the original study but unavailable to us) or myQLM's own parameter-shift training path; "
    "we verified numerical equivalence to myQLM post hoc on a subsample of each test set (Section 4.4, "
    "Section 5.2) rather than training on myQLM directly, a substitution made purely for tractable training "
    "time (Section 5.7 quantifies why: 148,000-882,000 parameter-shift circuit evaluations per run estimated "
    "on real hardware, versus one simulator backprop pass). Hyperparameters were fixed rather than "
    "grid-searched, following the protocol of the design note this study extends rather than the base paper's "
    "own more exhaustive search; ECG and MRI additionally have no prior published configuration at all and "
    "reuse the WDBC template (Section 4.3). A tuned base architecture might close part of the gap to "
    "MBR-Hybrid on any dataset, though this would not change the matched-dimension control's conclusion, "
    "which compares two already-tuned configurations against each other directly. ECG and MRI were "
    "stratified-subsampled to 3,000 examples each for tractability, and reduced to hand-designed feature sets "
    "(Section 4.2) that were not themselves optimized or compared against alternative front-ends (e.g. "
    "learned CNN embeddings for MRI); a different front-end could shift both architectures' absolute "
    "performance, though there is no reason to expect it would asymmetrically favor the quantum layer over "
    "its matched classical controls, since all consume the identical front-end output. Neither ECG nor MRI "
    "source dataset, as distributed, carries recoverable patient/subject identifiers (the ECG CSV contains "
    "only per-beat signal and label; the MRI filenames are sequential with no subject linkage), so "
    "patient-level train/test separation could not be verified and cannot be ruled out as a source of "
    "optimistic bias on those two datasets specifically -- this affects the base architecture, MBR-Hybrid, "
    "and all classical baselines/controls equally, since they share the same splits, but we flag it as an "
    "unresolved limitation of the source data rather than of this study's protocol. The noise-robustness "
    "evaluation (Section 5.6) uses 5 of the 20 trained seeds and a 100-sample test subsample, and evaluates "
    "already-trained (noiselessly-trained) models under noise rather than training under noise; it is "
    "reported descriptively, not as a significance claim, and is a substantially smaller-scope check than the "
    "base paper's own noise-aware training study. Twenty seeds and Holm-Bonferroni correction resolve the "
    "significance concerns present in an even earlier 5-seed version of this study; we did not extend further "
    "to, say, 50 or 100 seeds, and cannot rule out that a small number of the currently non-significant "
    "matched-dimension comparisons (e.g. WDBC vs. frozen-MLP, p_holm=0.057) would resolve to significance "
    "with substantially more seeds, in either direction."
)

doc.add_heading('8. Conclusion', level=1)
justified(
    "We reproduced a published hybrid quantum-classical breast-cancer classifier, identified and fixed two "
    "train/test leakage patterns (one in feature normalization, one in classical-model selection) present in "
    "the base study's own described protocol, verified our quantum simulation against Atos myQLM to "
    "floating-point precision (200 trained models, 4,000 cross-checked test samples), and evaluated a "
    "three-part architectural modification (multi-basis measurement, a residual connection, and a modernized "
    "training recipe) that raises test ROC-AUC with maximal seed-to-seed consistency (20/20 seeds, "
    "p_holm < 0.001, r=1.0) on all five datasets tested -- three tabular clinical datasets from the original "
    "study, plus a new ECG signal dataset and a new MRI image dataset. After the leakage fixes, this gain "
    "closes the gap to a seven-model classical ceiling entirely on three of five datasets and leaves a "
    "significant classical advantage on two. Two independent controls -- classical models of matched output "
    "dimensionality (random Fourier features and a frozen random-weight MLP) -- both indicate, consistently "
    "and significantly across every dataset and all three modalities, that the gain over the base "
    "architecture is not attributable to the quantum circuit specifically; on one dataset (MRI), a classical "
    "control significantly outperforms the quantum layer outright. A training-set-size sweep finds no regime "
    "where the hybrid model has a sample-efficiency advantage, and a post hoc noise-robustness evaluation "
    "finds no evidence that the architecture's extra measurement complexity brings disproportionate fragility "
    "under the base paper's own calibrated noise model. We report this as a methodological contribution as "
    "much as an architectural one: matched-dimension controls, leakage-audited preprocessing and model "
    "selection, and a seed count adequate for real significance testing are simple, cheap, and directly "
    "answer the question that determines whether a reported hybrid-QML improvement is evidence of anything "
    "quantum at all. We recommend all three as standard practice for future work in this space, and report "
    "our own finding in matching terms: no measurable quantum-specific advantage under the evaluated "
    "conditions."
)

doc.add_heading('Code and Data Availability', level=1)
justified(
    "All code, the full raw results underlying every table and figure in this paper, and the scripts that "
    "regenerate them are available in the accompanying repository, including: the quantum-layer "
    "implementation and its myQLM verification harness, the leakage-audited data pipeline, the base-"
    "architecture and MBR-Hybrid training loops, the seven-model classical baseline and parameter-matched-MLP "
    "sizing utility, the component-ablation and matched-dimension-control (RFF + frozen-MLP) scripts, the "
    "sample-efficiency sweep, the finite-shot/calibrated-noise evaluation module, the resource-cost "
    "accounting script, and the statistics module (confidence intervals, Holm-Bonferroni correction, "
    "rank-biserial effect sizes) that produced every number in this paper from the raw per-seed results."
)
repo_p2 = doc.add_paragraph()
repo_p2.paragraph_format.space_after = Pt(12)
run = repo_p2.add_run('Repository: ')
run.font.size = Pt(11)
add_hyperlink(repo_p2, REPO_URL, REPO_URL, size=11)

doc.add_heading('References', level=1)
refs = [
    "Bowles, J., Ahmed, S., & Schuld, M. (2024). Better than classical? The subtle art of benchmarking "
    "quantum machine learning models. arXiv:2403.07059.",
    "Bravo-Montes, J. A., Martín-Toledano, A., Velasco-Gallego, C., Botella, G., del Barrio, A. A., & "
    "García-Herrero, F. (2026). Design of a hybrid quantum machine learning architecture and analysis of "
    "quantum noise effects. Scientific Reports, 16, 13496.",
    "Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). Textural features for image classification. "
    "IEEE Transactions on Systems, Man, and Cybernetics, SMC-3(6), 610-621.",
    "Havlíček, V., Córcoles, A. D., Temme, K., Harrow, A. W., Kandala, A., Chow, J. M., & Gambetta, "
    "J. M. (2019). Supervised learning with quantum-enhanced feature spaces. Nature, 567, 209-212.",
    "Hjorth, B. (1970). EEG analysis based on time domain properties. Electroencephalography and Clinical "
    "Neurophysiology, 29(3), 306-310.",
    "Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of "
    "Statistics, 6(2), 65-70.",
    "Kerby, D. S. (2014). The simple difference formula: An approach to teaching nonparametric correlation. "
    "Comprehensive Psychology, 3, 11.IT.3.1.",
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
