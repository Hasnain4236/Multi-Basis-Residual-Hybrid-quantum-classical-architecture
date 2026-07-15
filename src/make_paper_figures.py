# Generates the figures used in the manuscript (results/figures/*.png).
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BASE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(BASE, '..', 'results')
FIG_DIR = os.path.join(RESULTS, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linewidth': 0.6,
    'figure.dpi': 200,
    'savefig.bbox': 'tight',
})

C_PAPER = '#2a78d6'
C_MBR = '#1baf7a'
C_CLASSICAL = '#eda100'
C_RFF = '#9b59b6'
C_GRID = '#e67e22'

runs = pd.read_csv(os.path.join(RESULTS, 'raw', 'runs.csv'))
abl = pd.read_csv(os.path.join(RESULTS, 'raw', 'ablation.csv'))
se = pd.read_csv(os.path.join(RESULTS, 'raw', 'sample_efficiency.csv'))

DATASETS = ['GBSG', 'SEER', 'WDBC', 'ECG', 'MRI']
QUBITS = {'GBSG': 3, 'SEER': 2, 'WDBC': 4, 'ECG': 4, 'MRI': 4}
MODALITY = {'GBSG': 'tabular', 'SEER': 'tabular', 'WDBC': 'tabular', 'ECG': 'signal', 'MRI': 'image'}


# ---------------------------------------------------------------- Figure 1
def fig_headline():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.0))
    for ax, metric, title in zip(axes, ['test_acc', 'test_auc'], ['Accuracy', 'ROC-AUC']):
        x = np.arange(len(DATASETS))
        w = 0.26
        for i, (cfg, color, label) in enumerate([
            ('paper', C_PAPER, 'Base architecture'),
            ('enhanced', C_MBR, 'MBR-Hybrid (proposed)'),
            ('classical', C_CLASSICAL, 'Classical ceiling'),
        ]):
            means = [runs[(runs.dataset == d) & (runs.config == cfg)][metric].mean() for d in DATASETS]
            stds = [runs[(runs.dataset == d) & (runs.config == cfg)][metric].std() for d in DATASETS]
            ax.bar(x + (i - 1) * w, means, width=w, yerr=stds, capsize=3, color=color,
                   label=label, edgecolor='white', linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([f'{d}\n({MODALITY[d]},\n{QUBITS[d]}q)' for d in DATASETS], fontsize=9)
        ax.set_title(title)
        ax.set_ylim(0.5, 1.05)
    axes[0].set_ylabel('Test-set score (mean ± s.d., 5 seeds)')
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.08), frameon=False)
    fig.suptitle('Figure 1. Base architecture vs. MBR-Hybrid vs. classical ceiling', y=1.03, fontsize=12)
    fig.savefig(os.path.join(FIG_DIR, 'fig1_headline.png'))
    plt.close(fig)


# ---------------------------------------------------------------- Figure 2
def fig_ablation():
    order = ['paper', 'multibasis_only', 'skip_only', 'training_only', 'rff_control', 'enhanced']
    nice = ['Base\narchitecture', '+ multi-basis\nmeasurement', '+ residual\nconnection',
            '+ training\nrecipe', 'Classical control\n(matched dim.)', 'MBR-Hybrid\n(all three)']
    colors = [C_PAPER, '#5aa9e6', '#3fbf8f', '#f0a35a', C_RFF, C_MBR]

    all_df = pd.concat([runs[['dataset', 'config', 'seed', 'test_auc']],
                         abl[['dataset', 'config', 'seed', 'test_auc']]])

    nice_flat = ['Base architecture', '+ multi-basis measurement', '+ residual connection',
                 '+ training recipe', 'Classical control (matched dim.)', 'MBR-Hybrid (all three)']

    fig, axes = plt.subplots(1, len(DATASETS), figsize=(21, 5.2), sharey=False)
    for ax, d in zip(axes, DATASETS):
        means, stds = [], []
        for cfg in order:
            v = all_df[(all_df.dataset == d) & (all_df.config == cfg)]['test_auc']
            means.append(v.mean())
            stds.append(v.std())
        x = np.arange(len(order))
        ax.bar(x, means, yerr=stds, capsize=3, color=colors, edgecolor='white', linewidth=0.5)
        cls = runs[(runs.dataset == d) & (runs.config == 'classical')]['test_auc'].mean()
        ax.axhline(cls, color=C_CLASSICAL, linestyle='--', linewidth=1.3)
        ax.text(len(order) - 0.4, cls + 0.008, 'classical ceiling', color='#8a6200', fontsize=8, ha='right')
        ax.set_xticks(x)
        ax.set_xticklabels(nice_flat, rotation=40, ha='right', fontsize=8.5)
        ax.set_title(f'{d} ({MODALITY[d]}, {QUBITS[d]} qubits)', fontsize=11)
        ax.set_ylim(min(means) - 0.09, max(max(means), cls) + 0.06)
    axes[0].set_ylabel('Test ROC-AUC (mean ± s.d., 5 seeds)')
    fig.suptitle('Figure 2. Component ablation: which piece of MBR-Hybrid drives the gain?', y=1.02, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(FIG_DIR, 'fig2_ablation.png'))
    plt.close(fig)


# ---------------------------------------------------------------- Figure 3
def fig_sample_efficiency():
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(20, 4.0), sharex=False)
    for ax, d in zip(axes, DATASETS):
        fracs = sorted(se.frac.unique())
        h_mean, h_std, c_mean, c_std, ns = [], [], [], [], []
        for f in fracs:
            h = se[(se.dataset == d) & (se.config == 'enhanced') & (se.frac == f)]['test_auc']
            c = se[(se.dataset == d) & (se.config == 'classical') & (se.frac == f)]['test_auc']
            n = se[(se.dataset == d) & (se.config == 'enhanced') & (se.frac == f)]['n_train'].iloc[0]
            h_mean.append(h.mean()); h_std.append(h.std())
            c_mean.append(c.mean()); c_std.append(c.std())
            ns.append(n)
        ax.errorbar(ns, h_mean, yerr=h_std, marker='o', color=C_MBR, label='MBR-Hybrid', capsize=2, linewidth=1.6)
        ax.errorbar(ns, c_mean, yerr=c_std, marker='s', color=C_CLASSICAL, label='Classical (best of 3)', capsize=2, linewidth=1.6)
        ax.set_xscale('log')
        ax.set_title(f'{d} ({MODALITY[d]}, {QUBITS[d]}q)', fontsize=11)
        ax.set_xlabel('Labeled training examples (log)', fontsize=9)
    axes[0].set_ylabel('Test ROC-AUC (mean ± s.d., 5 seeds)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.1), frameon=False)
    fig.suptitle('Figure 3. Sample efficiency: MBR-Hybrid vs. classical ML as labeled data shrinks', y=1.04, fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'fig3_sample_efficiency.png'))
    plt.close(fig)


# ---------------------------------------------------------------- Figure 4 (schematic)
def fig_architecture():
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.axis('off')
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 4.6)

    def box(x, y, w, h, text, color, fontsize=9.5):
        b = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08',
                            linewidth=1.2, edgecolor='#333333', facecolor=color)
        ax.add_patch(b)
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fontsize, wrap=True)

    def arrow(x1, y1, x2, y2):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=14,
                             linewidth=1.2, color='#333333')
        ax.add_patch(a)

    box(0.1, 1.9, 1.5, 0.8, 'Input features\n(normalised to\n[-π, π])', '#f2f2ef')

    box(2.1, 3.0, 2.6, 1.4,
        'Quantum layer\nH init → RY/RZ encode\n→ CRZ+RY ansatz\n→ measure ⟨X⟩,⟨Y⟩,⟨Z⟩,⟨ZZ⟩',
        '#dcecff')
    box(2.1, 0.4, 2.6, 1.1, 'PCA skip path\n(low-dim linear\nprojection of inputs)', '#e2f7ee')

    arrow(1.6, 2.5, 2.05, 3.4)
    arrow(1.6, 2.3, 2.05, 1.0)

    box(5.3, 1.9, 2.1, 0.8, 'Concatenate\nquantum + skip\nfeatures', '#fdeedd')
    arrow(4.75, 3.55, 5.25, 2.45)
    arrow(4.75, 0.95, 5.25, 2.05)

    box(7.9, 1.9, 1.9, 0.8, 'Classical head\nLinear→BN→GELU\n→Dropout ×N', '#f6e3f7')
    arrow(7.45, 2.3, 7.85, 2.3)
    ax.text(9.9, 2.3, '→ P(malignant)', fontsize=9.5, va='center', ha='left')

    ax.text(0.85, 3.85, 'Training recipe:\nAdamW + cosine LR\nclass-weighted loss\nearly stop on val. AUC',
            fontsize=7.8, ha='center', va='center', color='#555555',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#fafaf8', edgecolor='#bbbbbb', linewidth=0.8))

    fig.suptitle('Figure 4. MBR-Hybrid architecture', y=0.98, fontsize=12)
    fig.savefig(os.path.join(FIG_DIR, 'fig4_architecture.png'))
    plt.close(fig)


if __name__ == '__main__':
    fig_headline()
    fig_ablation()
    fig_sample_efficiency()
    fig_architecture()
    print('Figures written to', FIG_DIR)
