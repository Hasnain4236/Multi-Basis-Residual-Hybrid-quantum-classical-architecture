# Component ablation + classical matched-dimension control.
#
# Cells (all at the same fixed qubit count as the headline paper/enhanced
# runs, 5 seeds each):
#   paper              - base repo reproduction (already in results/raw/runs.csv)
#   multibasis_only    - enhanced quantum layer (3n+n-1 outputs), paper's plain
#                         training recipe, no skip
#   skip_only          - paper's quantum layer (n outputs) + PCA skip, paper's
#                         plain training recipe
#   training_only      - paper's quantum layer, no skip, enhanced training
#                         recipe (AdamW/cosine/class-weight/early-stop/BN head)
#   enhanced           - all three together (already in results/raw/runs.csv)
#   rff_control        - classical Random Fourier Features sized to match the
#                         enhanced quantum layer's output dim (3n+n-1), run
#                         through the *same* skip+head+training pipeline as
#                         'enhanced'. gamma selected per-seed by validation AUC
#                         from {0.3, 1.0, 3.0} so the classical control gets a
#                         fair shot, not a strawman.
#   frozen_mlp_control - second, independent matched-dimension control: a
#                         random-weight (non-trainable) single-hidden-layer
#                         MLP of the same output dimension, so the "not
#                         quantum-specific" finding isn't an artifact of RFF's
#                         particular cosine nonlinearity. Hidden width
#                         selected per-seed by validation AUC from {16,32,64}.

import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from train import train_paper, train_enhanced
from hybrid_model import RFFLayer, FrozenMLPLayer

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'raw')
os.makedirs(RESULTS_DIR, exist_ok=True)
OUT_CSV = os.path.join(RESULTS_DIR, 'ablation.csv')

GAMMAS = [0.3, 1.0, 3.0]
MLP_HIDDENS = [16, 32, 64]


def rff_factory(gamma, seed):
    def factory(num_qubits, num_features):
        n_outputs = 3 * num_qubits + (num_qubits - 1)
        return RFFLayer(num_features, n_outputs, gamma=gamma, seed=seed)
    return factory


def frozen_mlp_factory(hidden, seed):
    def factory(num_qubits, num_features):
        n_outputs = 3 * num_qubits + (num_qubits - 1)
        return FrozenMLPLayer(num_features, n_outputs, hidden=hidden, seed=seed)
    return factory


def run_rff_control(dataset, seed):
    """Try each gamma, pick the one with best validation AUC, report its test metrics."""
    best = None
    for gamma in GAMMAS:
        r = train_enhanced(dataset, seed, qmode='rff', use_skip=True, config_label='rff_control',
                            feature_extractor_factory=rff_factory(gamma, seed))
        r['rff_gamma'] = gamma
        if best is None or r['val_auc'] > best['val_auc']:
            best = r
    return best


def run_frozen_mlp_control(dataset, seed):
    """Try each hidden width, pick the one with best validation AUC."""
    best = None
    for hidden in MLP_HIDDENS:
        r = train_enhanced(dataset, seed, qmode='frozen_mlp', use_skip=True, config_label='frozen_mlp_control',
                            feature_extractor_factory=frozen_mlp_factory(hidden, seed))
        r['mlp_hidden'] = hidden
        if best is None or r['val_auc'] > best['val_auc']:
            best = r
    return best


def strip(r):
    return {k: v for k, v in r.items() if k not in ('model', 'weights', 'X_test', 'Y_test', 'S_test')}


def run_all(datasets=None):
    rows = []
    datasets = datasets or list(config.DATASET_CONFIG.keys())
    for dataset in datasets:
        for seed in range(config.NUM_SEEDS):
            t0 = time.time()
            r = train_paper(dataset, seed, qmode='enhanced', config_label='multibasis_only')
            rows.append(strip(r))
            print(f'{dataset} seed={seed} multibasis_only: acc={r["test_acc"]:.4f} auc={r["test_auc"]:.4f} ({time.time()-t0:.1f}s)', flush=True)

            t0 = time.time()
            r = train_paper(dataset, seed, qmode='paper', skip_dim=config.SKIP_DIM, config_label='skip_only')
            rows.append(strip(r))
            print(f'{dataset} seed={seed} skip_only: acc={r["test_acc"]:.4f} auc={r["test_auc"]:.4f} ({time.time()-t0:.1f}s)', flush=True)

            t0 = time.time()
            r = train_enhanced(dataset, seed, qmode='paper', use_skip=False, config_label='training_only')
            rows.append(strip(r))
            print(f'{dataset} seed={seed} training_only: acc={r["test_acc"]:.4f} auc={r["test_auc"]:.4f} ({time.time()-t0:.1f}s)', flush=True)

            t0 = time.time()
            r = run_rff_control(dataset, seed)
            rows.append(strip(r))
            print(f'{dataset} seed={seed} rff_control (gamma={r["rff_gamma"]}): acc={r["test_acc"]:.4f} auc={r["test_auc"]:.4f} ({time.time()-t0:.1f}s)', flush=True)

            t0 = time.time()
            r = run_frozen_mlp_control(dataset, seed)
            rows.append(strip(r))
            print(f'{dataset} seed={seed} frozen_mlp_control (hidden={r["mlp_hidden"]}): acc={r["test_acc"]:.4f} auc={r["test_auc"]:.4f} ({time.time()-t0:.1f}s)', flush=True)

            pd.DataFrame(rows).to_csv(OUT_CSV + '.partial', index=False)

    df = pd.DataFrame(rows)
    if os.path.exists(OUT_CSV):
        old = pd.read_csv(OUT_CSV)
        old = old[~old['dataset'].isin(datasets)]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(OUT_CSV, index=False)
    print(f'\nSaved {len(df)} total rows to {OUT_CSV}')
    return df


if __name__ == '__main__':
    ds_arg = sys.argv[1:] or None
    run_all(ds_arg)
