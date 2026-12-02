# Fixed hyperparameters (no grid search), matching the enhancement note's own
# protocol (Section 5/8: one reasonable architecture per dataset). Qubit
# counts match the enhancement note's headline table (Section 5) and are
# held fixed between 'paper' and 'enhanced' runs so gains are attributable
# to architecture, not qubit budget.
#
# NUM_SEEDS=20 (raised from 5): at n=5, Wilcoxon signed-rank has a floor
# p-value of 0.0625 and can never reach conventional significance no matter
# how consistent the effect is. n=20 makes real significance testing
# possible and narrows the 95% CIs reported alongside every mean.

import torch.nn as nn

EPOCHS = 40
BATCH_SIZE = 32
NUM_SEEDS = 20
SKIP_DIM = 4
EARLY_STOP_PATIENCE = 10

# 'paper' hyperparameters are the base repo's own optimized (noiseless)
# config.py values (HYPERPARAMETER_CONFIG, config_index=0) and HybridQML.py's
# activation_dict, index 0.
DATASET_CONFIG = {
    'GBSG': {
        'num_qubits': 3,
        'paper': {'lr': 0.01, 'hidden_layers': 2, 'hidden_units': 64, 'activation': nn.LeakyReLU},
        'enhanced': {'lr': 0.01, 'hidden': 64, 'depth': 2, 'p_drop': 0.2},
    },
    'SEER': {
        'num_qubits': 2,
        'paper': {'lr': 0.001, 'hidden_layers': 2, 'hidden_units': 64, 'activation': nn.ELU},
        'enhanced': {'lr': 0.01, 'hidden': 64, 'depth': 2, 'p_drop': 0.2},
    },
    'WDBC': {
        'num_qubits': 4,
        'paper': {'lr': 0.01, 'hidden_layers': 2, 'hidden_units': 64, 'activation': nn.LeakyReLU},
        'enhanced': {'lr': 0.01, 'hidden': 64, 'depth': 2, 'p_drop': 0.2},
    },
    # ECG and MRI are new to this study (not in the base paper), so there is
    # no "paper's own optimized hyperparameters" to reuse; they inherit the
    # WDBC template (same qubit count, no grid search performed for either),
    # matching this study's fixed-hyperparameter protocol throughout.
    'ECG': {
        'num_qubits': 4,
        'paper': {'lr': 0.01, 'hidden_layers': 2, 'hidden_units': 64, 'activation': nn.LeakyReLU},
        'enhanced': {'lr': 0.01, 'hidden': 64, 'depth': 2, 'p_drop': 0.2},
    },
    'MRI': {
        'num_qubits': 4,
        'paper': {'lr': 0.01, 'hidden_layers': 2, 'hidden_units': 64, 'activation': nn.LeakyReLU},
        'enhanced': {'lr': 0.01, 'hidden': 64, 'depth': 2, 'p_drop': 0.2},
    },
}

# Revision: ECG features recomputed on unpadded beats (dataset_audit.py ecg)
DATASET_CONFIG['ECG_TRIM'] = DATASET_CONFIG['ECG']
