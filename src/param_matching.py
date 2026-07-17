# Parameter-count utilities for the "parameter-matched MLP" classical
# baseline: instantiate the real MBR-Hybrid model to count its trainable
# parameters exactly (quantum ansatz + classical head), rather than
# hand-deriving a formula that could drift out of sync with hybrid_model.py.

import config


def mbr_hybrid_param_count(num_qubits, num_features):
    """Total trainable parameters in the full MBR-Hybrid model (quantum
    ansatz + skip-aware classical head) for a given dataset's qubit count
    and feature count, using this study's fixed architecture (config.py)."""
    import torch
    from hybrid_model import HybridEnhanced

    ecfg = None
    for ds_cfg in config.DATASET_CONFIG.values():
        if ds_cfg['num_qubits'] == num_qubits:
            ecfg = ds_cfg['enhanced']
            break
    if ecfg is None:
        ecfg = {'lr': 0.01, 'hidden': 64, 'depth': 2, 'p_drop': 0.2}

    model = HybridEnhanced(
        num_qubits=num_qubits, num_features=num_features, skip_dim=config.SKIP_DIM,
        hidden=ecfg['hidden'], depth=ecfg['depth'], p_drop=ecfg['p_drop'],
    )
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def mlp_hidden_size_for_params(num_features, target_params, output_dim=1):
    """Hidden-layer width for a single-hidden-layer MLP (num_features -> h ->
    output_dim) whose total parameter count is closest to target_params."""
    # params = (num_features+1)*h [input->hidden incl. bias] + (h+1)*output_dim [hidden->output incl. bias]
    # solve for h: target = h*(num_features+1) + h*output_dim + output_dim
    denom = (num_features + 1 + output_dim)
    h = round((target_params - output_dim) / denom)
    return max(1, h)
