# Training loops for the two configurations:
#   train_paper()    - faithful base-repo recipe: plain Adam, unweighted BCE,
#                       fixed 40 epochs, final-epoch model evaluated (no
#                       early stopping / checkpointing, matching
#                       base-paper/src/training.py exactly).
#   train_enhanced() - AdamW + cosine LR + class-weighted BCE + early
#                       stopping on validation AUC with best-checkpoint
#                       restore (enhancement note Section 3.3 / 6.3).

import time
import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from data import load_dataset, split_dataset, make_skip_features
from hybrid_model import HybridPaper, HybridEnhanced
import config


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def _metrics(logits, y):
    probs = torch.sigmoid(logits).detach().numpy().ravel()
    preds = (probs >= 0.5).astype(float)
    y_np = y.numpy().ravel()
    acc = accuracy_score(y_np, preds)
    try:
        auc = roc_auc_score(y_np, probs)
    except ValueError:
        auc = float('nan')
    return acc, auc


def train_paper(dataset_name, seed, qmode='paper', skip_dim=0, config_label='paper'):
    """training_style='paper': plain Adam, unweighted BCE, fixed 40 epochs,
    plain Linear+activation head. qmode/skip_dim let this same recipe be
    reused for the 'multibasis-only' and 'skip-only' ablation cells."""
    set_seed(seed)
    cfg = config.DATASET_CONFIG[dataset_name]
    num_qubits = cfg['num_qubits']
    pcfg = cfg['paper']

    X, Y, num_features = load_dataset(dataset_name)
    X_train, X_val, X_test, Y_train, Y_val, Y_test = split_dataset(X, Y, seed)

    x_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(Y_train, dtype=torch.float32).reshape(-1, 1)
    x_val = torch.tensor(X_val, dtype=torch.float32)
    y_val = torch.tensor(Y_val, dtype=torch.float32).reshape(-1, 1)
    x_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(Y_test, dtype=torch.float32).reshape(-1, 1)

    skip_dim_eff = 0
    s_train = s_val = s_test = None
    if skip_dim:
        S_train, S_val, S_test, skip_dim_eff = make_skip_features(X_train, X_val, X_test, skip_dim, seed)
        s_train = torch.tensor(S_train, dtype=torch.float32)
        s_val = torch.tensor(S_val, dtype=torch.float32)
        s_test = torch.tensor(S_test, dtype=torch.float32)

    model = HybridPaper(
        num_qubits=num_qubits, num_features=num_features,
        hidden_units=pcfg['hidden_units'], hidden_layers=pcfg['hidden_layers'],
        activation=pcfg['activation'](), qmode=qmode, skip_dim=skip_dim_eff,
    )
    opt = torch.optim.Adam(model.parameters(), lr=pcfg['lr'])
    loss_fn = nn.BCEWithLogitsLoss()

    if skip_dim_eff:
        loader = DataLoader(TensorDataset(x_train, s_train, y_train), batch_size=config.BATCH_SIZE, shuffle=True)
    else:
        loader = DataLoader(TensorDataset(x_train, y_train), batch_size=config.BATCH_SIZE, shuffle=True)

    t0 = time.time()
    for epoch in range(config.EPOCHS):
        model.train()
        if skip_dim_eff:
            for xb, sb, yb in loader:
                opt.zero_grad()
                loss = loss_fn(model(xb, sb), yb)
                loss.backward()
                opt.step()
        else:
            for xb, yb in loader:
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()
    runtime = time.time() - t0

    model.eval()
    with torch.no_grad():
        train_acc, train_auc = _metrics(model(x_train, s_train), y_train)
        val_acc, val_auc = _metrics(model(x_val, s_val), y_val)
        test_acc, test_auc = _metrics(model(x_test, s_test), y_test)

    weights = model.qlayer.get_weights() if hasattr(model.qlayer, 'get_weights') else None
    return {
        'dataset': dataset_name, 'config': config_label, 'seed': seed,
        'num_qubits': num_qubits, 'num_features': num_features,
        'train_acc': train_acc, 'train_auc': train_auc,
        'val_acc': val_acc, 'val_auc': val_auc,
        'test_acc': test_acc, 'test_auc': test_auc,
        'runtime_s': runtime, 'epochs_run': config.EPOCHS,
        'model': model, 'weights': weights,
        'X_test': X_test, 'Y_test': Y_test, 'S_test': s_test.numpy() if s_test is not None else None,
    }


def train_enhanced(dataset_name, seed, qmode='enhanced', use_skip=True, config_label='enhanced',
                    feature_extractor_factory=None):
    """training_style='enhanced': AdamW+cosine+class-weighted BCE+early stop
    on val AUC, BatchNorm+GELU+Dropout head. qmode/use_skip let this same
    recipe be reused for the 'training-upgrades-only' ablation cell, and
    feature_extractor_factory lets a classical control (e.g. RFFLayer) be
    dropped in place of the quantum layer for the matched-dimension check."""
    set_seed(seed)
    cfg = config.DATASET_CONFIG[dataset_name]
    num_qubits = cfg['num_qubits']
    ecfg = cfg['enhanced']

    X, Y, num_features = load_dataset(dataset_name)
    X_train, X_val, X_test, Y_train, Y_val, Y_test = split_dataset(X, Y, seed)

    skip_dim = 0
    s_train = s_val = s_test = None
    if use_skip:
        S_train, S_val, S_test, skip_dim = make_skip_features(
            X_train, X_val, X_test, config.SKIP_DIM, seed)
        s_train = torch.tensor(S_train, dtype=torch.float32)
        s_val = torch.tensor(S_val, dtype=torch.float32)
        s_test = torch.tensor(S_test, dtype=torch.float32)

    x_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(Y_train, dtype=torch.float32).reshape(-1, 1)
    x_val = torch.tensor(X_val, dtype=torch.float32)
    y_val = torch.tensor(Y_val, dtype=torch.float32).reshape(-1, 1)
    x_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(Y_test, dtype=torch.float32).reshape(-1, 1)

    feature_extractor = feature_extractor_factory(num_qubits, num_features) if feature_extractor_factory else None
    model = HybridEnhanced(
        num_qubits=num_qubits, num_features=num_features, skip_dim=skip_dim,
        hidden=ecfg['hidden'], depth=ecfg['depth'], p_drop=ecfg['p_drop'],
        qmode=qmode, feature_extractor=feature_extractor,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=ecfg['lr'], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=config.EPOCHS)

    pos = float(y_train.mean())
    pos_weight = torch.tensor([(1 - pos) / max(pos, 1e-6)])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    if skip_dim:
        loader = DataLoader(TensorDataset(x_train, s_train, y_train), batch_size=config.BATCH_SIZE, shuffle=True)
    else:
        loader = DataLoader(TensorDataset(x_train, y_train), batch_size=config.BATCH_SIZE, shuffle=True)

    best_auc, best_state, wait, epochs_run = -1.0, None, 0, 0
    t0 = time.time()
    for epoch in range(config.EPOCHS):
        model.train()
        if skip_dim:
            for xb, sb, yb in loader:
                opt.zero_grad()
                loss = loss_fn(model(xb, sb), yb)
                loss.backward()
                opt.step()
        else:
            for xb, yb in loader:
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()
        sched.step()
        epochs_run = epoch + 1

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val, s_val)
            _, vauc = _metrics(val_logits, y_val)
        if np.isnan(vauc):
            vauc = -1.0
        if vauc > best_auc:
            best_auc, best_state, wait = vauc, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= config.EARLY_STOP_PATIENCE:
                break
    runtime = time.time() - t0

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        train_acc, train_auc = _metrics(model(x_train, s_train), y_train)
        val_acc, val_auc = _metrics(model(x_val, s_val), y_val)
        test_acc, test_auc = _metrics(model(x_test, s_test), y_test)

    weights = model.qlayer.get_weights() if hasattr(model.qlayer, 'get_weights') else None
    return {
        'dataset': dataset_name, 'config': config_label, 'seed': seed,
        'num_qubits': num_qubits, 'num_features': num_features,
        'train_acc': train_acc, 'train_auc': train_auc,
        'val_acc': val_acc, 'val_auc': val_auc,
        'test_acc': test_acc, 'test_auc': test_auc,
        'runtime_s': runtime, 'epochs_run': epochs_run,
        'model': model, 'weights': weights,
        'X_test': X_test, 'Y_test': Y_test, 'S_test': s_test.numpy() if s_test is not None else None,
    }
