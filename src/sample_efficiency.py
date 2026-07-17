# Sample-efficiency sweep: does the enhanced hybrid model need fewer labeled
# training examples than classical ML to reach a given AUC?
#
# Rationale (this is the one place a real quantum advantage is plausible for
# this circuit family): the quantum feature map embeds each input into a
# fixed high-dimensional Hilbert space via trigonometric-polynomial features
# of the RY/RZ encoding (Schuld & Killoran 2019, "Quantum Machine Learning in
# Feature Hilbert Spaces" -- already in the base paper's own reference list,
# ref. 26). That fixed embedding is a strong inductive bias tree ensembles
# and linear models don't have; the usual advantage of kernel-like fixed
# feature maps over flexible learners shows up precisely when labeled data
# is scarce and flexible learners overfit. This is a hypothesis, not a
# foregone conclusion -- reported honestly either way.
#
# Design: only the TRAINING fold (49% of the data) is subsampled; validation
# (21%) and test (30%) stay exactly as in the headline split, so this is a
# clean training-set-size ablation, nothing else changes.

import os
import sys
import time
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from data import load_dataset, split_dataset, make_skip_features
from hybrid_model import HybridEnhanced
from train import set_seed, _metrics

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'raw')
os.makedirs(RESULTS_DIR, exist_ok=True)
OUT_CSV = os.path.join(RESULTS_DIR, 'sample_efficiency.csv')

FRACTIONS = [0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
BN_MIN_N = 16
CLASSICAL_MODELS = {
    'LogReg': lambda seed: LogisticRegression(max_iter=2000, random_state=seed),
    'RandomForest': lambda seed: RandomForestClassifier(n_estimators=300, random_state=seed),
    'GBoost': lambda seed: GradientBoostingClassifier(random_state=seed),
}


def stratified_subsample(X, Y, frac, seed):
    rng = np.random.RandomState(seed)
    idx_pos = np.where(Y == 1)[0]
    idx_neg = np.where(Y == 0)[0]
    n_pos = max(2, int(round(len(idx_pos) * frac)))
    n_neg = max(2, int(round(len(idx_neg) * frac)))
    n_pos = min(n_pos, len(idx_pos))
    n_neg = min(n_neg, len(idx_neg))
    sel = np.concatenate([
        rng.choice(idx_pos, n_pos, replace=False),
        rng.choice(idx_neg, n_neg, replace=False),
    ])
    rng.shuffle(sel)
    return X[sel], Y[sel]


def train_hybrid_at_n(dataset_name, seed, frac):
    set_seed(seed)
    cfg = config.DATASET_CONFIG[dataset_name]
    num_qubits = cfg['num_qubits']
    ecfg = cfg['enhanced']

    X, Y, num_features = load_dataset(dataset_name)
    X_train_full, X_val, X_test, Y_train_full, Y_val, Y_test = split_dataset(X, Y, seed)
    X_train, Y_train = stratified_subsample(X_train_full, Y_train_full, frac, seed)
    n_train = len(X_train)

    S_train, S_val, S_test, skip_dim = make_skip_features(X_train, X_val, X_test, config.SKIP_DIM, seed)

    x_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(Y_train, dtype=torch.float32).reshape(-1, 1)
    s_train = torch.tensor(S_train, dtype=torch.float32)
    x_val = torch.tensor(X_val, dtype=torch.float32)
    y_val = torch.tensor(Y_val, dtype=torch.float32).reshape(-1, 1)
    s_val = torch.tensor(S_val, dtype=torch.float32)
    x_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(Y_test, dtype=torch.float32).reshape(-1, 1)
    s_test = torch.tensor(S_test, dtype=torch.float32)

    use_bn = n_train >= BN_MIN_N
    batch_size = max(2, min(config.BATCH_SIZE, n_train))

    model = HybridEnhanced(
        num_qubits=num_qubits, num_features=num_features, skip_dim=skip_dim,
        hidden=ecfg['hidden'], depth=ecfg['depth'], p_drop=ecfg['p_drop'], bn=use_bn,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=ecfg['lr'], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=config.EPOCHS)
    pos = float(y_train.mean())
    pos_weight = torch.tensor([(1 - pos) / max(pos, 1e-6)])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    loader = DataLoader(TensorDataset(x_train, s_train, y_train), batch_size=batch_size, shuffle=True)

    best_auc, best_state, wait = -1.0, None, 0
    t0 = time.time()
    for epoch in range(config.EPOCHS):
        model.train()
        for xb, sb, yb in loader:
            if xb.shape[0] < 2 and use_bn:
                continue
            opt.zero_grad()
            loss = loss_fn(model(xb, sb), yb)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            _, vauc = _metrics(model(x_val, s_val), y_val)
        if np.isnan(vauc):
            vauc = -1.0
        if vauc > best_auc:
            best_auc, best_state, wait = vauc, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= config.EARLY_STOP_PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        test_acc, test_auc = _metrics(model(x_test, s_test), y_test)

    return {'dataset': dataset_name, 'config': 'enhanced', 'seed': seed, 'frac': frac,
            'n_train': n_train, 'test_acc': test_acc, 'test_auc': test_auc,
            'runtime_s': time.time() - t0}


def train_classical_at_n(dataset_name, seed, frac):
    """Model selection uses validation AUC (X_val, never subsampled), not
    test AUC -- selecting 'best of N' by the test set's own score is itself
    a leakage pattern. Only the validation-selected model's test metrics
    are reported."""
    X, Y, num_features = load_dataset(dataset_name)
    X_train_full, X_val, X_test, Y_train_full, Y_val, Y_test = split_dataset(X, Y, seed)
    X_train, Y_train = stratified_subsample(X_train_full, Y_train_full, frac, seed)
    n_train = len(X_train)

    val_results, test_results = {}, {}
    for name, make_model in CLASSICAL_MODELS.items():
        try:
            clf = make_model(seed)
            clf.fit(X_train, Y_train)
            val_probs = clf.predict_proba(X_val)[:, 1]
            val_auc = roc_auc_score(Y_val, val_probs) if len(np.unique(Y_val)) > 1 else float('nan')
            test_probs = clf.predict_proba(X_test)[:, 1]
            test_preds = (test_probs >= 0.5).astype(float)
            test_acc = accuracy_score(Y_test, test_preds)
            test_auc = roc_auc_score(Y_test, test_probs) if len(np.unique(Y_test)) > 1 else float('nan')
        except Exception:
            val_auc = test_acc = test_auc = float('nan')
        val_results[name] = val_auc
        test_results[name] = (test_acc, test_auc)

    valid = {k: v for k, v in val_results.items() if not np.isnan(v)}
    best_name = max(valid, key=lambda k: valid[k]) if valid else 'LogReg'
    acc, auc = test_results[best_name]
    return {'dataset': dataset_name, 'config': 'classical', 'seed': seed, 'frac': frac,
            'n_train': n_train, 'test_acc': acc, 'test_auc': auc, 'best_model': best_name}


def run_all(datasets=None):
    rows = []
    datasets = datasets or list(config.DATASET_CONFIG.keys())
    for dataset in datasets:
        for seed in range(config.NUM_SEEDS):
            for frac in FRACTIONS:
                r1 = train_hybrid_at_n(dataset, seed, frac)
                rows.append(r1)
                r2 = train_classical_at_n(dataset, seed, frac)
                rows.append(r2)
                print(f'{dataset} seed={seed} frac={frac:.2f} n={r1["n_train"]}: '
                      f'hybrid_auc={r1["test_auc"]:.4f} classical_auc={r2["test_auc"]:.4f} '
                      f'({r2.get("best_model","")})', flush=True)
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
