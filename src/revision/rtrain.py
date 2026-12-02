# One general training function for every revision cell.
#
# A cell is M(readout, residual, recipe) x extractor x normalization, plus
# optional init offset (best-of-3 initialisations) and training fraction
# (sample-efficiency sweep). With recipe='base' it follows train.train_paper
# step for step, with recipe='mod' it follows train.train_enhanced step for
# step (same RNG call order), so the headline cells reproduce runs.csv.
#
# Additions over the original loops: test-set probabilities are returned
# (for Brier score / calibration), trainable-parameter counts are recorded,
# and normalization can be switched to the leaky whole-dataset protocol of
# the base paper (for the pre-fix vs post-fix table).

import os
import sys
import time
import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score, brier_score_loss
from torch.utils.data import DataLoader, TensorDataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
import config  # noqa: E402
from data import load_dataset, make_skip_features  # noqa: E402
from hybrid_model import HybridPaper, HybridEnhanced, RFFLayer, FrozenMLPLayer  # noqa: E402
from rlayers import (EmptyLayer, QuantumLayerX, SpectralRFF, TrainableRFF,  # noqa: E402
                     TrainablePhaseMap, mb_dim)

BN_MIN_N = 16


def split(X, Y, seed, norm='train'):
    """Same split as data.split_dataset. norm='train': max-abs fit on the
    training fold (fixed protocol). norm='leaky': max-abs over the WHOLE
    dataset before splitting (base paper's described protocol)."""
    from sklearn.model_selection import train_test_split
    Xtr, Xte, Ytr, Yte = train_test_split(X, Y, test_size=0.3, random_state=seed, stratify=Y)
    Xtr, Xva, Ytr, Yva = train_test_split(Xtr, Ytr, test_size=0.3, random_state=seed, stratify=Ytr)
    src = Xtr if norm == 'train' else X
    m = np.abs(src).max(axis=0)
    m[m == 0] = 1.0
    f = lambda A: np.pi * (A / m)  # noqa: E731
    return f(Xtr), f(Xva), f(Xte), Ytr, Yva, Yte


def stratified_subsample(X, Y, frac, seed):
    """Identical to sample_efficiency.stratified_subsample."""
    rng = np.random.RandomState(seed)
    ip, ineg = np.where(Y == 1)[0], np.where(Y == 0)[0]
    npos = min(max(2, int(round(len(ip) * frac))), len(ip))
    nneg = min(max(2, int(round(len(ineg) * frac))), len(ineg))
    sel = np.concatenate([rng.choice(ip, npos, replace=False), rng.choice(ineg, nneg, replace=False)])
    rng.shuffle(sel)
    return X[sel], Y[sel]


def make_extractor(spec, num_qubits, num_features, seed):
    """Returns a module, or None to let the model build the original QuantumLayer."""
    e, kw = spec['extractor'], spec.get('ext_kw', {})
    m = mb_dim(num_qubits)
    if e == 'quantum':
        return None
    if e == 'none':
        return EmptyLayer()
    if e in ('product', 'reupload', 'reupload_noent'):
        return QuantumLayerX(num_qubits, num_features, e, readout=spec['readout'], layers=kw.get('layers', 3))
    if e == 'rff':
        return RFFLayer(num_features, m, gamma=kw['gamma'], seed=seed)
    if e == 'frozen_mlp':
        return FrozenMLPLayer(num_features, m, hidden=kw['hidden'], seed=seed)
    if e == 'rff_spectral':
        return SpectralRFF(num_features, m, K=kw.get('K', 1), seed=seed)
    if e == 'trainable_rff':
        return TrainableRFF(num_features, m, gamma=kw.get('gamma', 1.0), seed=seed)
    if e == 'trainable_phase':
        return TrainablePhaseMap(num_features, m, K=kw.get('K', 1), seed=seed)
    raise ValueError(e)


def _eval(model, x, s, y):
    with torch.no_grad():
        p = torch.sigmoid(model(x, s)).numpy().ravel()
    yy = y.numpy().ravel()
    try:
        auc = roc_auc_score(yy, p)
    except ValueError:
        auc = float('nan')
    return accuracy_score(yy, (p >= 0.5).astype(float)), auc, p


def _n_trainable(mod):
    return int(sum(p.numel() for p in mod.parameters() if p.requires_grad))


def train_cell(spec, dataset, seed):
    recipe, readout, residual = spec['recipe'], spec['readout'], spec['residual']
    norm, frac = spec.get('norm', 'train'), spec.get('frac')
    torch.manual_seed(seed + 1000 * spec.get('init_offset', 0))
    np.random.seed(seed + 1000 * spec.get('init_offset', 0))

    cfg = config.DATASET_CONFIG[dataset]
    n = cfg['num_qubits']
    X, Y, d = load_dataset(dataset)
    Xtr, Xva, Xte, Ytr, Yva, Yte = split(X, Y, seed, norm)
    if frac is not None and frac < 1.0:
        Xtr, Ytr = stratified_subsample(Xtr, Ytr, frac, seed)
    ntr = len(Xtr)

    T = lambda A: torch.tensor(A, dtype=torch.float32)  # noqa: E731
    skip_dim, s_tr = 0, None
    s_va = s_te = None
    if residual:
        S_tr, S_va, S_te, skip_dim = make_skip_features(Xtr, Xva, Xte, config.SKIP_DIM, seed)
        s_tr, s_va, s_te = T(S_tr), T(S_va), T(S_te)
    x_tr, x_va, x_te = T(Xtr), T(Xva), T(Xte)
    y_tr, y_va, y_te = (T(a).reshape(-1, 1) for a in (Ytr, Yva, Yte))

    qmode = 'enhanced' if readout == 'MB' else 'paper'
    ext = make_extractor(spec, n, d, seed)
    use_bn = frac is None or ntr >= BN_MIN_N
    bs = config.BATCH_SIZE if frac is None else max(2, min(config.BATCH_SIZE, ntr))

    if recipe == 'base':
        p = cfg['paper']
        model = HybridPaper(n, d, p['hidden_units'], p['hidden_layers'], p['activation'](),
                            qmode=qmode, skip_dim=skip_dim, feature_extractor=ext)
        opt = torch.optim.Adam(model.parameters(), lr=p['lr'])
        loss_fn, sched = nn.BCEWithLogitsLoss(), None
    else:
        e = cfg['enhanced']
        model = HybridEnhanced(n, d, skip_dim, hidden=e['hidden'], depth=e['depth'], p_drop=e['p_drop'],
                               bn=use_bn, qmode=qmode, feature_extractor=ext)
        opt = torch.optim.AdamW(model.parameters(), lr=e['lr'], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=config.EPOCHS)
        pos = float(y_tr.mean())
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(1 - pos) / max(pos, 1e-6)]))

    tensors = (x_tr, s_tr, y_tr) if skip_dim else (x_tr, y_tr)
    loader = DataLoader(TensorDataset(*tensors), batch_size=bs, shuffle=True)

    best, best_state, wait, epochs_run = -1.0, None, 0, 0
    t0 = time.time()
    for epoch in range(config.EPOCHS):
        model.train()
        for batch in loader:
            if skip_dim:
                xb, sb, yb = batch
            else:
                (xb, yb), sb = batch, None
            if use_bn and recipe == 'mod' and xb.shape[0] < 2:
                continue
            opt.zero_grad()
            loss_fn(model(xb, sb), yb).backward()
            opt.step()
        epochs_run = epoch + 1
        if recipe == 'mod':
            sched.step()
            model.eval()
            _, vauc, _ = _eval(model, x_va, s_va, y_va)
            vauc = -1.0 if np.isnan(vauc) else vauc
            if vauc > best:
                best, best_state, wait = vauc, copy.deepcopy(model.state_dict()), 0
            else:
                wait += 1
                if wait >= config.EARLY_STOP_PATIENCE:
                    break
    runtime = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    tr_acc, tr_auc, _ = _eval(model, x_tr, s_tr, y_tr)
    va_acc, va_auc, p_va = _eval(model, x_va, s_va, y_va)
    te_acc, te_auc, p_te = _eval(model, x_te, s_te, y_te)
    row = {
        'dataset': dataset, 'seed': seed, 'num_qubits': n, 'num_features': d, 'n_train': ntr,
        'train_acc': tr_acc, 'train_auc': tr_auc, 'val_acc': va_acc, 'val_auc': va_auc,
        'test_acc': te_acc, 'test_auc': te_auc, 'test_brier': brier_score_loss(Yte, p_te),
        'runtime_s': runtime, 'epochs_run': epochs_run,
        'params_total': _n_trainable(model), 'params_extractor': _n_trainable(model.qlayer),
    }
    extras = {'y_val': Yva, 'p_val': p_va, 'y_test': Yte, 'p_test': p_te,
              'S_test': S_te if skip_dim else None, 'X_test': Xte}
    return row, model, extras
