# Post-hoc noise-robustness evaluation: re-scores an already-trained model
# (noiseless training, Section 4.4) under finite-shot sampling and the base
# paper's own calibrated hardware noise levels (BASELINE/TARGET/DESIRED),
# connecting this study's architecture comparison back to the base paper's
# central noise contribution. Evaluated on a stratified subsample of each
# run's test set (matching the precedent set by the myQLM verification
# step) and on a reduced seed count (5 of the 20 seeds already trained) --
# both scoped for tractability given noisy/shot simulation's much higher
# per-circuit cost than exact statevector simulation, and documented as such.

import numpy as np
import torch
from sklearn.metrics import accuracy_score, roc_auc_score

from noise_calibration import CALIBRATION, SHOT_COUNT

N_SUBSAMPLE = 100
NOISE_SEEDS = 5  # of the NUM_SEEDS=20 already trained


def _stratified_indices(Y, n, seed):
    rng = np.random.RandomState(seed)
    idx0 = np.where(Y == 0)[0]
    idx1 = np.where(Y == 1)[0]
    frac = min(1.0, n / len(Y))
    n0 = max(1, int(round(len(idx0) * frac)))
    n1 = max(1, int(round(len(idx1) * frac)))
    n0 = min(n0, len(idx0))
    n1 = min(n1, len(idx1))
    return np.concatenate([rng.choice(idx0, n0, replace=False), rng.choice(idx1, n1, replace=False)])


def _predict_from_qfeat(model, qfeat, skip):
    with torch.no_grad():
        qf_t = torch.tensor(qfeat, dtype=torch.float32)
        if skip is not None:
            s_t = torch.tensor(skip, dtype=torch.float32)
            logits = model.head(torch.cat([qf_t, s_t], dim=1))
        else:
            logits = model.head(qf_t)
        probs = torch.sigmoid(logits).numpy().ravel()
    return probs


def _acc_auc(y, probs):
    preds = (probs >= 0.5).astype(float)
    acc = accuracy_score(y, preds)
    try:
        auc = roc_auc_score(y, probs)
    except ValueError:
        auc = float('nan')
    return acc, auc


def evaluate_noise_robustness(result, seed):
    """result: the dict returned by train_paper()/train_enhanced() (must
    still contain 'model', 'X_test', 'Y_test', optionally 'S_test').
    Returns a dict of additional columns, or {} if seed is outside the
    reduced noise-eval seed budget."""
    if seed >= NOISE_SEEDS:
        return {}

    model = result['model']
    X_test, Y_test = result['X_test'], result['Y_test']
    S_test = result.get('S_test')
    idx = _stratified_indices(Y_test, N_SUBSAMPLE, seed)
    X_sub, Y_sub = X_test[idx], Y_test[idx]
    S_sub = S_test[idx] if S_test is not None else None

    out = {'noise_eval_n': len(idx)}

    shot_qfeat = model.qlayer.forward_shots(X_sub, shots=SHOT_COUNT, seed=seed)
    acc, auc = _acc_auc(Y_sub, _predict_from_qfeat(model, shot_qfeat, S_sub))
    out['shots_acc'], out['shots_auc'] = acc, auc

    for level, cal in CALIBRATION.items():
        noisy_qfeat = model.qlayer.forward_noisy(X_sub, cal)
        acc, auc = _acc_auc(Y_sub, _predict_from_qfeat(model, noisy_qfeat, S_sub))
        out[f'noise_{level.lower()}_acc'], out[f'noise_{level.lower()}_auc'] = acc, auc

    return out
