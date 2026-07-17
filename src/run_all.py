# Orchestrates the full experiment grid: for each dataset in {GBSG, SEER,
# WDBC} and each seed in [0..NUM_SEEDS), trains the 'paper' reproduction and
# the 'enhanced' model, plus the classical ceiling. For every quantum run, a
# random subset of test samples is independently re-scored through myQLM
# (both raw quantum-feature agreement and end-to-end prediction agreement)
# to confirm the reported metrics against the myQLM emulator.
#
# Writes one row per run to results/raw/runs.csv and prints progress.

import os
import sys
import time
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from train import train_paper, train_enhanced
from classical_baseline import train_classical
from myqlm_verify import MyQLMQuantumLayer
from noise_eval import evaluate_noise_robustness

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'raw')
os.makedirs(RESULTS_DIR, exist_ok=True)
OUT_CSV = os.path.join(RESULTS_DIR, 'runs.csv')

N_VERIFY_SAMPLES = 20


def verify_on_myqlm(result, num_layers=1):
    """Re-score a random subset of the test set through myQLM and compare
    both raw quantum-feature values and end-to-end predictions against the
    PennyLane-trained model."""
    mode = 'paper' if result['config'] == 'paper' else 'enhanced'
    num_qubits = result['num_qubits']
    num_features = result['num_features']
    w_ent, w_ry = result['weights']

    X_test = result['X_test']
    n = min(N_VERIFY_SAMPLES, len(X_test))
    rng = np.random.RandomState(result['seed'])
    idx = rng.choice(len(X_test), size=n, replace=False)
    X_sub = X_test[idx]

    mql = MyQLMQuantumLayer(num_qubits, num_features, num_layers, mode)
    myqlm_qfeat = mql.forward(X_sub, w_ent, w_ry)

    model = result['model']
    model.eval()
    with torch.no_grad():
        pl_qfeat = model.qlayer(torch.tensor(X_sub, dtype=torch.float32)).numpy()
        max_diff = float(np.max(np.abs(pl_qfeat - myqlm_qfeat)))

        # end-to-end: feed myQLM's quantum features through the trained head
        qf_t = torch.tensor(myqlm_qfeat, dtype=torch.float32)
        if result['config'] == 'enhanced' and result.get('S_test') is not None:
            s_sub = torch.tensor(result['S_test'][idx], dtype=torch.float32)
            logits_myqlm = model.head(torch.cat([qf_t, s_sub], dim=1))
            logits_pl = model.head(torch.cat([torch.tensor(pl_qfeat, dtype=torch.float32), s_sub], dim=1))
        else:
            logits_myqlm = model.head(qf_t)
            logits_pl = model.head(torch.tensor(pl_qfeat, dtype=torch.float32))

        pred_myqlm = (torch.sigmoid(logits_myqlm) >= 0.5).float().numpy().ravel()
        pred_pl = (torch.sigmoid(logits_pl) >= 0.5).float().numpy().ravel()
        pred_agreement = float(np.mean(pred_myqlm == pred_pl))

    return {'myqlm_max_qfeat_diff': max_diff, 'myqlm_pred_agreement': pred_agreement, 'myqlm_n_verified': n}


def run_all(datasets=None):
    rows = []
    datasets = datasets or list(config.DATASET_CONFIG.keys())

    for dataset in datasets:
        for seed in range(config.NUM_SEEDS):
            print(f'=== {dataset} seed={seed} : paper ===', flush=True)
            t0 = time.time()
            r = train_paper(dataset, seed)
            v = verify_on_myqlm(r)
            n = evaluate_noise_robustness(r, seed)
            row = {k: v2 for k, v2 in r.items() if k not in ('model', 'weights', 'X_test', 'Y_test', 'S_test')}
            row.update(v)
            row.update(n)
            rows.append(row)
            noise_str = f' shots_auc={n["shots_auc"]:.4f} noise_baseline_auc={n["noise_baseline_auc"]:.4f}' if n else ''
            print(f'  test_acc={row["test_acc"]:.4f} test_auc={row["test_auc"]:.4f} '
                  f'myqlm_diff={v["myqlm_max_qfeat_diff"]:.2e} pred_agree={v["myqlm_pred_agreement"]:.2f}'
                  f'{noise_str} ({time.time()-t0:.1f}s)', flush=True)

            print(f'=== {dataset} seed={seed} : enhanced ===', flush=True)
            t0 = time.time()
            r = train_enhanced(dataset, seed)
            v = verify_on_myqlm(r)
            n = evaluate_noise_robustness(r, seed)
            row = {k: v2 for k, v2 in r.items() if k not in ('model', 'weights', 'X_test', 'Y_test', 'S_test')}
            row.update(v)
            row.update(n)
            rows.append(row)
            noise_str = f' shots_auc={n["shots_auc"]:.4f} noise_baseline_auc={n["noise_baseline_auc"]:.4f}' if n else ''
            print(f'  test_acc={row["test_acc"]:.4f} test_auc={row["test_auc"]:.4f} '
                  f'myqlm_diff={v["myqlm_max_qfeat_diff"]:.2e} pred_agree={v["myqlm_pred_agreement"]:.2f}'
                  f'{noise_str} ({time.time()-t0:.1f}s)', flush=True)

            print(f'=== {dataset} seed={seed} : classical ===', flush=True)
            r = train_classical(dataset, seed, num_qubits=config.DATASET_CONFIG[dataset]['num_qubits'])
            row = {k: v2 for k, v2 in r.items() if k not in ('all_val', 'all_test')}
            rows.append(row)
            print(f'  best={row["best_model"]} val_auc={row["val_auc"]:.4f} test_acc={row["test_acc"]:.4f} '
                  f'test_auc={row["test_auc"]:.4f}', flush=True)

            # checkpoint new rows only (separate file) so an interruption can't clobber prior datasets' results
            pd.DataFrame(rows).to_csv(OUT_CSV + '.partial', index=False)

    df = pd.DataFrame(rows)
    if os.path.exists(OUT_CSV):
        old = pd.read_csv(OUT_CSV)
        old = old[~old['dataset'].isin(datasets)]  # drop stale rows for the datasets we just reran
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(OUT_CSV, index=False)
    print(f'\nSaved {len(df)} total rows to {OUT_CSV}')
    return df


if __name__ == '__main__':
    ds_arg = sys.argv[1:] or None
    run_all(ds_arg)
