# Noise / finite-shot evaluation at the full 20 seeds on the FULL test set,
# with inferential statistics (R1: the original 5-seed, 100-sample version
# was too small to interpret).
#
#   python src/revision/noise_eval20.py --out /content/drive/MyDrive/mbr_revision
#
# Needs the model states written by `run_revision.py --group headline`.
# Gate-level noise model is identical to QuantumLayer.forward_noisy; inputs
# are processed as one broadcast batch instead of a per-sample loop.
# Output: <out>/noise20.csv (one row per dataset/seed/arch/condition) and
# <out>/tables/T_noise.csv (paired Wilcoxon of AUC change vs exact, and of
# MBR change vs base change, with 95% CIs).

import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
import pennylane as qml
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
import config  # noqa: E402
from data import load_dataset, make_skip_features  # noqa: E402
from hybrid_model import HybridPaper, HybridEnhanced  # noqa: E402
from noise_calibration import CALIBRATION, SHOT_COUNT  # noqa: E402
from rtrain import split  # noqa: E402
from analyze_revision import paired, holm  # noqa: E402


def rebuild(arch, ds, seed, state_path):
    cfg = config.DATASET_CONFIG[ds]
    n = cfg['num_qubits']
    X, Y, d = load_dataset(ds)
    Xtr, Xva, Xte, Ytr, Yva, Yte = split(X, Y, seed, 'train')
    if arch == 'base':
        p = cfg['paper']
        m = HybridPaper(n, d, p['hidden_units'], p['hidden_layers'], p['activation'](), qmode='paper')
        S = None
    else:
        e = cfg['enhanced']
        _, _, S, k = make_skip_features(Xtr, Xva, Xte, config.SKIP_DIM, seed)
        m = HybridEnhanced(n, d, k, hidden=e['hidden'], depth=e['depth'], p_drop=e['p_drop'], qmode='enhanced')
    m.load_state_dict(torch.load(state_path))
    m.eval()
    return m, Xte, Yte, S


def qfeat(layer, X, cal=None, shots=None, seed=0):
    """Batched version of QuantumLayer.forward_noisy / forward_shots (same gates)."""
    w_ent, w_ry = layer.get_weights()
    n, L, obs, asg = layer.num_qubits, layer.num_layers, layer.observables, layer.assignment
    if cal is None:
        dev = qml.device('default.qubit', wires=n, shots=shots, seed=seed)
    else:
        dev = qml.device('default.mixed', wires=n)

    @qml.qnode(dev)
    def c(x):
        for q in range(n):
            if cal:
                qml.BitFlip(cal['state_prep_error'], wires=q)
            qml.Hadamard(wires=q)
            if cal:
                qml.DepolarizingChannel(cal['single_qubit_error'], wires=q)
        for (q, f, ax) in asg:
            (qml.RY if ax == 'Y' else qml.RZ)(x[:, f], wires=q)
            if cal:
                qml.DepolarizingChannel(cal['single_qubit_error'], wires=q)
        for l in range(L):
            for i in range(n - 1):
                qml.CRZ(w_ent[l][i], wires=[i, i + 1])
                if cal:
                    qml.DepolarizingChannel(cal['two_qubit_error'], wires=i)
                    qml.DepolarizingChannel(cal['two_qubit_error'], wires=i + 1)
            for i in range(n):
                qml.RY(w_ry[l][i], wires=i)
                if cal:
                    qml.DepolarizingChannel(cal['single_qubit_error'], wires=i)
        if cal:
            for q in range(n):
                qml.BitFlip(cal['measurement_error'], wires=q)
        return [qml.expval(o) for o in obs]
    return np.stack([np.asarray(v, float) for v in c(X)], axis=1)


def auc_from_q(model, q, S, y):
    with torch.no_grad():
        z = torch.tensor(q, dtype=torch.float32)
        if S is not None:
            z = torch.cat([z, torch.tensor(S, dtype=torch.float32)], dim=1)
        p = torch.sigmoid(model.head(z)).numpy().ravel()
    return roc_auc_score(y, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--datasets', nargs='*', default=['GBSG', 'SEER', 'WDBC', 'ECG', 'MRI'])
    ap.add_argument('--seeds', type=int, default=config.NUM_SEEDS)
    a = ap.parse_args()
    import glob
    for ds in a.datasets:
        csv = os.path.join(a.out, f'noise20__{ds}.csv')  # one file per dataset (parallel-safe)
        done = set()
        if os.path.exists(csv):
            d0 = pd.read_csv(csv)
            done = set(zip(d0.dataset, d0.seed, d0.arch))
        for seed in range(a.seeds):
            for arch in ('base', 'mbr'):
                if (ds, seed, arch) in done:
                    continue
                sp = os.path.join(a.out, 'states', arch, f'{ds}_s{seed}.pt')
                if not os.path.exists(sp):
                    print('missing', sp)
                    continue
                m, Xte, Yte, S = rebuild(arch, ds, seed, sp)
                with torch.no_grad():
                    exact_q = m.qlayer(torch.tensor(Xte, dtype=torch.float32)).numpy()
                rows = [{'condition': 'exact', 'auc': auc_from_q(m, exact_q, S, Yte)},
                        {'condition': f'shots{SHOT_COUNT}',
                         'auc': auc_from_q(m, qfeat(m.qlayer, Xte, shots=SHOT_COUNT, seed=seed), S, Yte)}]
                for lev, cal in CALIBRATION.items():
                    rows.append({'condition': lev, 'auc': auc_from_q(m, qfeat(m.qlayer, Xte, cal=cal), S, Yte)})
                df = pd.DataFrame(rows).assign(dataset=ds, seed=seed, arch=arch, n_test=len(Yte))
                df.to_csv(csv, mode='a', header=not os.path.exists(csv), index=False)
                print(ds, seed, arch, dict(zip(df.condition, df.auc.round(4))), flush=True)

    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.out, 'noise20__*.csv')))],
                  ignore_index=True)
    piv = d.pivot_table(index=['dataset', 'arch', 'seed'], columns='condition', values='auc')
    rows = []
    for ds in d.dataset.unique():
        for cond in [c for c in piv.columns if c != 'exact']:
            delta = {}
            for arch in ('base', 'mbr'):
                t = piv.loc[(ds, arch)]
                delta[arch] = t[cond] - t['exact']
                r = paired(t[cond], t['exact'])
                rows.append({'dataset': ds, 'condition': cond, 'test': f'{arch}: noisy - exact', **r})
            r = paired(delta['mbr'], delta['base'])
            rows.append({'dataset': ds, 'condition': cond, 'test': 'delta_mbr - delta_base', **r})
    T = pd.DataFrame(rows)
    T['p_two_holm'] = holm(T.p_two.values)
    os.makedirs(os.path.join(a.out, 'tables'), exist_ok=True)
    T.to_csv(os.path.join(a.out, 'tables', 'T_noise.csv'), index=False)
    print('written T_noise.csv')


if __name__ == '__main__':
    main()
