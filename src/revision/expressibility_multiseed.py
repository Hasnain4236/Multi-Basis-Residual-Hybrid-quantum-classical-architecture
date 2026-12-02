# Expressibility with estimator uncertainty (R1: single-seed KL values in
# Table 10 differ by less than the estimator's seed-to-seed variability).
#
#   python src/revision/expressibility_multiseed.py --out <folder> [--n-seeds 10]
#
# For each dataset's circuit and for N sampling seeds:
#   uniform : encoding angles and weights uniform on [-pi, pi] (paper's setting)
#   data    : encoding angles drawn from the dataset's actual training-fold
#             feature vectors, weights uniform (data-induced expressibility)
# for three circuits: original (CRZ+RY), product state (CRZ removed), and the
# 3-layer re-uploading circuit. Reports mean and s.d. of KL over seeds.

import os
import sys
import argparse
import numpy as np
import pandas as pd
import pennylane as qml
from scipy.stats import entropy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
import config  # noqa: E402
from qlayer import feature_to_qubit_assignment  # noqa: E402
from expressibility import haar_binned_probs, N_BINS  # noqa: E402
from data import load_dataset  # noqa: E402
from rtrain import split  # noqa: E402


def make_statevec(n, d, kind, layers=3):
    asg = feature_to_qubit_assignment(n, d)
    dev = qml.device('default.qubit', wires=n)

    def enc(x):
        for (q, f, ax) in asg:
            (qml.RY if ax == 'Y' else qml.RZ)(x[f], wires=q)

    @qml.qnode(dev)
    def sv(x, w):
        for q in range(n):
            qml.Hadamard(wires=q)
        if kind in ('original', 'product'):
            enc(x)
            if kind == 'original':
                for i in range(n - 1):
                    qml.CRZ(w[n + i], wires=[i, i + 1])
            for i in range(n):
                qml.RY(w[i], wires=i)
        else:  # reupload
            k = 0
            for _ in range(layers):
                enc(x)
                for i in range(n):
                    qml.RY(w[k], wires=i)
                    qml.RZ(w[k + 1], wires=i)
                    k += 2
                for i in range(n - 1):
                    qml.CNOT(wires=[i, i + 1])
            for i in range(n):
                qml.RY(w[k + i], wires=i)
        return qml.state()
    nw = {'original': 2 * n - 1, 'product': n, 'reupload': 2 * n * layers + n}[kind]
    return sv, nw


def kl(n, d, kind, seed, N, Xpool=None):
    sv, nw = make_statevec(n, d, kind)
    rng = np.random.RandomState(seed)
    F = np.empty(N)
    for i in range(N):
        if Xpool is None:
            x1, x2 = rng.uniform(-np.pi, np.pi, d), rng.uniform(-np.pi, np.pi, d)
        else:
            x1, x2 = Xpool[rng.randint(len(Xpool))], Xpool[rng.randint(len(Xpool))]
        w1, w2 = rng.uniform(-np.pi, np.pi, nw), rng.uniform(-np.pi, np.pi, nw)
        F[i] = np.abs(np.vdot(np.array(sv(x1, w1)), np.array(sv(x2, w2)))) ** 2
    h, _ = np.histogram(F, bins=N_BINS, range=(0, 1))
    return entropy(h / h.sum() + 1e-12, haar_binned_probs(2 ** n, N_BINS) + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-seeds', type=int, default=10)
    ap.add_argument('--n-pairs', type=int, default=2000)
    a = ap.parse_args()
    rows = []
    for ds in ['GBSG', 'SEER', 'WDBC', 'ECG', 'MRI']:
        n = config.DATASET_CONFIG[ds]['num_qubits']
        X, Y, d = load_dataset(ds)
        Xtr = split(X, Y, 0, 'train')[0]
        for kind in ('original', 'product', 'reupload'):
            for mode in ('uniform', 'data'):
                v = [kl(n, d, kind, s, a.n_pairs, None if mode == 'uniform' else Xtr) for s in range(a.n_seeds)]
                rows.append({'dataset': ds, 'qubits': n, 'circuit': kind, 'angles': mode,
                             'kl_mean': np.mean(v), 'kl_sd': np.std(v, ddof=1), 'kl_min': np.min(v),
                             'kl_max': np.max(v), 'n_seeds': a.n_seeds})
                print(rows[-1], flush=True)
    os.makedirs(os.path.join(a.out, 'tables'), exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, 'tables', 'T_expressibility.csv'), index=False)


if __name__ == '__main__':
    main()
