# Circuit expressibility, following Sim, Johnson & Aspuru-Guzik (2019):
# sample many random parameter pairs, build the empirical fidelity
# distribution P_PQC(F), compare to the analytic Haar-random fidelity
# distribution P_Haar(F) = (d-1)(1-F)^(d-2) via KL divergence.
# Expr = D_KL(P_PQC || P_Haar); lower = more expressive (closer to Haar-random).
#
# Computed over the full circuit (encoding + ansatz, both treated as
# randomly sampled) since that is the achievable state manifold this
# architecture's quantum layer can actually reach.

import os
import numpy as np
import pandas as pd
import pennylane as qml
from scipy.stats import entropy

import config
from qlayer import feature_to_qubit_assignment

BASE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(BASE, '..', 'results')

N_SAMPLES = 2000
N_BINS = 75


def haar_pdf(F, d):
    return (d - 1) * (1 - F) ** (d - 2)


def haar_binned_probs(d, bins):
    edges = np.linspace(0, 1, bins + 1)
    # CDF of Haar fidelity distribution is 1-(1-F)^(d-1)
    cdf = 1 - (1 - edges) ** (d - 1)
    probs = np.diff(cdf)
    return probs


def circuit_expressibility(num_qubits, num_features, num_layers=1, n_samples=N_SAMPLES, seed=0):
    assignment = feature_to_qubit_assignment(num_qubits, num_features)
    dev = qml.device('default.qubit', wires=num_qubits)

    @qml.qnode(dev)
    def statevec(x, w_ent, w_ry):
        for q in range(num_qubits):
            qml.Hadamard(wires=q)
        for (q, f_idx, axis) in assignment:
            (qml.RY if axis == 'Y' else qml.RZ)(x[f_idx], wires=q)
        for L in range(num_layers):
            for i in range(num_qubits - 1):
                qml.CRZ(w_ent[L][i], wires=[i, i + 1])
            for i in range(num_qubits):
                qml.RY(w_ry[L][i], wires=i)
        return qml.state()

    rng = np.random.RandomState(seed)
    d = 2 ** num_qubits
    fidelities = np.empty(n_samples)
    for i in range(n_samples):
        x1 = rng.uniform(-np.pi, np.pi, num_features)
        x2 = rng.uniform(-np.pi, np.pi, num_features)
        we1 = rng.uniform(-np.pi, np.pi, (num_layers, num_qubits - 1))
        we2 = rng.uniform(-np.pi, np.pi, (num_layers, num_qubits - 1))
        wr1 = rng.uniform(-np.pi, np.pi, (num_layers, num_qubits))
        wr2 = rng.uniform(-np.pi, np.pi, (num_layers, num_qubits))
        psi1 = statevec(x1, we1, wr1)
        psi2 = statevec(x2, we2, wr2)
        fidelities[i] = np.abs(np.vdot(np.array(psi1), np.array(psi2))) ** 2

    hist, edges = np.histogram(fidelities, bins=N_BINS, range=(0, 1), density=False)
    p_pqc = hist / hist.sum()
    p_haar = haar_binned_probs(d, N_BINS)

    eps = 1e-12
    expr = entropy(p_pqc + eps, p_haar + eps)  # KL(P_PQC || P_Haar)
    return expr, fidelities.mean(), fidelities.std()


def main():
    rows = []
    for ds, cfg in config.DATASET_CONFIG.items():
        nq = cfg['num_qubits']
        # infer num_features from the dataset config CSV via config module is not available here;
        # use the same values resource_costs.py used
        num_features = {'GBSG': 6, 'SEER': 5, 'WDBC': 30, 'ECG': 18, 'MRI': 30}[ds]
        expr, fmean, fstd = circuit_expressibility(nq, num_features)
        d = 2 ** nq
        # Reference expressibility of a maximally simple circuit (single RY per
        # qubit, product state, no entanglement) for context
        rows.append({'dataset': ds, 'num_qubits': nq, 'hilbert_dim': d,
                      'expressibility_KL': expr, 'mean_fidelity': fmean, 'std_fidelity': fstd})
        print(f'{ds}: n={nq} d={d} Expr(KL)={expr:.4f} mean_F={fmean:.4f} std_F={fstd:.4f}')

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, 'table_expressibility.csv'), index=False)
    return df


if __name__ == '__main__':
    main()
