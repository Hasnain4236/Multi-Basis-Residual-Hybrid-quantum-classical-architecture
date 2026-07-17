# Analytical projection: how do quantum-ansatz parameters, multi-basis
# measurement count, and classical-head parameters scale with qubit count,
# holding this study's fixed classical-head architecture (hidden=64, depth=2,
# skip_dim=4) constant? Answers "does the quantum share of the model grow
# with more qubits" without retraining anything.

import os
import pandas as pd
import config
from hybrid_model import HybridEnhanced

BASE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(BASE, '..', 'results')

QUBIT_COUNTS = [2, 4, 8, 16, 32]
NUM_FEATURES_REF = 64  # >= max tested qubit count (required by the feature-to-qubit assignment),
                        # held fixed across all rows to isolate the qubit-count effect


def main():
    rows = []
    for nq in QUBIT_COUNTS:
        ecfg = {'hidden': 64, 'depth': 2, 'p_drop': 0.2}
        model = HybridEnhanced(num_qubits=nq, num_features=NUM_FEATURES_REF, skip_dim=config.SKIP_DIM,
                                hidden=ecfg['hidden'], depth=ecfg['depth'], p_drop=ecfg['p_drop'])
        ansatz_params = sum(p.numel() for p in model.qlayer.parameters() if p.requires_grad)
        classical_params = sum(p.numel() for p in model.head.parameters() if p.requires_grad)
        total = ansatz_params + classical_params
        n_measurements = model.qlayer.n_outputs
        rows.append({
            'num_qubits': nq, 'n_measurements_multibasis': n_measurements,
            'ansatz_params': ansatz_params, 'classical_head_params': classical_params,
            'total_params': total, 'quantum_share_pct': round(100 * ansatz_params / total, 4),
        })
        print(f'n_qubits={nq:3d}  measurements={n_measurements:3d}  ansatz_params={ansatz_params:3d}  '
              f'classical_params={classical_params:5d}  quantum_share={100*ansatz_params/total:.3f}%')

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, 'table_scaling_projection.csv'), index=False)
    return df


if __name__ == '__main__':
    main()
