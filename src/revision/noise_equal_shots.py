"""Re-score MBR-Hybrid with the same TOTAL shot budget as the base architecture.

noise_eval20.py uses 1,024 shots per measurement setting; MBR-Hybrid needs three
settings (X, Y, Z bases), so it spends 3 x 1,024 shots per input against 1,024 for
the base architecture. Here MBR-Hybrid gets 341 shots per setting (1,023 in total).
Writes noise_eq__<dataset>.csv with one row per seed.
"""
import argparse
import os
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from noise_eval20 import auc_from_q, qfeat, rebuild  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import config  # noqa: E402

EQ_SHOTS = 341


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--datasets', nargs='*', default=['GBSG', 'SEER', 'WDBC', 'ECG', 'MRI'])
    ap.add_argument('--seeds', type=int, default=config.NUM_SEEDS)
    a = ap.parse_args()
    for ds in a.datasets:
        csv = os.path.join(a.out, f'noise_eq__{ds}.csv')
        done = set(pd.read_csv(csv).seed) if os.path.exists(csv) else set()
        for seed in range(a.seeds):
            if seed in done:
                continue
            sp = os.path.join(a.out, 'states', 'mbr', f'{ds}_s{seed}.pt')
            m, Xte, Yte, S = rebuild('mbr', ds, seed, sp)
            with torch.no_grad():
                exact_q = m.qlayer(torch.tensor(Xte, dtype=torch.float32)).numpy()
            row = {'dataset': ds, 'seed': seed, 'arch': 'mbr', 'n_test': len(Yte),
                   'exact': auc_from_q(m, exact_q, S, Yte),
                   f'shots{EQ_SHOTS}': auc_from_q(m, qfeat(m.qlayer, Xte, shots=EQ_SHOTS, seed=seed), S, Yte)}
            pd.DataFrame([row]).to_csv(csv, mode='a', header=not os.path.exists(csv), index=False)
            print(ds, seed, {k: round(v, 4) for k, v in row.items() if isinstance(v, float)}, flush=True)


if __name__ == '__main__':
    main()
