# Aggregates results/raw/{runs,ablation,sample_efficiency}.csv into the final
# paper-ready tables, including paired Wilcoxon significance tests. This is
# the analysis behind the honest verdict: the enhancement gains are real
# (paper vs enhanced) but not attributable to anything quantum-specific
# (enhanced vs RFF-matched-dimension control is statistically indistinguishable),
# and there is no sample-efficiency advantage in the low-label regime.

import os
import pandas as pd
import numpy as np
from scipy.stats import wilcoxon

BASE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(BASE, '..', 'results')

runs = pd.read_csv(os.path.join(RESULTS, 'raw', 'runs.csv'))
abl = pd.read_csv(os.path.join(RESULTS, 'raw', 'ablation.csv'))
se = pd.read_csv(os.path.join(RESULTS, 'raw', 'sample_efficiency.csv'))

CONFIG_ORDER = ['paper', 'multibasis_only', 'skip_only', 'training_only', 'rff_control', 'enhanced', 'classical']


def ablation_ladder():
    all_df = pd.concat([runs[['dataset', 'config', 'seed', 'test_auc', 'test_acc']],
                         abl[['dataset', 'config', 'seed', 'test_auc', 'test_acc']]])
    ladder = all_df.groupby(['dataset', 'config']).agg(
        auc_mean=('test_auc', 'mean'), auc_std=('test_auc', 'std'),
        acc_mean=('test_acc', 'mean'), acc_std=('test_acc', 'std'),
    ).reindex(pd.MultiIndex.from_product([['GBSG', 'SEER', 'WDBC'], CONFIG_ORDER],
                                          names=['dataset', 'config']))
    ladder.to_csv(os.path.join(RESULTS, 'ablation_ladder.csv'))
    return ladder


def paired_tests():
    rows = []
    for ds in ['GBSG', 'SEER', 'WDBC']:
        def get(cfg, src):
            d = src[(src.dataset == ds) & (src.config == cfg)].sort_values('seed')
            return d['test_auc'].values

        enh, pap, cls = get('enhanced', runs), get('paper', runs), get('classical', runs)
        rff = get('rff_control', abl)

        for name, a, b in [('enhanced_vs_paper', enh, pap),
                            ('enhanced_vs_classical', enh, cls),
                            ('enhanced_vs_rff_control', enh, rff),
                            ('rff_control_vs_classical', rff, cls)]:
            try:
                p = wilcoxon(a, b).pvalue
            except Exception:
                p = float('nan')
            wins = int((a > b).sum())
            rows.append({'dataset': ds, 'comparison': name, 'a_mean': a.mean(), 'b_mean': b.mean(),
                         'a_wins_of_5': wins, 'wilcoxon_p': p})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, 'significance_tests.csv'), index=False)
    return df


def sample_efficiency_summary():
    rows = []
    for ds in ['GBSG', 'SEER', 'WDBC']:
        for frac in sorted(se.frac.unique()):
            h = se[(se.dataset == ds) & (se.config == 'enhanced') & (se.frac == frac)].sort_values('seed')['test_auc'].values
            c = se[(se.dataset == ds) & (se.config == 'classical') & (se.frac == frac)].sort_values('seed')['test_auc'].values
            n_train = se[(se.dataset == ds) & (se.config == 'enhanced') & (se.frac == frac)]['n_train'].iloc[0]
            try:
                p = wilcoxon(h, c).pvalue
            except Exception:
                p = float('nan')
            rows.append({'dataset': ds, 'frac': frac, 'n_train': n_train,
                         'hybrid_auc_mean': h.mean(), 'classical_auc_mean': c.mean(),
                         'hybrid_wins_of_5': int((h > c).sum()), 'wilcoxon_p': p})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, 'sample_efficiency_summary.csv'), index=False)
    return df


if __name__ == '__main__':
    print('=== Ablation ladder ===')
    print(ablation_ladder().round(4).to_string())
    print('\n=== Paired significance tests ===')
    print(paired_tests().round(4).to_string(index=False))
    print('\n=== Sample-efficiency summary ===')
    print(sample_efficiency_summary().round(4).to_string(index=False))
