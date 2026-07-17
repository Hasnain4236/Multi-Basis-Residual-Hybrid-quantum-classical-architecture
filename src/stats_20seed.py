# Full statistical analysis at n=20 seeds: means, sample std, 95% CI (Student's
# t, df=n-1), paired Wilcoxon signed-rank tests, and Holm-Bonferroni corrected
# p-values within each family of tests (Table 4's 20 tests; the 35-test
# sample-efficiency sweep).

import os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import wilcoxon

BASE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(BASE, '..', 'results')

runs = pd.read_csv(os.path.join(RESULTS, 'raw', 'runs.csv'))
abl = pd.read_csv(os.path.join(RESULTS, 'raw', 'ablation.csv'))
se = pd.read_csv(os.path.join(RESULTS, 'raw', 'sample_efficiency.csv'))

DATASETS = ['GBSG', 'SEER', 'WDBC', 'ECG', 'MRI']


def mean_ci(x, conf=0.95):
    x = np.asarray(x, dtype=float)
    n = len(x)
    m = x.mean()
    sd = x.std(ddof=1)
    se_ = sd / np.sqrt(n)
    tcrit = stats.t.ppf((1 + conf) / 2, df=n - 1)
    half = tcrit * se_
    return m, sd, m - half, m + half


def rank_biserial_effect_size(a, b):
    """Matched-pairs rank-biserial correlation for a paired Wilcoxon test:
    r = (R+ - R-) / T, where R+/R- are the summed ranks of positive/negative
    paired differences (ties in |diff| averaged, zero-differences excluded)
    and T = R+ + R-. r in [-1, 1]; |r| near 1 means a highly consistent
    effect, near 0 means the paired differences are as good as random sign."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    r_plus = ranks[d > 0].sum()
    r_minus = ranks[d < 0].sum()
    return (r_plus - r_minus) / (r_plus + r_minus)


def holm_bonferroni(pvals):
    """Return Holm-corrected p-values, same order as input."""
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        corrected = (m - rank) * pvals[idx]
        running_max = max(running_max, corrected)
        adj[idx] = min(running_max, 1.0)
    return adj


# ---------------------------------------------------------- headline table
print('=' * 100)
print('TABLE 1 (headline): mean, std, 95% CI, n=20')
print('=' * 100)
rows1 = []
for ds in DATASETS:
    for cfg in ['paper', 'enhanced', 'classical']:
        for metric in ['test_acc', 'test_auc']:
            x = runs[(runs.dataset == ds) & (runs.config == cfg)][metric].values
            m, sd, lo, hi = mean_ci(x)
            rows1.append({'dataset': ds, 'config': cfg, 'metric': metric, 'n': len(x),
                          'mean': m, 'std': sd, 'ci_lo': lo, 'ci_hi': hi})
            print(f'{ds:6s} {cfg:10s} {metric:10s} n={len(x):2d}  mean={m:.4f}  sd={sd:.4f}  '
                  f'95%CI=[{lo:.4f}, {hi:.4f}]')
df1 = pd.DataFrame(rows1)
df1.to_csv(os.path.join(RESULTS, 'table1_headline_ci.csv'), index=False)

# ---------------------------------------------------------- ablation ladder
print()
print('=' * 100)
print('TABLE 3 (ablation ladder): mean AUC, n=20')
print('=' * 100)
order = ['paper', 'multibasis_only', 'skip_only', 'training_only', 'rff_control', 'frozen_mlp_control',
         'enhanced', 'classical']
all_df = pd.concat([runs[['dataset', 'config', 'seed', 'test_auc']], abl[['dataset', 'config', 'seed', 'test_auc']]])
rows3 = []
for ds in DATASETS:
    row = {'dataset': ds}
    for cfg in order:
        x = all_df[(all_df.dataset == ds) & (all_df.config == cfg)]['test_auc'].values
        m, sd, lo, hi = mean_ci(x)
        row[cfg] = m
        row[f'{cfg}_ci'] = (lo, hi)
    rows3.append(row)
    print(f"{ds}: " + ' | '.join(f'{c}={row[c]:.4f}' for c in order))
df3 = pd.DataFrame(rows3)
df3.to_csv(os.path.join(RESULTS, 'table3_ablation_ci.csv'), index=False)

# ---------------------------------------------------------- Table 4 significance (Holm family of 20)
print()
print('=' * 100)
print('TABLE 4: paired Wilcoxon, n=20, with Holm-Bonferroni correction across all 20 tests')
print('=' * 100)
rows4 = []
for ds in DATASETS:
    def get(cfg, src):
        d = src[(src.dataset == ds) & (src.config == cfg)].sort_values('seed')
        return d['test_auc'].values
    enh, pap, cls = get('enhanced', runs), get('paper', runs), get('classical', runs)
    rff, fmlp = get('rff_control', abl), get('frozen_mlp_control', abl)
    for name, a, b in [('MBR-Hybrid vs. Base', enh, pap),
                        ('MBR-Hybrid vs. Classical', enh, cls),
                        ('MBR-Hybrid vs. RFF control', enh, rff),
                        ('MBR-Hybrid vs. Frozen-MLP control', enh, fmlp),
                        ('RFF control vs. Classical', rff, cls),
                        ('Frozen-MLP control vs. Classical', fmlp, cls)]:
        wins = int((a > b).sum())
        p = wilcoxon(a, b).pvalue
        r_eff = rank_biserial_effect_size(a, b)
        rows4.append({'dataset': ds, 'comparison': name, 'mean_a': a.mean(), 'mean_b': b.mean(),
                      'wins_of_n': wins, 'n': len(a), 'p_raw': p, 'effect_size_r': r_eff})
df4 = pd.DataFrame(rows4)
df4['p_holm'] = holm_bonferroni(df4['p_raw'].values)
df4.to_csv(os.path.join(RESULTS, 'table4_significance_holm.csv'), index=False)
for _, r in df4.iterrows():
    print(f"{r['dataset']:6s} {r['comparison']:32s} a={r['mean_a']:.4f} b={r['mean_b']:.4f} "
          f"wins={r['wins_of_n']}/{r['n']} r={r['effect_size_r']:+.3f} p_raw={r['p_raw']:.5f} p_holm={r['p_holm']:.5f}")

# ---------------------------------------------------------- sample-efficiency (Holm family of 35)
print()
print('=' * 100)
print('SAMPLE EFFICIENCY: per (dataset,frac) paired Wilcoxon, n=20, Holm-corrected across all 35')
print('=' * 100)
rows5 = []
for ds in DATASETS:
    for frac in sorted(se.frac.unique()):
        h = se[(se.dataset == ds) & (se.config == 'enhanced') & (se.frac == frac)].sort_values('seed')['test_auc'].values
        c = se[(se.dataset == ds) & (se.config == 'classical') & (se.frac == frac)].sort_values('seed')['test_auc'].values
        n_train = se[(se.dataset == ds) & (se.config == 'enhanced') & (se.frac == frac)]['n_train'].iloc[0]
        wins = int((h > c).sum())
        p = wilcoxon(h, c).pvalue
        r_eff = rank_biserial_effect_size(h, c)
        rows5.append({'dataset': ds, 'frac': frac, 'n_train': n_train, 'hybrid_mean': h.mean(),
                      'classical_mean': c.mean(), 'hybrid_wins_of_n': wins, 'n': len(h), 'p_raw': p,
                      'effect_size_r': r_eff})
df5 = pd.DataFrame(rows5)
df5['p_holm'] = holm_bonferroni(df5['p_raw'].values)
df5.to_csv(os.path.join(RESULTS, 'table5_sample_efficiency_holm.csv'), index=False)
for _, r in df5.iterrows():
    print(f"{r['dataset']:6s} frac={r['frac']:.2f} n={int(r['n_train']):5d}  hybrid={r['hybrid_mean']:.4f} "
          f"classical={r['classical_mean']:.4f} wins={r['hybrid_wins_of_n']}/{r['n']} r={r['effect_size_r']:+.3f} "
          f"p_raw={r['p_raw']:.5f} p_holm={r['p_holm']:.5f}")

total = len(df5)
h_wins = df5['hybrid_wins_of_n'].sum()
c_wins = total * 20 - h_wins
print()
print(f'TOTAL seed-level comparisons: {total*20}, hybrid wins: {h_wins}, classical wins: {c_wins}')
print(f'Any p_holm < 0.05 favoring hybrid? {((df5.hybrid_mean > df5.classical_mean) & (df5.p_holm < 0.05)).sum()}')
print(f'Any p_holm < 0.05 favoring classical? {((df5.classical_mean > df5.hybrid_mean) & (df5.p_holm < 0.05)).sum()} / {total}')

# ---------------------------------------------------------- noise robustness (finite-shot + calibrated noise)
print()
print('=' * 100)
print('NOISE ROBUSTNESS: exact vs finite-shot vs calibrated noise (BASELINE/TARGET/DESIRED), n=5 seeds')
print('=' * 100)
noise_cols = ['shots_auc', 'noise_baseline_auc', 'noise_target_auc', 'noise_desired_auc']
rows6 = []
for ds in DATASETS:
    for cfg in ['paper', 'enhanced']:
        d = runs[(runs.dataset == ds) & (runs.config == cfg) & runs['shots_auc'].notna()]
        row = {'dataset': ds, 'config': cfg, 'n_seeds': len(d), 'exact_auc': d['test_auc'].mean()}
        for c in noise_cols:
            row[c] = d[c].mean()
            row[f'{c}_delta_vs_exact'] = d[c].mean() - d['test_auc'].mean()
        rows6.append(row)
df6 = pd.DataFrame(rows6)
df6.to_csv(os.path.join(RESULTS, 'table6_noise_robustness.csv'), index=False)
for _, r in df6.iterrows():
    print(f"{r['dataset']:6s} {r['config']:10s} n={int(r['n_seeds'])}  exact={r['exact_auc']:.4f}  "
          f"shots={r['shots_auc']:.4f} ({r['shots_auc_delta_vs_exact']:+.4f})  "
          f"baseline={r['noise_baseline_auc']:.4f} ({r['noise_baseline_auc_delta_vs_exact']:+.4f})  "
          f"target={r['noise_target_auc']:.4f} ({r['noise_target_auc_delta_vs_exact']:+.4f})  "
          f"desired={r['noise_desired_auc']:.4f} ({r['noise_desired_auc_delta_vs_exact']:+.4f})")

print()
print('Mean |degradation| under BASELINE noise, paper vs enhanced:')
for cfg in ['paper', 'enhanced']:
    sub = df6[df6.config == cfg]
    print(f"  {cfg}: {sub['noise_baseline_auc_delta_vs_exact'].abs().mean():.4f}")
