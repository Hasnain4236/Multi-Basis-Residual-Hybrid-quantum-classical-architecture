# Builds every revision table from the run_revision.py outputs.
#
#   python src/revision/analyze_revision.py --out /content/drive/MyDrive/mbr_revision
#
# Writes <out>/tables/*.csv:
#   T_cells.csv        mean test AUC / Brier [95% CI] for every cell
#   T_paired.csv       MBR vs every comparator: paired diff + 95% CI, raw and
#                      Holm two-sided Wilcoxon p, one-sided p (MBR > comp),
#                      TOST p at margins 0.005/0.01/0.02, rank-biserial r, wins
#   T_protocol.csv     (i) original, (ii) fix 1 only, (iii) both fixes
#   T_sampleeff.csv    MBR vs matched controls / residual-only per fraction
#   T_reupload.csv     protocol applied to the re-uploading circuit

import os
import argparse
import numpy as np
import pandas as pd
from scipy import stats

DS = ['GBSG', 'SEER', 'WDBC', 'ECG', 'MRI', 'ECG_TRIM']
MARGINS = [0.005, 0.01, 0.02]


def ci95(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan, np.nan
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    t = stats.t.ppf(0.975, len(x) - 1)
    return m, m - t * se, m + t * se


def rank_biserial(d):
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    rp, rm = r[d > 0].sum(), r[d < 0].sum()
    return (rp - rm) / (rp + rm)


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.where(ok)[0][np.argsort(p[ok])]
    K, run = len(idx), 0.0
    for j, i in enumerate(idx):
        run = max(run, min(1.0, (K - j) * p[i]))
        out[i] = run
    return out


def paired(a, b):
    """a, b: Series indexed by seed. Returns stats for d = a - b."""
    j = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna()
    d = (j.a - j.b).values
    n = len(d)
    m, lo, hi = ci95(d)
    se = d.std(ddof=1) / np.sqrt(n)
    res = {'n': n, 'mean_a': j.a.mean(), 'mean_b': j.b.mean(), 'diff': m, 'diff_lo': lo, 'diff_hi': hi,
           'wins_a': int((d > 0).sum()), 'r_rb': rank_biserial(d)}
    nz = d[d != 0]
    res['p_two'] = stats.wilcoxon(nz).pvalue if len(nz) else 1.0
    res['p_a_gt_b'] = stats.wilcoxon(nz, alternative='greater').pvalue if len(nz) else 1.0
    for M in MARGINS:  # paired TOST (two one-sided t-tests)
        p1 = stats.t.sf((m + M) / se, n - 1) if se > 0 else 0.0
        p2 = stats.t.cdf((m - M) / se, n - 1) if se > 0 else 0.0
        res[f'p_tost_{M}'] = max(p1, p2)
    # Corrected resampled t-test (Nadeau & Bengio, 2003): the seeds re-split one
    # dataset, so test sets overlap and the per-seed differences are not
    # independent; inflate the variance by (1/J + n_test/n_train) instead of 1/J.
    se_c = d.std(ddof=1) * np.sqrt(1.0 / n + NB_RATIO) if n > 1 else np.nan
    tq = stats.t.ppf(0.975, n - 1)
    res['diff_lo_c'], res['diff_hi_c'] = m - tq * se_c, m + tq * se_c
    res['p_two_c'] = 2 * stats.t.sf(abs(m) / se_c, n - 1) if se_c > 0 else 1.0
    res['p_a_gt_b_c'] = stats.t.sf(m / se_c, n - 1) if se_c > 0 else 1.0
    for M in MARGINS:
        p1 = stats.t.sf((m + M) / se_c, n - 1) if se_c > 0 else 0.0
        p2 = stats.t.cdf((m - M) / se_c, n - 1) if se_c > 0 else 0.0
        res[f'p_tost_c_{M}'] = max(p1, p2)
    return res


# n_test / n_train of the 49/21/30 split (training fold only: the conservative choice)
NB_RATIO = 0.30 / 0.49


def load(out, group):
    import glob
    fs = sorted(glob.glob(os.path.join(out, f'{group}__*.csv')))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def by_seed(df, cell, ds, col='test_auc', frac=-1):
    s = df[(df.cell == cell) & (df.dataset == ds) & (df.frac.fillna(-1) == frac)]
    return s.set_index('seed')[col]


def select_by_val(df, cells, ds, frac=-1):
    """Per seed, pick the cell with the best validation AUC (control tuning)."""
    s = df[df.cell.isin(cells) & (df.dataset == ds) & (df.frac.fillna(-1) == frac)]
    if s.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    best = s.loc[s.groupby('seed').val_auc.idxmax()].set_index('seed')
    return best.test_auc, best.test_brier


def classical_selected(proto, ds, norm, by):
    if proto.empty:  # protocol group not run (yet)
        return pd.Series(dtype=float)
    s = proto[(proto.cell == f'classical_{norm}') & (proto.dataset == ds)]
    if s.empty:
        return pd.Series(dtype=float)
    best = s.loc[s.groupby('seed')[by].idxmax()].set_index('seed')
    return best.test_auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    H, C, P, SE, RU = (load(a.out, g) for g in ('headline', 'controls', 'protocol', 'sampleeff', 'reupload'))
    if H.empty and C.empty and P.empty:
        raise SystemExit(f'No <group>__<dataset>.csv results found in {a.out}')
    allq = pd.concat([x for x in (H, C, P) if not x.empty], ignore_index=True)
    tdir = os.path.join(a.out, 'tables')
    os.makedirs(tdir, exist_ok=True)
    rff = [c for c in allq.cell.unique() if c.startswith('rff_g')]
    fmlp = [c for c in allq.cell.unique() if c.startswith('fmlp_h')]

    # ---- per-cell means ------------------------------------------------
    rows = []
    for ds in DS:
        for cell in sorted(allq.cell.unique()):
            if cell.startswith('classical'):
                continue
            s = allq[(allq.cell == cell) & (allq.dataset == ds)]
            if s.empty:
                continue
            m, lo, hi = ci95(s.test_auc)
            b, blo, bhi = ci95(s.test_brier)
            rows.append({'dataset': ds, 'cell': cell, 'n': len(s), 'auc': m, 'auc_lo': lo, 'auc_hi': hi,
                         'brier': b, 'brier_lo': blo, 'brier_hi': bhi,
                         'params_total': s.params_total.iloc[0], 'params_extractor': s.params_extractor.iloc[0]})
        for lab, cs in (('rff_selected', rff), ('fmlp_selected', fmlp), ('mbr_best_of_3', ['mbr', 'mbr_init1', 'mbr_init2'])):
            auc, br = select_by_val(allq, cs, ds)
            if len(auc):
                m, lo, hi = ci95(auc)
                rows.append({'dataset': ds, 'cell': lab, 'n': len(auc), 'auc': m, 'auc_lo': lo, 'auc_hi': hi,
                             'brier': br.mean()})
        cl = classical_selected(P, ds, 'train', 'val_auc')
        if len(cl):
            m, lo, hi = ci95(cl)
            rows.append({'dataset': ds, 'cell': 'classical_valsel', 'n': len(cl), 'auc': m, 'auc_lo': lo, 'auc_hi': hi})
    pd.DataFrame(rows).to_csv(os.path.join(tdir, 'T_cells.csv'), index=False)

    # ---- paired comparisons (one Holm family) ---------------------------
    comps = ['base', 'residual_only', 'product_state', 'loo_Z_res_mod', 'loo_MB_nores_mod', 'loo_MB_res_base',
             'trainable_rff', 'trainable_phase', 'rff_spectral'] + rff + fmlp
    rows = []
    for ds in DS:
        mbr = by_seed(allq, 'mbr', ds)
        if mbr.empty:
            continue
        sets = {c: by_seed(allq, c, ds) for c in comps}
        sets['rff_selected'] = select_by_val(allq, rff, ds)[0]
        sets['fmlp_selected'] = select_by_val(allq, fmlp, ds)[0]
        sets['classical_valsel'] = classical_selected(P, ds, 'train', 'val_auc')
        for c, s in sets.items():
            if len(s):
                rows.append({'dataset': ds, 'A': 'mbr', 'B': c, **paired(mbr, s)})
        best3 = select_by_val(allq, ['mbr', 'mbr_init1', 'mbr_init2'], ds)[0]
        for c in ('rff_selected', 'fmlp_selected'):
            if len(best3) and len(sets[c]):
                rows.append({'dataset': ds, 'A': 'mbr_best_of_3', 'B': c, **paired(best3, sets[c])})
    T = pd.DataFrame(rows)
    if not T.empty:
        T['p_two_holm'] = holm(T.p_two.values)
        T['p_a_gt_b_holm'] = holm(T.p_a_gt_b.values)
    T.to_csv(os.path.join(tdir, 'T_paired.csv'), index=False)

    # ---- leakage protocol table ----------------------------------------
    rows = []
    for ds in DS:
        conds = {
            '(i) original': (by_seed(allq, 'mbr_leaky', ds), by_seed(allq, 'base_leaky', ds),
                             classical_selected(P, ds, 'leaky', 'test_auc')),
            '(ii) fix 1 only': (by_seed(allq, 'mbr', ds), by_seed(allq, 'base', ds),
                                classical_selected(P, ds, 'train', 'test_auc')),
            '(iii) both fixes': (by_seed(allq, 'mbr', ds), by_seed(allq, 'base', ds),
                                 classical_selected(P, ds, 'train', 'val_auc')),
        }
        for lab, (mb, ba, cl) in conds.items():
            if len(mb) and len(cl):
                r = paired(mb, cl)
                rows.append({'dataset': ds, 'protocol': lab, 'base_auc': ba.mean(), 'mbr_auc': r['mean_a'],
                             'classical_auc': r['mean_b'], 'mbr_minus_classical': r['diff'],
                             'ci_lo': r['diff_lo'], 'ci_hi': r['diff_hi'], 'mbr_wins': r['wins_a'],
                             'p_raw': r['p_two']})
    TP = pd.DataFrame(rows)
    if not TP.empty:
        TP['p_holm'] = holm(TP.p_raw.values)
    TP.to_csv(os.path.join(tdir, 'T_protocol.csv'), index=False)

    # ---- sample efficiency ---------------------------------------------
    rows = []
    if not SE.empty:
        se_rff = [c for c in SE.cell.unique() if c.startswith('se_rff')]
        se_fm = [c for c in SE.cell.unique() if c.startswith('se_fmlp')]
        for ds in DS:
            for f in sorted(SE.frac.unique()):
                mbr = by_seed(SE, 'se_mbr', ds, frac=f)
                if mbr.empty:
                    continue
                for lab, s in (('rff_selected', select_by_val(SE, se_rff, ds, f)[0]),
                               ('fmlp_selected', select_by_val(SE, se_fm, ds, f)[0]),
                               ('residual_only', by_seed(SE, 'se_residual_only', ds, frac=f))):
                    if len(s):
                        rows.append({'dataset': ds, 'frac': f, 'B': lab, **paired(mbr, s)})
    TS = pd.DataFrame(rows)
    if not TS.empty:
        TS['p_two_holm'] = holm(TS.p_two.values)
    TS.to_csv(os.path.join(tdir, 'T_sampleeff.csv'), index=False)

    # ---- re-uploading circuit ------------------------------------------
    rows = []
    if not RU.empty:
        for ds in RU.dataset.unique():
            ru = by_seed(RU, 'ru_mbr', ds)
            sets = {'ru_base': by_seed(RU, 'ru_base', ds), 'ru_mbr_noent': by_seed(RU, 'ru_mbr_noent', ds),
                    'ru_rff_spectral': by_seed(RU, 'ru_rff_spectral', ds),
                    'rff_selected': select_by_val(allq, rff, ds)[0], 'fmlp_selected': select_by_val(allq, fmlp, ds)[0],
                    'residual_only': by_seed(allq, 'residual_only', ds), 'mbr_original_circuit': by_seed(allq, 'mbr', ds),
                    'classical_valsel': classical_selected(P, ds, 'train', 'val_auc')}
            for c, s in sets.items():
                if len(s):
                    rows.append({'dataset': ds, 'A': 'ru_mbr', 'B': c, **paired(ru, s)})
    TR = pd.DataFrame(rows)
    if not TR.empty:
        TR['p_two_holm'] = holm(TR.p_two.values)
        TR['p_a_gt_b_holm'] = holm(TR.p_a_gt_b.values)
    TR.to_csv(os.path.join(tdir, 'T_reupload.csv'), index=False)
    print('Tables written to', tdir)


if __name__ == '__main__':
    main()
