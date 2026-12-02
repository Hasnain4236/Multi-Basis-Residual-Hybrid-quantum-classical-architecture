"""Print the corrected-resampled-test view of the main comparisons (for writing the text)."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_paper_assets as A  # noqa: E402
from analyze_revision import holm, load  # noqa: E402

out = sys.argv[1]
allq = pd.concat([load(out, 'headline'), load(out, 'controls')], ignore_index=True)
P = load(out, 'protocol')
keys = [k for k, _ in A.CORE] + [k for k, _ in A.EXTRA]
T = A.paired_family(allq, P, A.DS, keys)
T['p_holm_c'] = holm(T.p_two_c.values)
T['p_gt_holm_c'] = holm(T.p_a_gt_b_c.values)
pd.set_option('display.width', 250)
cols = ['dataset', 'B', 'diff', 'diff_lo', 'diff_hi', 'diff_lo_c', 'diff_hi_c', 'p_holm', 'p_holm_c',
        'p_gt_holm_c', 'p_tost_0.01', 'p_tost_c_0.01', 'p_tost_c_0.02']
print(T[cols].round(4).to_string())

# protocol (Table 5): corrected p for each condition
rows = []
for ds in A.DS:
    for lab, mk, norm, by in [('(i)', 'mbr_leaky', 'leaky', 'test_auc'), ('(iii)', 'mbr', 'train', 'val_auc')]:
        mb = A.by_seed(allq, mk, ds)
        cl = A.classical_selected(P, ds, norm, by)
        rows.append({'dataset': ds, 'protocol': lab, **A.paired(mb, cl)})
R = pd.DataFrame(rows)
R['p_holm_c'] = holm(R.p_two_c.values)
print(R[['dataset', 'protocol', 'diff', 'diff_lo_c', 'diff_hi_c', 'p_two_c', 'p_holm_c', 'p_tost_c_0.01']].round(4).to_string())

# re-uploading: no-CNOT equivalence
RU = load(out, 'reupload')
allr = pd.concat([allq, RU], ignore_index=True)
TR = A.paired_family(allr, P, ['GBSG', 'WDBC', 'ECG'], ['ru_mbr_noent', 'ru_rff_spectral', 'rff_selected',
                                                       'fmlp_selected', 'residual_only', 'classical_valsel'],
                     a_key='ru_mbr')
TR['p_holm_c'] = holm(TR.p_two_c.values)
print(TR[['dataset', 'B', 'diff', 'diff_lo_c', 'diff_hi_c', 'p_holm_c', 'p_tost_c_0.01', 'p_tost_c_0.02']].round(4).to_string())
