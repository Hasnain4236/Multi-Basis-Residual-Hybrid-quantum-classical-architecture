# Resumable runner for every revision experiment.
#
#   python src/revision/run_revision.py --group controls --out /content/drive/MyDrive/mbr_revision
#   python src/revision/run_revision.py --group reupload --datasets GBSG WDBC ECG --out ...
#
# Every finished run appends one row to <out>/<group>__<dataset>.csv and writes its
# predictions to <out>/preds/<cell>/<dataset>_s<seed>[_f<frac>].npz. On
# restart, (cell, dataset, seed, frac) keys already in the CSV are skipped,
# so a Colab disconnect never repeats completed work.
#
# Groups (R1 = Reviewer 1 comment it answers):
#   headline : base + MBR rerun (saves model state for the 20-seed noise
#              evaluation and predictions for Brier), MBR best-of-3 inits
#              (R1 asymmetric tuning)
#   controls : full 2x2x2 ablation grid incl. leave-one-out cells, residual
#              only, product-state circuit, trainable classical maps,
#              spectrum-matched RFF, each fixed RFF/frozen-MLP setting
#   protocol : pre-fix vs post-fix (leaky normalization for base and MBR,
#              seven-model classical under both normalizations)
#   sampleeff: matched controls added to the training-set-size sweep
#   reupload : protocol applied to a data re-uploading circuit with
#              entanglers between encoding layers

import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
import config  # noqa: E402
from rtrain import train_cell  # noqa: E402
from rclassical import run_classical  # noqa: E402

ALL_DS = ['GBSG', 'SEER', 'WDBC', 'ECG', 'MRI']
FRACTIONS = [0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
GAMMAS, HIDDENS = [0.3, 1.0, 3.0], [16, 32, 64]
RU_LAYERS = 3


def S(recipe, readout, residual, extractor='quantum', **kw):
    d = {'recipe': recipe, 'readout': readout, 'residual': residual, 'extractor': extractor}
    d.update(kw)
    return d


def cells(group):
    c = {}
    if group == 'headline':
        c['base'] = S('base', 'Z', False)
        c['mbr'] = S('mod', 'MB', True)
        c['mbr_init1'] = S('mod', 'MB', True, init_offset=1)
        c['mbr_init2'] = S('mod', 'MB', True, init_offset=2)
    elif group == 'controls':
        # original single-component cells, rerun in the same environment as
        # the 'headline' group (published runs are not bit-reproducible
        # across torch/PennyLane versions, so all paired cells are rerun)
        c['MB_nores_base'] = S('base', 'MB', False)     # multi-basis only
        c['Z_res_base'] = S('base', 'Z', True)          # residual only (base recipe)
        c['Z_nores_mod'] = S('mod', 'Z', False)         # training recipe only
        # leave-one-out cells completing the 2x2x2 grid
        c['loo_Z_res_mod'] = S('mod', 'Z', True)        # M(Z,1,mod)  R1 1(b)
        c['loo_MB_nores_mod'] = S('mod', 'MB', False)   # M(MB,0,mod)
        c['loo_MB_res_base'] = S('base', 'MB', True)    # M(MB,1,base)
        c['residual_only'] = S('mod', 'MB', True, 'none')                     # R1 1(a)
        c['product_state'] = S('mod', 'MB', True, 'product')                  # R1 1(c)
        c['trainable_rff'] = S('mod', 'MB', True, 'trainable_rff', ext_kw={'gamma': 1.0})  # R1 1(d)
        c['trainable_phase'] = S('mod', 'MB', True, 'trainable_phase', ext_kw={'K': 1})    # R1 1(d)
        c['rff_spectral'] = S('mod', 'MB', True, 'rff_spectral', ext_kw={'K': 1})          # R1 1(e)
        for g in GAMMAS:                                                       # R1 asymmetric tuning
            c[f'rff_g{g}'] = S('mod', 'MB', True, 'rff', ext_kw={'gamma': g})
        for h in HIDDENS:
            c[f'fmlp_h{h}'] = S('mod', 'MB', True, 'frozen_mlp', ext_kw={'hidden': h})
    elif group == 'nores':
        # every feature map WITHOUT the residual path (rho = 0), so the head
        # must use g(x); compare with loo_MB_nores_mod (the circuit, rho = 0)
        c['nores_product_state'] = S('mod', 'MB', False, 'product')
        c['nores_trainable_rff'] = S('mod', 'MB', False, 'trainable_rff', ext_kw={'gamma': 1.0})
        c['nores_trainable_phase'] = S('mod', 'MB', False, 'trainable_phase', ext_kw={'K': 1})
        c['nores_rff_spectral'] = S('mod', 'MB', False, 'rff_spectral', ext_kw={'K': 1})
        for g in GAMMAS:
            c[f'nores_rff_g{g}'] = S('mod', 'MB', False, 'rff', ext_kw={'gamma': g})
        for h in HIDDENS:
            c[f'nores_fmlp_h{h}'] = S('mod', 'MB', False, 'frozen_mlp', ext_kw={'hidden': h})
    elif group == 'protocol':
        c['base_leaky'] = S('base', 'Z', False, norm='leaky')
        c['mbr_leaky'] = S('mod', 'MB', True, norm='leaky')
    elif group == 'sampleeff':
        for g in GAMMAS:
            c[f'se_rff_g{g}'] = S('mod', 'MB', True, 'rff', ext_kw={'gamma': g})
        for h in HIDDENS:
            c[f'se_fmlp_h{h}'] = S('mod', 'MB', True, 'frozen_mlp', ext_kw={'hidden': h})
        c['se_residual_only'] = S('mod', 'MB', True, 'none')
        c['se_mbr'] = S('mod', 'MB', True)  # MBR rerun in the same environment
    elif group == 'reupload':
        kw = {'ext_kw': {'layers': RU_LAYERS}}
        c['ru_base'] = S('base', 'Z', False, 'reupload', **kw)
        c['ru_mbr'] = S('mod', 'MB', True, 'reupload', **kw)
        c['ru_mbr_noent'] = S('mod', 'MB', True, 'reupload_noent', **kw)
        c['ru_rff_spectral'] = S('mod', 'MB', True, 'rff_spectral', ext_kw={'K': RU_LAYERS})
        # RFF / frozen-MLP / residual-only controls are circuit independent:
        # reuse the 'controls' group rows for the same dataset and seed.
    else:
        raise ValueError(group)
    return c


SAVE_STATE = {'base', 'mbr'}  # needed by noise_eval20.py


def done_keys(csv):
    if not os.path.exists(csv):
        return set()
    df = pd.read_csv(csv)
    fr = df['frac'].fillna(-1) if 'frac' in df else [-1] * len(df)
    return set(zip(df['cell'], df['dataset'], df['seed'], fr))


def append_row(csv, row):
    df = pd.DataFrame([row])
    header = not os.path.exists(csv)
    if not header:  # keep columns aligned with the existing file
        cols = list(pd.read_csv(csv, nrows=0).columns)
        for k in df.columns:
            if k not in cols:
                cols.append(k)
        if cols != list(pd.read_csv(csv, nrows=0).columns):
            old = pd.read_csv(csv)
            pd.concat([old, df], ignore_index=True)[cols].to_csv(csv, index=False)
            return
        df = df.reindex(columns=cols)
    df.to_csv(csv, mode='a', header=header, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--group', required=True,
                    choices=['headline', 'controls', 'protocol', 'sampleeff', 'reupload', 'nores'])
    ap.add_argument('--out', required=True, help='results folder, e.g. on Google Drive')
    ap.add_argument('--datasets', nargs='*')
    ap.add_argument('--seeds', type=int, default=config.NUM_SEEDS)
    ap.add_argument('--cells', nargs='*', help='run only these cells of the group')
    a = ap.parse_args()

    default_ds = ['GBSG', 'WDBC', 'ECG'] if a.group == 'reupload' else ALL_DS
    datasets = a.datasets or default_ds
    os.makedirs(a.out, exist_ok=True)
    import platform, sklearn, pennylane  # record the environment for the paper
    with open(os.path.join(a.out, 'environment.json'), 'w') as f:
        json.dump({'python': platform.python_version(), 'torch': torch.__version__,
                   'pennylane': pennylane.__version__, 'sklearn': sklearn.__version__,
                   'numpy': np.__version__, 'cuda': torch.cuda.is_available()}, f, indent=1)
    # one CSV per (group, dataset): separate processes may run different
    # datasets of the same group in parallel without clobbering each other
    # (never run the SAME group+dataset twice at once).
    cs = cells(a.group)
    if a.cells:
        cs = {k: v for k, v in cs.items() if k in a.cells}
    fracs = FRACTIONS if a.group == 'sampleeff' else [None]

    for ds in datasets:
        csv = os.path.join(a.out, f'{a.group}__{ds}.csv')
        done = done_keys(csv)
        for seed in range(a.seeds):
            if a.group == 'protocol':
                for norm in ('leaky', 'train'):
                    key = (f'classical_{norm}', ds, seed, -1)
                    if key in done:
                        continue
                    for r in run_classical(ds, seed, norm):
                        append_row(csv, {'cell': f'classical_{norm}', 'frac': -1, **r})
                    print(f'{ds} s={seed} classical_{norm} done', flush=True)
            for name, spec in cs.items():
                for frac in fracs:
                    fkey = -1 if frac is None else frac
                    if (name, ds, seed, fkey) in done:
                        continue
                    t0 = time.time()
                    sp = dict(spec, frac=frac)
                    row, model, ex = train_cell(sp, ds, seed)
                    tag = f'{ds}_s{seed}' + ('' if frac is None else f'_f{frac}')
                    pdir = os.path.join(a.out, 'preds', name)
                    os.makedirs(pdir, exist_ok=True)
                    np.savez_compressed(os.path.join(pdir, tag + '.npz'), y_val=ex['y_val'], p_val=ex['p_val'],
                                        y_test=ex['y_test'], p_test=ex['p_test'])
                    if a.group == 'headline' and name in SAVE_STATE:
                        sdir = os.path.join(a.out, 'states', name)
                        os.makedirs(sdir, exist_ok=True)
                        torch.save(model.state_dict(), os.path.join(sdir, tag + '.pt'))
                    append_row(csv, {'cell': name, 'frac': fkey, 'spec': json.dumps(spec), **row})
                    print(f'{ds} s={seed} {name}' + ('' if frac is None else f' f={frac}') +
                          f': auc={row["test_auc"]:.4f} ({time.time() - t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
