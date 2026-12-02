# Benchmark-validity checks for ECG and MRI (R1 "Validity of the ECG and MRI
# benchmarks").
#
# ECG  python src/revision/dataset_audit.py ecg --raw data/raw/ecg --out <folder>
#   Kaggle PTB beats are zero-padded to 187 samples (125 Hz), so features
#   computed on the padded vector partly encode beat length (heart rate).
#   Reports: effective-length distribution per class, ROC-AUC of length
#   alone, Spearman correlation of every feature with length, and writes
#   data/datasets/ECG_TRIM.csv with the same 18 features computed on the
#   unpadded beat (same subsample), so the whole protocol can be rerun with
#   `--datasets ECG_TRIM`.
#
# MRI  python src/revision/dataset_audit.py mri --raw data/raw/mri/extracted --out <folder>
#   Kaggle brain-tumor MRI merges several public sources. Reports per class:
#   original image size and colour mode (source fingerprints), exact
#   duplicates (pixel hash) and near-duplicates (64-bit average hash) within
#   and across classes, and, by matching MRI.csv rows to source files via
#   their feature vectors, how many near-duplicate groups straddle the
#   train/test split of each seed. Also ROC-AUC of image-size-only features
#   for the label (a high value means source can stand in for pathology).

import os
import sys
import glob
import hashlib
import argparse
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..')
sys.path.insert(0, SRC)
sys.path.insert(0, HERE)


def ecg(raw, out):
    import prepare_ecg as pe
    normal = pd.read_csv(os.path.join(raw, 'ptbdb_normal.csv'), header=None)
    abnormal = pd.read_csv(os.path.join(raw, 'ptbdb_abnormal.csv'), header=None)
    normal['Y'], abnormal['Y'] = 0, 1
    df = pd.concat([normal, abnormal], ignore_index=True).rename(columns={187: 'orig_label'})
    rng = np.random.RandomState(pe.SEED)  # identical subsample to prepare_ecg.py
    if len(df) > pe.N_SUBSAMPLE:
        frac = pe.N_SUBSAMPLE / len(df)
        i0, i1 = df.index[df.Y == 0], df.index[df.Y == 1]
        sel = np.concatenate([rng.choice(i0, max(2, int(round(len(i0) * frac))), replace=False),
                              rng.choice(i1, max(2, int(round(len(i1) * frac))), replace=False)])
        df = df.loc[sel].reset_index(drop=True)
    cols = [c for c in df.columns if c not in ('Y', 'orig_label')]
    B = df[cols].values.astype(float)
    nz = B != 0
    L = np.where(nz.any(1), B.shape[1] - np.argmax(nz[:, ::-1], axis=1), 0)
    y = df.Y.values
    padded = pd.DataFrame([pe.extract_features(b) for b in B])
    trimmed = pd.DataFrame([pe.extract_features(b[:max(l, 16)]) for b, l in zip(B, L)])
    rep = [f'effective length (samples @125 Hz): normal median {np.median(L[y == 0]):.0f}, '
           f'abnormal median {np.median(L[y == 1]):.0f}',
           f'ROC-AUC of beat length alone for the label: {max(roc_auc_score(y, L), 1 - roc_auc_score(y, L)):.3f}']
    cor = {c: stats.spearmanr(padded[c], L).correlation for c in padded.columns}
    rep += [f'  spearman(feature, length) {c}: {v:+.2f}' for c, v in sorted(cor.items(), key=lambda t: -abs(t[1]))]
    trimmed['Y'] = y
    tpath = os.path.join(SRC, '..', 'data', 'datasets', 'ECG_TRIM.csv')
    trimmed.to_csv(tpath, index=False)
    rep.append(f'wrote {tpath} (features on unpadded beats, same subsample)')
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, 'audit_ecg.txt'), 'w').write('\n'.join(rep))
    print('\n'.join(rep))


def ahash(gray, k=8):
    from PIL import Image
    s = np.asarray(Image.fromarray(gray).resize((k, k), Image.BILINEAR), float)
    return int(''.join('1' if v else '0' for v in (s > s.mean()).ravel()), 2)


def mri(raw, out, max_hamming=4):
    from PIL import Image
    import prepare_mri as pm
    recs = []
    for sp in ('Training', 'Testing'):
        for cls in pm.CLASSES:
            for p in sorted(glob.glob(os.path.join(raw, sp, cls, '*.jpg'))):
                im = Image.open(p)
                g = np.array(im.convert('L').resize((pm.IMG_SIZE, pm.IMG_SIZE)), np.uint8)
                recs.append({'path': p, 'kaggle_split': sp, 'cls': cls, 'y': int(cls in pm.TUMOR_CLASSES),
                             'w': im.size[0], 'h': im.size[1], 'mode': im.mode,
                             'md5': hashlib.md5(g.tobytes()).hexdigest(), 'ahash': ahash(g),
                             'feat': np.array(list(pm.extract_features(g).values()), float)})
    R = pd.DataFrame(recs)
    rep = [f'{len(R)} images']
    for cls, g in R.groupby('cls'):
        top = g.groupby(['w', 'h']).size().sort_values(ascending=False).head(3)
        rep.append(f'{cls}: n={len(g)}, modes={g["mode"].value_counts().to_dict()}, '
                   f'{g.groupby(["w", "h"]).ngroups} distinct sizes, top sizes={top.to_dict()}')
    size_score = np.log(R.w * R.h)
    rep.append(f'ROC-AUC of original image area alone for tumor label: '
               f'{max(roc_auc_score(R.y, size_score), 1 - roc_auc_score(R.y, size_score)):.3f}')
    ex = R[R.duplicated('md5', keep=False)]
    rep.append(f'exact pixel duplicates: {len(ex)} images in {ex.md5.nunique()} groups; '
               f'groups with mixed labels: {(ex.groupby("md5").y.nunique() > 1).sum()}')
    # near-duplicates by average hash (union-find over pairs within Hamming radius)
    H = np.array([np.uint64(h) for h in R.ahash.values], dtype=np.uint64)
    parent = list(range(len(R)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(H)):
        x = np.bitwise_xor(H[i + 1:], H[i])
        pc = np.unpackbits(x.view(np.uint8)).reshape(-1, 64).sum(1)
        close = np.where(pc <= max_hamming)[0] + i + 1
        for j in close:
            parent[find(j)] = find(i)
    R['grp'] = [find(i) for i in range(len(R))]
    multi = R[R.duplicated('grp', keep=False)]
    rep.append(f'near-duplicate groups (aHash Hamming <= {max_hamming}): {multi.grp.nunique()} groups, '
               f'{len(multi)} images; mixed-label groups: {(multi.groupby("grp").y.nunique() > 1).sum()}')
    # map MRI.csv rows to files and check train/test straddling per seed
    csv = pd.read_csv(os.path.join(SRC, '..', 'data', 'datasets', 'MRI.csv'))
    F = np.stack(R.feat.values)
    Xc = csv.drop(columns='Y').values
    idx = [int(np.argmin(np.abs(F - r).sum(1))) for r in Xc]
    exact = np.mean([np.allclose(F[i], r, atol=1e-6) for i, r in zip(idx, Xc)])
    rep.append(f'MRI.csv rows matched to source files: {exact:.1%} exact feature matches')
    rep.append('  (note: aHash groups chain transitively across visually similar brain slices, '
               'so they over-merge; exact pixel duplicates below are the leakage measure)')
    # exact-duplicate leakage inside the 3,000-image subsample actually used
    md5 = R.md5.values[idx]
    sub = pd.Series(md5)
    dup_sub = sub[sub.duplicated(keep=False)]
    rep.append(f'within MRI.csv subsample: {len(dup_sub)} rows are exact duplicates of another '
               f'row ({dup_sub.nunique()} groups)')
    from sklearn.model_selection import train_test_split
    yv = csv.Y.values
    straddles, test_rows = [], []
    for seed in range(20):
        tr, te = train_test_split(np.arange(len(csv)), test_size=0.3, random_state=seed, stratify=yv)
        tr_set = set(md5[tr])
        leaked = [i for i in te if md5[i] in tr_set]
        straddles.append(len(set(md5[te]) & tr_set))
        test_rows.append(len(leaked))
        rep.append(f'seed {seed}: test rows with an exact duplicate in train+val: {len(leaked)} '
                   f'of {len(te)} ({len(leaked) / len(te):.1%})')
    rep.append(f'mean over 20 seeds: {np.mean(test_rows):.1f} leaked test rows '
               f'({np.mean(test_rows) / len(te):.1%} of the test set)')
    by_cls = pd.Series(yv[np.isin(md5, dup_sub.values)]).value_counts().to_dict()
    rep.append(f'duplicated rows by label (1=tumor): {by_cls}')
    os.makedirs(out, exist_ok=True)
    R.drop(columns='feat').to_csv(os.path.join(out, 'audit_mri_files.csv'), index=False)
    open(os.path.join(out, 'audit_mri.txt'), 'w').write('\n'.join(rep))
    print('\n'.join(rep))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('which', choices=['ecg', 'mri'])
    ap.add_argument('--raw', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    (ecg if a.which == 'ecg' else mri)(a.raw, a.out)
