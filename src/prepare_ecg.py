# Builds ECG.csv from the PTB Diagnostic ECG subset of shayanfazeli/heartbeat
# (raw 187-sample beat waveforms are far too high-dimensional for a 2-4 qubit
# feature map -- see enhancement-note Section 7). Each beat is reduced to
# ~18 time-/frequency-domain summary features, matching that note's front-end
# design: RMS/mobility/zero-crossing-rate style time-domain stats, Welch
# power-spectrum band powers, spectral centroid and spectral entropy.

import os
import numpy as np
import pandas as pd
from scipy import signal, stats

BASE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE, '..', 'data', 'raw', 'ecg')
OUT_CSV = os.path.join(BASE, '..', 'data', 'datasets', 'ECG.csv')

FS = 125.0  # sampling rate of the pre-segmented PTB beats (Kaggle dataset documentation)
N_SUBSAMPLE = 3000  # cap total beats for tractable multi-experiment runtime
SEED = 0


def hjorth(x):
    dx = np.diff(x)
    ddx = np.diff(dx)
    var_x, var_dx, var_ddx = np.var(x), np.var(dx), np.var(ddx)
    mobility = np.sqrt(var_dx / (var_x + 1e-12))
    complexity = np.sqrt(var_ddx / (var_dx + 1e-12)) / (mobility + 1e-12)
    return mobility, complexity


def extract_features(beat):
    x = beat.astype(float)
    feats = {}
    feats['rms'] = np.sqrt(np.mean(x ** 2))
    feats['mean'] = np.mean(x)
    feats['std'] = np.std(x)
    feats['skew'] = stats.skew(x)
    feats['kurtosis'] = stats.kurtosis(x)
    xc = x - np.mean(x)
    feats['zcr'] = np.mean(np.diff(np.sign(xc)) != 0)
    mob, comp = hjorth(x)
    feats['hjorth_mobility'] = mob
    feats['hjorth_complexity'] = comp
    feats['peak_to_peak'] = np.max(x) - np.min(x)
    feats['energy'] = np.sum(x ** 2)

    freqs, psd = signal.welch(x, fs=FS, nperseg=min(64, len(x)))
    total_power = np.sum(psd) + 1e-12
    n_bands = 5
    edges = np.linspace(0, len(psd), n_bands + 1).astype(int)
    for i in range(n_bands):
        feats[f'band_power_{i}'] = np.sum(psd[edges[i]:edges[i + 1]]) / total_power
    feats['spectral_centroid'] = np.sum(freqs * psd) / total_power
    p = psd / total_power
    feats['spectral_entropy'] = -np.sum(p * np.log(p + 1e-12)) / np.log(len(p))
    feats['spectral_bandwidth'] = np.sqrt(np.sum(((freqs - feats['spectral_centroid']) ** 2) * psd) / total_power)

    return feats


def main():
    normal = pd.read_csv(os.path.join(RAW_DIR, 'ptbdb_normal.csv'), header=None)
    abnormal = pd.read_csv(os.path.join(RAW_DIR, 'ptbdb_abnormal.csv'), header=None)
    normal['Y'] = 0
    abnormal['Y'] = 1
    df = pd.concat([normal, abnormal], ignore_index=True)
    df = df.rename(columns={187: 'orig_label'}) if 187 in df.columns else df

    rng = np.random.RandomState(SEED)
    if len(df) > N_SUBSAMPLE:
        idx0 = df.index[df['Y'] == 0]
        idx1 = df.index[df['Y'] == 1]
        frac = N_SUBSAMPLE / len(df)
        n0 = max(2, int(round(len(idx0) * frac)))
        n1 = max(2, int(round(len(idx1) * frac)))
        sel = np.concatenate([
            rng.choice(idx0, n0, replace=False),
            rng.choice(idx1, n1, replace=False),
        ])
        df = df.loc[sel].reset_index(drop=True)

    beat_cols = [c for c in df.columns if c not in ('Y', 'orig_label')]
    rows = []
    for _, r in df.iterrows():
        beat = r[beat_cols].values.astype(float)
        feats = extract_features(beat)
        feats['Y'] = int(r['Y'])
        rows.append(feats)

    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    out.to_csv(OUT_CSV, index=False)
    print(f'Wrote {out.shape[0]} rows x {out.shape[1]-1} features to {OUT_CSV}')
    print('Class balance:', out['Y'].value_counts().to_dict())


if __name__ == '__main__':
    main()
