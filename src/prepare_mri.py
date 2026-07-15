# Builds MRI.csv from the Brain Tumor MRI dataset (masoudnickparvar), binary
# tumor / no-tumor (glioma + meningioma + pituitary vs. notumor). Raw images
# are far too high-dimensional for a 2-4 qubit feature map (enhancement-note
# Section 7), so each image is reduced to ~25 features: intensity histogram,
# GLCM Haralick texture, Canny edge density, and Hu moments.

import os
import glob
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import graycomatrix, graycoprops, canny
from skimage.measure import moments, moments_hu

BASE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE, '..', 'data', 'raw', 'mri', 'extracted')
OUT_CSV = os.path.join(BASE, '..', 'data', 'datasets', 'MRI.csv')

IMG_SIZE = 128
N_SUBSAMPLE = 3000  # cap total images for tractable multi-experiment runtime
SEED = 0
CLASSES = ['glioma', 'meningioma', 'pituitary', 'notumor']
TUMOR_CLASSES = {'glioma', 'meningioma', 'pituitary'}


def load_gray(path):
    img = Image.open(path).convert('L').resize((IMG_SIZE, IMG_SIZE))
    return np.array(img, dtype=np.uint8)


def extract_features(gray):
    feats = {}
    hist, _ = np.histogram(gray, bins=16, range=(0, 255), density=True)
    for i, h in enumerate(hist):
        feats[f'hist_{i}'] = h
    feats['mean_intensity'] = gray.mean()
    feats['std_intensity'] = gray.std()

    glcm = graycomatrix(gray, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                         levels=256, symmetric=True, normed=True)
    for prop in ['contrast', 'homogeneity', 'energy', 'correlation']:
        feats[f'glcm_{prop}'] = graycoprops(glcm, prop).mean()

    edges = canny(gray.astype(float) / 255.0, sigma=1.5)
    feats['edge_density'] = edges.mean()

    m = moments(gray.astype(float))
    hu = moments_hu(m / m[0, 0])
    for i, v in enumerate(hu):
        feats[f'hu_{i}'] = -np.sign(v) * np.log10(abs(v) + 1e-12)

    return feats


def main():
    rng = np.random.RandomState(SEED)
    paths, labels = [], []
    for split in ['Training', 'Testing']:
        for cls in CLASSES:
            for p in glob.glob(os.path.join(RAW_DIR, split, cls, '*.jpg')):
                paths.append(p)
                labels.append(1 if cls in TUMOR_CLASSES else 0)
    paths, labels = np.array(paths), np.array(labels)
    print(f'Found {len(paths)} images, class balance: '
          f'{{0: {(labels==0).sum()}, 1: {(labels==1).sum()}}}')

    if len(paths) > N_SUBSAMPLE:
        idx0 = np.where(labels == 0)[0]
        idx1 = np.where(labels == 1)[0]
        frac = N_SUBSAMPLE / len(paths)
        n0 = max(2, int(round(len(idx0) * frac)))
        n1 = max(2, int(round(len(idx1) * frac)))
        sel = np.concatenate([
            rng.choice(idx0, n0, replace=False),
            rng.choice(idx1, n1, replace=False),
        ])
        paths, labels = paths[sel], labels[sel]

    rows = []
    for i, (p, y) in enumerate(zip(paths, labels)):
        gray = load_gray(p)
        feats = extract_features(gray)
        feats['Y'] = int(y)
        rows.append(feats)
        if (i + 1) % 500 == 0:
            print(f'  {i+1}/{len(paths)} processed')

    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    out.to_csv(OUT_CSV, index=False)
    print(f'Wrote {out.shape[0]} rows x {out.shape[1]-1} features to {OUT_CSV}')
    print('Class balance:', out['Y'].value_counts().to_dict())


if __name__ == '__main__':
    main()
