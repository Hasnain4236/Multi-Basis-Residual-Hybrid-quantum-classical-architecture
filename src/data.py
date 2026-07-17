# Data loading/splitting, matching the base paper's protocol EXCEPT for one
# fix: the base paper (and an earlier version of this study) normalizes each
# feature column to [-pi, pi] using the max-abs value computed over the
# WHOLE dataset, before splitting -- a mild train/test leak, since the test
# set's own values contribute to the scale factor applied to it. Here,
# load_dataset() returns raw features; split_dataset() splits first, then
# fits the max-abs scale (and the [-pi,pi] mapping) on the training fold
# only and applies that same fixed scale to validation/test. This is the
# only methodological change from the base paper's described protocol; the
# 70/30 train/test then 30%-of-train validation split (-> 49/21/30 overall)
# is otherwise unchanged.
#
# Plus the enhancement note's skip-path construction: PCA of the (already
# normalized) input features, standardized, used as the classical residual
# input concatenated with the quantum feature vector.

import os
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

_HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL_DATA_DIR = os.path.join(_HERE, '..', 'data', 'datasets')


def _resolve_csv(name):
    return os.path.join(LOCAL_DATA_DIR, f'{name}.csv')


def load_dataset(name):
    """Returns RAW (unnormalized) features -- normalization happens after
    the split, in split_dataset(), fit on the training fold only."""
    data = pd.read_csv(_resolve_csv(name), sep=',').to_numpy()
    num_features = data.shape[1] - 1
    X = data[:, :-1].astype(float)
    Y = data[:, -1].astype(int)
    return X, Y, num_features


def split_dataset(X, Y, seed):
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.3, random_state=seed, stratify=Y)
    X_train, X_val, Y_train, Y_val = train_test_split(
        X_train, Y_train, test_size=0.3, random_state=seed, stratify=Y_train)

    # max-abs scale fit on TRAIN ONLY, then applied identically to val/test
    # (matches sklearn.preprocessing.normalize(..., norm='max', axis=0)'s
    # per-column max-abs scaling, but with the scale factor coming from the
    # training fold instead of the full dataset).
    train_max_abs = np.abs(X_train).max(axis=0)
    train_max_abs[train_max_abs == 0] = 1.0  # guard against constant columns

    def _scale(X_):
        return np.pi * (X_ / train_max_abs)

    return (_scale(X_train), _scale(X_val), _scale(X_test), Y_train, Y_val, Y_test)


def make_skip_features(X_train, X_val, X_test, skip_dim, seed):
    """PCA of the normalized inputs, fit on train only, z-scored using train stats."""
    k = min(skip_dim, X_train.shape[1])
    pca = PCA(n_components=k, random_state=seed).fit(X_train)

    mu = None
    sd = None

    def _transform(X, fit_stats=False):
        nonlocal mu, sd
        s = pca.transform(X)
        if fit_stats:
            mu = s.mean(axis=0)
            sd = s.std(axis=0) + 1e-6
        return ((s - mu) / sd).astype('float32')

    s_train = _transform(X_train, fit_stats=True)
    s_val = _transform(X_val)
    s_test = _transform(X_test)
    return s_train, s_val, s_test, k
