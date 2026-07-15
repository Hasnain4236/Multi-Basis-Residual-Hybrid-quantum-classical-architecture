# Data loading/splitting, matching the base paper's protocol exactly:
#   - normalize each feature column to [-pi, pi] (sklearn normalize, norm='max', axis=0)
#   - 70/30 train/test split, then 30% of train held out as validation
#     (-> 49% train / 21% val / 30% test overall)
# Plus the enhancement note's skip-path construction: PCA of the (already
# normalized) input features, standardized, used as the classical residual
# input concatenated with the quantum feature vector.

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

_HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL_DATA_DIR = os.path.join(_HERE, '..', 'data', 'datasets')


def _resolve_csv(name):
    return os.path.join(LOCAL_DATA_DIR, f'{name}.csv')


def load_dataset(name):
    data = pd.read_csv(_resolve_csv(name), sep=',').to_numpy()
    num_features = data.shape[1] - 1
    X = data[:, :-1].astype(float)
    Y = data[:, -1].astype(int)
    X = np.pi * normalize(X, axis=0, norm='max')
    return X, Y, num_features


def split_dataset(X, Y, seed):
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.3, random_state=seed, stratify=Y)
    X_train, X_val, Y_train, Y_val = train_test_split(
        X_train, Y_train, test_size=0.3, random_state=seed, stratify=Y_train)
    return X_train, X_val, X_test, Y_train, Y_val, Y_test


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
