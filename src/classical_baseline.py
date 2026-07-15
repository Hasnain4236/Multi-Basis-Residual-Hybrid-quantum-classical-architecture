# Classical performance ceiling: LogReg / RandomForest / GradientBoosting on
# the same [-pi,pi]-normalized features and same 49/21/30 split protocol, so
# it's directly comparable to the quantum/hybrid runs. Reports the best of
# the three per seed (mirrors the enhancement note's "classical ceiling"
# reference numbers in Section 5/8).

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

from data import load_dataset, split_dataset

MODELS = {
    'LogReg': lambda seed: LogisticRegression(max_iter=2000, random_state=seed),
    'RandomForest': lambda seed: RandomForestClassifier(n_estimators=300, random_state=seed),
    'GBoost': lambda seed: GradientBoostingClassifier(random_state=seed),
}


def train_classical(dataset_name, seed):
    X, Y, num_features = load_dataset(dataset_name)
    X_train, X_val, X_test, Y_train, Y_val, Y_test = split_dataset(X, Y, seed)
    # classical ceiling doesn't need the val split separately from train
    X_tr = np.concatenate([X_train, X_val], axis=0)
    Y_tr = np.concatenate([Y_train, Y_val], axis=0)

    results = {}
    for name, make_model in MODELS.items():
        clf = make_model(seed)
        clf.fit(X_tr, Y_tr)
        probs = clf.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(float)
        acc = accuracy_score(Y_test, preds)
        try:
            auc = roc_auc_score(Y_test, probs)
        except ValueError:
            auc = float('nan')
        results[name] = {'test_acc': acc, 'test_auc': auc}

    best_name = max(results, key=lambda k: results[k]['test_auc'])
    return {
        'dataset': dataset_name, 'config': 'classical', 'seed': seed,
        'best_model': best_name,
        'test_acc': results[best_name]['test_acc'],
        'test_auc': results[best_name]['test_auc'],
        'all_models': results,
    }
