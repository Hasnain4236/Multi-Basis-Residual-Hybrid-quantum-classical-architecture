# Classical performance ceiling: LogReg / RandomForest / GradientBoosting /
# RBF-SVM / XGBoost / CatBoost / a parameter-matched MLP, on the same
# normalized features and same 49/21/30 split protocol, so it's directly
# comparable to the quantum/hybrid runs.
#
# Two things fixed relative to an earlier version of this study:
#   1. Model selection among candidates now uses VALIDATION AUC, not test
#      AUC -- selecting "best of N" by the test set's own score is itself a
#      leakage pattern (implicit model selection on the test set).
#   2. The train/validation split is preserved for that purpose instead of
#      being merged into one pool before fitting.

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from data import load_dataset, split_dataset
from param_matching import mbr_hybrid_param_count, mlp_hidden_size_for_params

MODELS = {
    'LogReg': lambda seed, nf: LogisticRegression(max_iter=2000, random_state=seed),
    'RandomForest': lambda seed, nf: RandomForestClassifier(n_estimators=300, random_state=seed),
    'GBoost': lambda seed, nf: GradientBoostingClassifier(random_state=seed),
    'RBF-SVM': lambda seed, nf: SVC(kernel='rbf', probability=False, random_state=seed),
    'XGBoost': lambda seed, nf: XGBClassifier(
        n_estimators=300, use_label_encoder=False, eval_metric='logloss',
        random_state=seed, verbosity=0),
    'CatBoost': lambda seed, nf: CatBoostClassifier(
        iterations=300, random_state=seed, verbose=False, allow_writing_files=False),
}


def _score(clf, X):
    """Return a ranking score for AUC (decision_function if available -- avoids
    SVC's expensive internal probability-calibration CV -- else predict_proba)."""
    if hasattr(clf, 'decision_function'):
        return clf.decision_function(X)
    return clf.predict_proba(X)[:, 1]


def _fit_eval(clf, X_train, Y_train, X_eval, Y_eval):
    clf.fit(X_train, Y_train)
    scores = _score(clf, X_eval)
    preds = (scores >= (0.5 if not hasattr(clf, 'decision_function') else 0.0)).astype(float)
    acc = accuracy_score(Y_eval, preds)
    try:
        auc = roc_auc_score(Y_eval, scores)
    except ValueError:
        auc = float('nan')
    return acc, auc


def train_classical(dataset_name, seed, num_qubits=None):
    X, Y, num_features = load_dataset(dataset_name)
    X_train, X_val, X_test, Y_train, Y_val, Y_test = split_dataset(X, Y, seed)

    models = dict(MODELS)
    if num_qubits is not None:
        target_params = mbr_hybrid_param_count(num_qubits, num_features)
        hidden = mlp_hidden_size_for_params(num_features, target_params)
        models['ParamMatchedMLP'] = lambda seed, nf, h=hidden: MLPClassifier(
            hidden_layer_sizes=(h,), max_iter=2000, random_state=seed, early_stopping=True)

    val_results, test_results, fitted = {}, {}, {}
    for name, make_model in models.items():
        try:
            clf = make_model(seed, num_features)
            val_acc, val_auc = _fit_eval(clf, X_train, Y_train, X_val, Y_val)
            scores_test = _score(clf, X_test)
            preds_test = (scores_test >= (0.5 if not hasattr(clf, 'decision_function') else 0.0)).astype(float)
            test_acc = accuracy_score(Y_test, preds_test)
            try:
                test_auc = roc_auc_score(Y_test, scores_test)
            except ValueError:
                test_auc = float('nan')
        except Exception as e:
            val_acc = val_auc = test_acc = test_auc = float('nan')
        val_results[name] = {'val_acc': val_acc, 'val_auc': val_auc}
        test_results[name] = {'test_acc': test_acc, 'test_auc': test_auc}

    valid = {k: v for k, v in val_results.items() if not np.isnan(v['val_auc'])}
    best_name = max(valid, key=lambda k: valid[k]['val_auc']) if valid else 'LogReg'

    return {
        'dataset': dataset_name, 'config': 'classical', 'seed': seed,
        'best_model': best_name,
        'val_acc': val_results[best_name]['val_acc'],
        'val_auc': val_results[best_name]['val_auc'],
        'test_acc': test_results[best_name]['test_acc'],
        'test_auc': test_results[best_name]['test_auc'],
        'all_val': val_results, 'all_test': test_results,
    }
