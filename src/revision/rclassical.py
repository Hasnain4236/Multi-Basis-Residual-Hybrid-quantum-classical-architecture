# Seven-model classical baseline (same models as classical_baseline.py),
# run under either normalization protocol. Returns one row PER MODEL with
# its validation and test AUC, so the analysis can form BOTH the leaky
# test-selected benchmark (argmax test AUC) and the fixed validation-
# selected benchmark (argmax val AUC) from the same fits:
#   (i)   original protocol : norm='leaky', select by test
#   (ii)  fix 1 only        : norm='train', select by test
#   (iii) both fixes        : norm='train', select by val   (= paper)

import os
import sys
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, brier_score_loss
from sklearn.neural_network import MLPClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
import config  # noqa: E402
from data import load_dataset  # noqa: E402
from classical_baseline import MODELS, _score  # noqa: E402
from param_matching import mbr_hybrid_param_count, mlp_hidden_size_for_params  # noqa: E402
from rtrain import split  # noqa: E402


def run_classical(dataset, seed, norm):
    X, Y, d = load_dataset(dataset)
    Xtr, Xva, Xte, Ytr, Yva, Yte = split(X, Y, seed, norm)
    n = config.DATASET_CONFIG[dataset]['num_qubits']
    models = dict(MODELS)
    h = mlp_hidden_size_for_params(d, mbr_hybrid_param_count(n, d))
    models['ParamMatchedMLP'] = lambda s, nf, h=h: MLPClassifier(
        hidden_layer_sizes=(h,), max_iter=2000, random_state=s, early_stopping=True)
    rows = []
    for name, make in models.items():
        r = {'dataset': dataset, 'seed': seed, 'norm': norm, 'model': name}
        try:
            clf = make(seed, d)
            clf.fit(Xtr, Ytr)
            sv, st = _score(clf, Xva), _score(clf, Xte)
            thr = 0.0 if hasattr(clf, 'decision_function') else 0.5
            r.update(val_auc=roc_auc_score(Yva, sv), test_auc=roc_auc_score(Yte, st),
                     test_acc=accuracy_score(Yte, (st >= thr).astype(float)))
            r['test_brier'] = (brier_score_loss(Yte, clf.predict_proba(Xte)[:, 1])
                               if hasattr(clf, 'predict_proba') else np.nan)
        except Exception as ex:  # keep the run going, record the failure
            r.update(val_auc=np.nan, test_auc=np.nan, test_acc=np.nan, test_brier=np.nan, error=str(ex)[:200])
        rows.append(r)
    return rows
