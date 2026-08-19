import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, accuracy_score, classification_report

from .common import RESULT_LABELS


def quantile_calibration_table(y_true, proba, class_labels=RESULT_LABELS, n_bins=10):
    rows = []
    for class_idx, label in enumerate(class_labels):
        p = proba[:, class_idx]
        actual = (y_true == class_idx).astype(int)
        bins = pd.qcut(p, q=n_bins, duplicates='drop')
        df_bin = pd.DataFrame({'predicted_prob': p, 'actual': actual, 'bin': bins})
        summary = df_bin.groupby('bin', observed=True).agg(
            mean_predicted=('predicted_prob', 'mean'),
            hit_rate=('actual', 'mean'),
            count=('actual', 'size'),
        ).reset_index(drop=True)
        summary['class'] = label
        rows.append(summary)
    return pd.concat(rows, ignore_index=True)


def expected_calibration_error(y_true, proba, class_labels=RESULT_LABELS, n_bins=10):
    table = quantile_calibration_table(y_true, proba, class_labels, n_bins)
    gap = (table['mean_predicted'] - table['hit_rate']).abs()
    return (gap * table['count']).sum() / table['count'].sum()


def multiclass_brier_score(y_true, proba, n_classes=3):
    y_onehot = np.eye(n_classes)[y_true]
    return np.mean(np.sum((proba - y_onehot) ** 2, axis=1))


def evaluate_poisson_probs(y_true, proba, model_name, n_bins=10):
    pred = proba.argmax(axis=1)
    acc = accuracy_score(y_true, pred)
    ll = log_loss(y_true, proba, labels=[0, 1, 2])
    brier = multiclass_brier_score(y_true, proba)
    ece = expected_calibration_error(y_true, proba, n_bins=n_bins)
    print(f"\n📊 {model_name}")
    print(f"   Accuracy: {acc:.3f}  |  Log loss: {ll:.3f}  |  Brier: {brier:.3f}  |  ECE: {ece:.3f}")
    print(classification_report(y_true, pred, target_names=RESULT_LABELS, zero_division=0))
    return {'model_name': model_name, 'accuracy': acc, 'log_loss': ll, 'brier_score': brier, 'ece': ece}


def show_calibration_matrix(probs_by_model, model_names=None, n_bins=10):
    names = model_names if model_names is not None else list(probs_by_model.keys())
    for name in names:
        y_true, proba = probs_by_model[name]
        table = quantile_calibration_table(y_true, proba, n_bins=n_bins)
        print(f"\n{name}:")
        print(table.to_string(index=False))
