import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, accuracy_score

from .common import LABEL_TO_IDX
from .calibration import evaluate_poisson_probs, expected_calibration_error, multiclass_brier_score
from .models import fit_logistic, apply_pca


def run_lr_pca_analysis(df_enriched, enriched_feature_cols,
                         test_year=2024, train_years=4, n_components=0.95, n_bins=10):
    dates_enr = pd.to_datetime(df_enriched['date'])
    train_mask_enr = ((dates_enr.dt.year >= test_year - train_years) & (dates_enr.dt.year < test_year)).values
    test_mask_enr = (dates_enr.dt.year == test_year).values
    X_enr = df_enriched[enriched_feature_cols].fillna(df_enriched[enriched_feature_cols].median()).values
    y = df_enriched['ft_result'].map(LABEL_TO_IDX).values
    X_enr_train, X_enr_test = X_enr[train_mask_enr], X_enr[test_mask_enr]
    y_train, y_test = y[train_mask_enr], y[test_mask_enr]

    probs_by_model = {}

    print(f"{'='*60}\n1️⃣ Logistic Regression (enriched, {len(enriched_feature_cols)} features)\n{'='*60}")
    _, _, proba = fit_logistic(X_enr_train, y_train, X_enr_test)
    probs_by_model['LR (enriched)'] = (y_test, proba)
    evaluate_poisson_probs(y_test, proba, 'LR (enriched)', n_bins=n_bins)

    print(f"\n{'='*60}\n2️⃣ Logistic Regression + PCA (enriched)\n{'='*60}")
    X_tr_pca, X_te_pca, pca = apply_pca(X_enr_train, X_enr_test, n_components=n_components)
    print(f"   {X_enr_train.shape[1]} features -> {X_tr_pca.shape[1]} components "
          f"({pca.explained_variance_ratio_.sum():.1%} variance)")
    model = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=1000, C=1.0)
    model.fit(X_tr_pca, y_train)
    proba = model.predict_proba(X_te_pca)
    probs_by_model['LR + PCA (enriched)'] = (y_test, proba)
    evaluate_poisson_probs(y_test, proba, 'LR + PCA (enriched)', n_bins=n_bins)

    print(f"\n{'='*60}\n📊 LOGISTIC REGRESSION COMPARISON (enriched features)\n{'='*60}")
    summary_rows = []
    for name, (yt, proba) in probs_by_model.items():
        pred = proba.argmax(axis=1)
        summary_rows.append({
            'model_name': name,
            'accuracy': accuracy_score(yt, pred),
            'log_loss': log_loss(yt, proba, labels=[0, 1, 2]),
            'brier_score': multiclass_brier_score(yt, proba),
            'ece': expected_calibration_error(yt, proba, n_bins=n_bins),
        })
    print(pd.DataFrame(summary_rows).to_string(index=False))

    return probs_by_model
