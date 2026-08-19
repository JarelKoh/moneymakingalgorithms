import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .common import RESULT_LABELS, LABEL_TO_IDX
from .calibration import expected_calibration_error
from .dixon_coles import poisson_grid_to_outcome_probs
from .bayesian_models import fit_bayesian_logistic, fit_bayesian_dixon_coles


def predict_bayesian_logistic_samples(trace, scaler, X_test, n_samples=200):
    X_test_s = scaler.transform(X_test)
    posterior = trace.posterior
    beta_D = posterior['beta_D'].values.reshape(-1, posterior['beta_D'].shape[-1])
    beta_A = posterior['beta_A'].values.reshape(-1, posterior['beta_A'].shape[-1])
    intercept_D = posterior['intercept_D'].values.reshape(-1)
    intercept_A = posterior['intercept_A'].values.reshape(-1)

    n_total = beta_D.shape[0]
    sample_idx = np.random.choice(n_total, size=min(n_samples, n_total), replace=False)

    all_probs = np.zeros((len(sample_idx), len(X_test_s), 3))
    for j, i in enumerate(sample_idx):
        logit_D = intercept_D[i] + X_test_s @ beta_D[i]
        logit_A = intercept_A[i] + X_test_s @ beta_A[i]
        logit_H = np.zeros_like(logit_D)
        logits = np.column_stack([logit_H, logit_D, logit_A])
        exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
        all_probs[j] = exp_logits / exp_logits.sum(axis=1, keepdims=True)

    return all_probs  # shape (n_samples, n_matches, 3)


def predict_bayesian_dixon_coles_samples(trace, team_idx, home_team, away_team, max_goals=10, n_samples=200):
    posterior = trace.posterior
    attack = posterior['attack'].values.reshape(-1, posterior['attack'].shape[-1])
    defense = posterior['defense'].values.reshape(-1, posterior['defense'].shape[-1])
    home_adv = posterior['home_advantage'].values.reshape(-1)
    intercept = posterior['intercept'].values.reshape(-1)

    n_total = attack.shape[0]
    sample_idx = np.random.choice(n_total, size=min(n_samples, n_total), replace=False)

    h_idx = team_idx.get(home_team)
    a_idx = team_idx.get(away_team)

    probs = np.zeros((len(sample_idx), 3))
    for j, i in enumerate(sample_idx):
        a_home = attack[i, h_idx] if h_idx is not None else 0.0
        d_home = defense[i, h_idx] if h_idx is not None else 0.0
        a_away = attack[i, a_idx] if a_idx is not None else 0.0
        d_away = defense[i, a_idx] if a_idx is not None else 0.0

        lambda_home = np.exp(intercept[i] + home_adv[i] + a_home - d_away)
        lambda_away = np.exp(intercept[i] + a_away - d_home)

        p_h, p_d, p_a = poisson_grid_to_outcome_probs(lambda_home, lambda_away, max_goals=max_goals)
        probs[j] = [p_h, p_d, p_a]

    return probs  # shape (n_samples, 3)


def run_confidence_example(df_enriched, enriched_feature_cols, test_year=2024, train_years=4,
                            draws=1000, tune=1000, chains=2, post_samples=200, n_examples=10):
    dates = pd.to_datetime(df_enriched['date'])
    train_mask = ((dates.dt.year >= test_year - train_years) & (dates.dt.year < test_year)).values
    test_mask = (dates.dt.year == test_year).values

    X = df_enriched[enriched_feature_cols].fillna(df_enriched[enriched_feature_cols].median()).values
    y = df_enriched['ft_result'].map(LABEL_TO_IDX).values
    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]

    df_train = df_enriched[train_mask].reset_index(drop=True)
    df_test = df_enriched[test_mask].reset_index(drop=True)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)

    print("Fitting Bayesian LR (enriched)...")
    trace_lr = fit_bayesian_logistic(X_train_s, y_train, draws=draws, tune=tune, chains=chains)

    print("\nFitting Bayesian Dixon-Coles...")
    trace_dc, team_idx = fit_bayesian_dixon_coles(df_train, draws=draws, tune=tune, chains=chains)

    blr_samples = predict_bayesian_logistic_samples(trace_lr, scaler, X_test, n_samples=post_samples)

    print(f"\nGenerating Bayesian Dixon-Coles predictions for {len(df_test)} test matches "
          f"({post_samples} posterior samples averaged per match)...")
    dc_samples = np.array([
        predict_bayesian_dixon_coles_samples(trace_dc, team_idx, h, a, n_samples=post_samples)
        for h, a in zip(df_test['home_team'], df_test['away_team'])
    ]).transpose(1, 0, 2)  # (n_matches, n_samples, 3) -> (n_samples, n_matches, 3), matching blr_samples

    blr_mean = blr_samples.mean(axis=0)
    blr_lo = np.percentile(blr_samples, 5, axis=0)
    blr_hi = np.percentile(blr_samples, 95, axis=0)

    dc_mean = dc_samples.mean(axis=0)
    dc_lo = np.percentile(dc_samples, 5, axis=0)
    dc_hi = np.percentile(dc_samples, 95, axis=0)

    print(f"\nBayesian LR ECE: {expected_calibration_error(y_test, blr_mean):.4f}")
    print(f"Bayesian Dixon-Coles ECE: {expected_calibration_error(y_test, dc_mean):.4f}")

    rows = []
    for i in range(min(n_examples, len(df_test))):
        pred_blr = blr_mean[i].argmax()
        pred_dc = dc_mean[i].argmax()
        rows.append({
            'match': f"{df_test['home_team'][i]} vs {df_test['away_team'][i]}",
            'actual': RESULT_LABELS[y_test[i]],
            'BayesLR_pred': RESULT_LABELS[pred_blr],
            'BayesLR_P': f"{blr_mean[i][pred_blr]:.2f} [{blr_lo[i][pred_blr]:.2f}-{blr_hi[i][pred_blr]:.2f}]",
            'BayesDC_pred': RESULT_LABELS[pred_dc],
            'BayesDC_P': f"{dc_mean[i][pred_dc]:.2f} [{dc_lo[i][pred_dc]:.2f}-{dc_hi[i][pred_dc]:.2f}]",
            'agree': 'Y' if pred_blr == pred_dc else 'N',
        })

    print(f"\nExample per-match output (90% credible interval on the predicted class):")
    example_df = pd.DataFrame(rows)
    print(example_df.to_string(index=False))

    return trace_lr, trace_dc, blr_samples, dc_samples, example_df
