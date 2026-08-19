import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import arviz as az
from sklearn.preprocessing import StandardScaler

from .common import LABEL_TO_IDX
from .calibration import evaluate_poisson_probs
from .dixon_coles import build_long_format, poisson_grid_to_outcome_probs


def check_convergence(trace, var_names=('sigma_attack', 'sigma_defense', 'home_advantage', 'intercept')):
    summary = az.summary(trace, var_names=list(var_names))
    print("\n📏 Convergence check (r_hat should be close to 1.0):")
    print(summary[['mean', 'sd', 'r_hat']].to_string())
    return summary


# ---------------------------------------------------------------------------
# Bayesian Dixon-Coles
# ---------------------------------------------------------------------------

def fit_bayesian_dixon_coles(df_train, goal_source='goals', draws=1000, tune=1000, chains=2, target_accept=0.9):
    long_df = build_long_format(df_train, goal_source=goal_source)
    teams = sorted(set(long_df['team']) | set(long_df['opponent']))
    team_idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)

    team_id = long_df['team'].map(team_idx).values
    opponent_id = long_df['opponent'].map(team_idx).values
    is_home = long_df['is_home'].values.astype(float)
    goals = long_df['goals'].values

    print(f"🎲 Fitting Bayesian Dixon-Coles: {n_teams} teams, {len(long_df)} observations "
          f"({draws} draws x {chains} chains, {tune} tuning steps)...")

    with pm.Model() as model:
        sigma_attack = pm.HalfNormal('sigma_attack', sigma=1.0)
        sigma_defense = pm.HalfNormal('sigma_defense', sigma=1.0)

        attack = pm.Normal('attack', mu=0, sigma=sigma_attack, shape=n_teams)
        defense = pm.Normal('defense', mu=0, sigma=sigma_defense, shape=n_teams)
        home_advantage = pm.Normal('home_advantage', mu=0.2, sigma=0.5)
        intercept = pm.Normal('intercept', mu=0, sigma=1)

        log_lambda = (intercept + home_advantage * is_home
                      + attack[team_id] - defense[opponent_id])
        lam = pm.math.exp(log_lambda)

        pm.Poisson('goals_obs', mu=lam, observed=goals)

        trace = pm.sample(draws=draws, tune=tune, chains=chains, target_accept=target_accept,
                           progressbar=True, random_seed=42)

    return trace, team_idx


def predict_bayesian_dixon_coles(trace, team_idx, home_team, away_team, max_goals=10, n_samples=200):
    posterior = trace.posterior
    attack = posterior['attack'].values.reshape(-1, posterior['attack'].shape[-1])
    defense = posterior['defense'].values.reshape(-1, posterior['defense'].shape[-1])
    home_adv = posterior['home_advantage'].values.reshape(-1)
    intercept = posterior['intercept'].values.reshape(-1)

    n_total = attack.shape[0]
    sample_idx = np.random.choice(n_total, size=min(n_samples, n_total), replace=False)

    h_idx = team_idx.get(home_team)
    a_idx = team_idx.get(away_team)

    probs = np.zeros(3)
    for i in sample_idx:
        a_home = attack[i, h_idx] if h_idx is not None else 0.0
        d_home = defense[i, h_idx] if h_idx is not None else 0.0
        a_away = attack[i, a_idx] if a_idx is not None else 0.0
        d_away = defense[i, a_idx] if a_idx is not None else 0.0

        lambda_home = np.exp(intercept[i] + home_adv[i] + a_home - d_away)
        lambda_away = np.exp(intercept[i] + a_away - d_home)

        p_h, p_d, p_a = poisson_grid_to_outcome_probs(lambda_home, lambda_away, max_goals=max_goals)
        probs += [p_h, p_d, p_a]

    return probs / len(sample_idx)


def run_bayesian_dixon_coles_analysis(df, test_year=2024, train_years=4, goal_source='goals',
                                       draws=1000, tune=1000, chains=2, n_samples=200, n_bins=10):
    dates = pd.to_datetime(df['date'])
    train_mask = (dates.dt.year >= test_year - train_years) & (dates.dt.year < test_year)
    test_mask = dates.dt.year == test_year

    df_train = df[train_mask].reset_index(drop=True)
    df_test = df[test_mask].reset_index(drop=True)

    print(f"📅 Train: {test_year-train_years}-{test_year-1} ({len(df_train)} matches)")
    print(f"📅 Test: {test_year} ({len(df_test)} matches)")

    trace, team_idx = fit_bayesian_dixon_coles(
        df_train, goal_source=goal_source, draws=draws, tune=tune, chains=chains)

    check_convergence(trace)

    print(f"\n🔮 Generating predictions for {len(df_test)} test matches "
          f"({n_samples} posterior samples averaged per match)...")
    proba = np.array([
        predict_bayesian_dixon_coles(trace, team_idx, h, a, n_samples=n_samples)
        for h, a in zip(df_test['home_team'], df_test['away_team'])
    ])
    y_test = df_test['ft_result'].map(LABEL_TO_IDX).values

    result = evaluate_poisson_probs(y_test, proba, "Bayesian Dixon-Coles (MCMC)", n_bins=n_bins)

    posterior = trace.posterior
    attack_mean = posterior['attack'].mean(dim=('chain', 'draw')).values
    attack_std = posterior['attack'].std(dim=('chain', 'draw')).values
    teams_by_attack = sorted(team_idx.items(), key=lambda kv: -attack_mean[kv[1]])
    print(f"\n🏆 Top 5 teams by posterior attack rating (mean ± std -- "
          f"the uncertainty a point-estimate model can't give you):")
    for team, idx in teams_by_attack[:5]:
        print(f"   {team:28s} {attack_mean[idx]:+.3f} ± {attack_std[idx]:.3f}")

    return result, proba, y_test, trace


# ---------------------------------------------------------------------------
# Bayesian Logistic Regression
# ---------------------------------------------------------------------------

def fit_bayesian_logistic(X_train, y_train, draws=1000, tune=1000, chains=2, target_accept=0.9):
    n_features = X_train.shape[1]
    print(f"🎲 Fitting Bayesian Logistic Regression: {n_features} features, {len(X_train)} observations "
          f"({draws} draws x {chains} chains, {tune} tuning steps)...")

    with pm.Model() as model:
        sigma_beta = pm.HalfNormal('sigma_beta', sigma=1.0)

        beta_D = pm.Normal('beta_D', mu=0, sigma=sigma_beta, shape=n_features)
        beta_A = pm.Normal('beta_A', mu=0, sigma=sigma_beta, shape=n_features)
        intercept_D = pm.Normal('intercept_D', mu=0, sigma=1)
        intercept_A = pm.Normal('intercept_A', mu=0, sigma=1)

        logit_D = intercept_D + pm.math.dot(X_train, beta_D)
        logit_A = intercept_A + pm.math.dot(X_train, beta_A)
        logit_H = pt.zeros_like(logit_D)

        logits = pm.math.stack([logit_H, logit_D, logit_A], axis=1)
        p = pm.math.softmax(logits, axis=1)

        pm.Categorical('y_obs', p=p, observed=y_train)

        trace = pm.sample(draws=draws, tune=tune, chains=chains, target_accept=target_accept,
                           progressbar=True, random_seed=42)

    return trace


def predict_bayesian_logistic(trace, scaler, X_test, n_samples=200):
    X_test_s = scaler.transform(X_test)
    posterior = trace.posterior
    beta_D = posterior['beta_D'].values.reshape(-1, posterior['beta_D'].shape[-1])
    beta_A = posterior['beta_A'].values.reshape(-1, posterior['beta_A'].shape[-1])
    intercept_D = posterior['intercept_D'].values.reshape(-1)
    intercept_A = posterior['intercept_A'].values.reshape(-1)

    n_total = beta_D.shape[0]
    sample_idx = np.random.choice(n_total, size=min(n_samples, n_total), replace=False)

    probs_sum = np.zeros((len(X_test_s), 3))
    for i in sample_idx:
        logit_D = intercept_D[i] + X_test_s @ beta_D[i]
        logit_A = intercept_A[i] + X_test_s @ beta_A[i]
        logit_H = np.zeros_like(logit_D)

        logits = np.column_stack([logit_H, logit_D, logit_A])
        exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
        p = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs_sum += p

    return probs_sum / len(sample_idx)


def run_bayesian_logistic_analysis(df_enriched, enriched_feature_cols, test_year=2024, train_years=4,
                                    draws=1000, tune=1000, chains=2, n_samples=200, n_bins=10):
    dates = pd.to_datetime(df_enriched['date'])
    train_mask = ((dates.dt.year >= test_year - train_years) & (dates.dt.year < test_year)).values
    test_mask = (dates.dt.year == test_year).values

    X = df_enriched[enriched_feature_cols].fillna(df_enriched[enriched_feature_cols].median()).values
    y = df_enriched['ft_result'].map(LABEL_TO_IDX).values
    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]

    print(f"📅 Train: {test_year-train_years}-{test_year-1} ({len(X_train)} matches)")
    print(f"📅 Test: {test_year} ({len(X_test)} matches)")

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)

    trace = fit_bayesian_logistic(X_train_s, y_train, draws=draws, tune=tune, chains=chains)

    check_convergence(trace, var_names=('sigma_beta', 'intercept_D', 'intercept_A'))

    print(f"\n🔮 Generating predictions for {len(X_test)} test matches "
          f"({n_samples} posterior samples averaged per match)...")
    proba = predict_bayesian_logistic(trace, scaler, X_test, n_samples=n_samples)

    result = evaluate_poisson_probs(y_test, proba, "Bayesian Logistic Regression (enriched, MCMC)", n_bins=n_bins)

    posterior = trace.posterior
    beta_D_mean = posterior['beta_D'].mean(dim=('chain', 'draw')).values
    beta_D_std = posterior['beta_D'].std(dim=('chain', 'draw')).values
    beta_A_mean = posterior['beta_A'].mean(dim=('chain', 'draw')).values
    beta_A_std = posterior['beta_A'].std(dim=('chain', 'draw')).values

    importance = np.abs(beta_D_mean) + np.abs(beta_A_mean)
    top_idx = np.argsort(-importance)[:10]
    print(f"\n🏆 Top 10 features by posterior coefficient magnitude "
          f"(mean ± std, D and A relative to H):")
    for i in top_idx:
        feat = enriched_feature_cols[i]
        print(f"   {feat:35s} D: {beta_D_mean[i]:+.3f} ± {beta_D_std[i]:.3f}   "
              f"A: {beta_A_mean[i]:+.3f} ± {beta_A_std[i]:.3f}")

    return result, proba, y_test, trace
