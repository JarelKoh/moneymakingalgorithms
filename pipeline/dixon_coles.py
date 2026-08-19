import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from scipy.stats import poisson
from scipy.optimize import minimize_scalar

from .common import LABEL_TO_IDX
from .calibration import evaluate_poisson_probs


def poisson_grid_to_outcome_probs(lambda_home, lambda_away, max_goals=10, rho=0.0):
    home_probs = poisson.pmf(np.arange(max_goals + 1), lambda_home)
    away_probs = poisson.pmf(np.arange(max_goals + 1), lambda_away)
    grid = np.outer(home_probs, away_probs)

    if rho != 0.0:
        grid[0, 0] *= (1 - lambda_home * lambda_away * rho)
        grid[0, 1] *= (1 + lambda_home * rho)
        grid[1, 0] *= (1 + lambda_away * rho)
        grid[1, 1] *= (1 - rho)
        grid = grid / grid.sum()

    p_home_win = np.tril(grid, -1).sum()
    p_draw = np.trace(grid)
    p_away_win = np.triu(grid, 1).sum()
    return p_home_win, p_draw, p_away_win


def build_long_format(df, goal_source='goals'):
    goal_cols = {'goals': ('home_goals', 'away_goals'), 'xg': ('home_xg', 'away_xg')}
    home_col, away_col = goal_cols[goal_source]

    home_rows = pd.DataFrame({
        'team': df['home_team'].values, 'opponent': df['away_team'].values,
        'is_home': 1, 'goals': df[home_col].values,
    })
    away_rows = pd.DataFrame({
        'team': df['away_team'].values, 'opponent': df['home_team'].values,
        'is_home': 0, 'goals': df[away_col].values,
    })
    return pd.concat([home_rows, away_rows], ignore_index=True)


def time_decay_weights(dates, reference_date, half_life_days=180):
    days_ago = (reference_date - pd.to_datetime(dates)).dt.days.clip(lower=0)
    xi = np.log(2) / half_life_days
    return np.exp(-xi * days_ago)


def fit_team_strength_model(df_train, alpha=1e-4, sample_weight=None, goal_source='goals'):
    # alpha=1.0 (sklearn's default) over-regularizes badly here: each team's
    # attack/defense dummy is only "on" for a small slice of rows, while
    # is_home is "on" for half of every row, so ridge penalty disproportionately
    # crushes the sparse team columns toward 0 and leaves home-advantage as
    # nearly the only surviving signal -- the model then predicts Home almost
    # everywhere. Empirically alpha in [1e-6, 1e-4] all perform about the same;
    # 1e-4 is used as a small safety margin rather than the literal best value.
    long_df = build_long_format(df_train, goal_source=goal_source)
    teams = sorted(set(long_df['team']) | set(long_df['opponent']))

    attack = pd.get_dummies(long_df['team'], prefix='attack').reindex(
        columns=[f'attack_{t}' for t in teams], fill_value=0)
    defense = pd.get_dummies(long_df['opponent'], prefix='defense').reindex(
        columns=[f'defense_{t}' for t in teams], fill_value=0)

    X = pd.concat([attack, defense], axis=1)
    X['is_home'] = long_df['is_home'].values
    y = long_df['goals'].values

    # Each match became 2 rows in long format (home + away perspective); the
    # same per-match weight applies to both.
    long_weight = np.concatenate([sample_weight, sample_weight]) if sample_weight is not None else None

    model = PoissonRegressor(alpha=alpha, max_iter=500)
    model.fit(X, y, sample_weight=long_weight)

    return {'model': model, 'teams': teams, 'columns': X.columns.tolist()}


def predict_team_strength(model_info, home_team, away_team, rho=0.0, max_goals=10):
    model, columns = model_info['model'], model_info['columns']

    def build_row(team, opponent, is_home):
        row = pd.Series(0.0, index=columns)
        if f'attack_{team}' in row.index:
            row[f'attack_{team}'] = 1.0
        if f'defense_{opponent}' in row.index:
            row[f'defense_{opponent}'] = 1.0
        row['is_home'] = is_home
        return row

    X = pd.DataFrame([build_row(home_team, away_team, 1), build_row(away_team, home_team, 0)])
    lambda_home, lambda_away = model.predict(X)

    p_h, p_d, p_a = poisson_grid_to_outcome_probs(lambda_home, lambda_away, max_goals=max_goals, rho=rho)
    return lambda_home, lambda_away, p_h, p_d, p_a


def dixon_coles_tau_vec(x, y, lam, mu, rho):
    tau = np.ones_like(lam, dtype=float)
    tau = np.where((x == 0) & (y == 0), 1 - lam * mu * rho, tau)
    tau = np.where((x == 0) & (y == 1), 1 + lam * rho, tau)
    tau = np.where((x == 1) & (y == 0), 1 + mu * rho, tau)
    tau = np.where((x == 1) & (y == 1), 1 - rho, tau)
    return tau


def fit_dixon_coles_rho(df_train, model_info, max_goals=10, sample_weight=None):
    lh_list, la_list = [], []
    for home_team, away_team in zip(df_train['home_team'], df_train['away_team']):
        lh, la, *_ = predict_team_strength(model_info, home_team, away_team, rho=0.0, max_goals=max_goals)
        lh_list.append(lh)
        la_list.append(la)

    lh_arr, la_arr = np.array(lh_list), np.array(la_list)
    hg_arr = df_train['home_goals'].values.astype(int)
    ag_arr = df_train['away_goals'].values.astype(int)
    w_arr = np.ones(len(df_train)) if sample_weight is None else np.asarray(sample_weight)

    def neg_log_likelihood(rho):
        tau = np.clip(dixon_coles_tau_vec(hg_arr, ag_arr, lh_arr, la_arr, rho), 1e-10, None)
        p = np.clip(poisson.pmf(hg_arr, lh_arr) * poisson.pmf(ag_arr, la_arr) * tau, 1e-10, None)
        return -np.sum(w_arr * np.log(p))

    result = minimize_scalar(neg_log_likelihood, bounds=(-0.2, 0.2), method='bounded')
    return result.x


def run_poisson_walk_forward(df, test_year=2024, train_years=4, refit_frequency_days=30,
                              rho_adjustment=True, half_life_days=365, n_bins=10, verbose=True,
                              goal_source='goals'):
    dates = pd.to_datetime(df['date'])
    train_start_year = test_year - train_years

    df_test = df[dates.dt.year == test_year].sort_values('date').reset_index(drop=True)
    test_dates = pd.to_datetime(df_test['date'])

    first_test_date, last_test_date = test_dates.min(), test_dates.max()
    checkpoints = pd.date_range(first_test_date, last_test_date, freq=f'{refit_frequency_days}D')
    if len(checkpoints) == 0 or checkpoints[0] > first_test_date:
        checkpoints = pd.DatetimeIndex([first_test_date]).append(checkpoints)

    all_probs, all_true, rhos, train_sizes = [], [], [], []

    for i, checkpoint in enumerate(checkpoints):
        window_end = checkpoints[i + 1] if i + 1 < len(checkpoints) else last_test_date + pd.Timedelta(days=1)
        window_mask = (test_dates >= checkpoint) & (test_dates < window_end)
        df_window = df_test[window_mask]
        if len(df_window) == 0:
            continue

        train_mask = (dates.dt.year >= train_start_year) & (dates < checkpoint)
        df_train_i = df[train_mask].reset_index(drop=True)

        train_weight = None
        if half_life_days is not None:
            reference_date = pd.to_datetime(df_train_i['date']).max()
            train_weight = time_decay_weights(df_train_i['date'], reference_date, half_life_days=half_life_days).values

        model_info = fit_team_strength_model(df_train_i, sample_weight=train_weight, goal_source=goal_source)
        rho = 0.0
        if rho_adjustment:
            rho = fit_dixon_coles_rho(df_train_i, model_info, sample_weight=train_weight)

        window_probs = np.array([
            predict_team_strength(model_info, h, a, rho=rho)[2:]
            for h, a in zip(df_window['home_team'], df_window['away_team'])
        ])

        all_probs.append(window_probs)
        all_true.append(df_window['ft_result'].map(LABEL_TO_IDX).values)
        rhos.append(rho)
        train_sizes.append(len(df_train_i))

        if verbose:
            shown_end = min(window_end, last_test_date + pd.Timedelta(days=1)) - pd.Timedelta(days=1)
            print(f"  Refit #{i+1:2d}: train through {checkpoint.date()} ({len(df_train_i):5,} matches) "
                  f"-> predict {len(df_window):3d} matches through {shown_end.date()}  (rho={rho:+.4f})")

    proba = np.vstack(all_probs)
    y_true = np.concatenate(all_true)

    print(f"\n📊 Walk-Forward Team-Strength Poisson "
          f"(train_years={train_years}, half_life={half_life_days}d, goal_source={goal_source}, "
          f"{len(train_sizes)} refits every ~{refit_frequency_days}d)")
    result = evaluate_poisson_probs(
        y_true, proba, "Team-Strength Poisson (walk-forward + time decay)", n_bins=n_bins
    )
    result['train_years'] = train_years
    result['num_refits'] = len(train_sizes)
    result['first_train_size'] = train_sizes[0]
    result['last_train_size'] = train_sizes[-1]
    return result, proba, y_true


def generate_poisson_features(df, goal_source='goals', half_life_days=365, refit_frequency_days=60,
                               burn_in_years=1, rho_adjustment=True, verbose=True):
    df = df.sort_values('date')
    dates = pd.to_datetime(df['date'])
    earliest_year = dates.dt.year.min()
    burn_in_cutoff_year = earliest_year + burn_in_years

    eligible_mask = (dates.dt.year >= burn_in_cutoff_year).values
    df_eligible = df[eligible_mask]
    eligible_dates = pd.to_datetime(df_eligible['date'])

    first_date, last_date = eligible_dates.min(), eligible_dates.max()
    checkpoints = pd.date_range(first_date, last_date, freq=f'{refit_frequency_days}D')
    if len(checkpoints) == 0 or checkpoints[0] > first_date:
        checkpoints = pd.DatetimeIndex([first_date]).append(checkpoints)

    all_probs, all_index = [], []

    for i, checkpoint in enumerate(checkpoints):
        window_end = checkpoints[i + 1] if i + 1 < len(checkpoints) else last_date + pd.Timedelta(days=1)
        window_mask = (eligible_dates >= checkpoint) & (eligible_dates < window_end)
        df_window = df_eligible[window_mask]
        if len(df_window) == 0:
            continue

        train_mask = (dates < checkpoint).values
        df_train_i = df[train_mask].reset_index(drop=True)

        train_weight = None
        if half_life_days is not None:
            reference_date = pd.to_datetime(df_train_i['date']).max()
            train_weight = time_decay_weights(df_train_i['date'], reference_date, half_life_days=half_life_days).values

        model_info = fit_team_strength_model(df_train_i, sample_weight=train_weight, goal_source=goal_source)
        rho = 0.0
        if rho_adjustment:
            rho = fit_dixon_coles_rho(df_train_i, model_info, sample_weight=train_weight)

        window_probs = np.array([
            predict_team_strength(model_info, h, a, rho=rho)[2:]
            for h, a in zip(df_window['home_team'], df_window['away_team'])
        ])

        all_probs.append(window_probs)
        all_index.append(df_window.index.values)

        if verbose and (i % 5 == 0 or i == len(checkpoints) - 1):
            print(f"  Refit #{i+1}/{len(checkpoints)}: train through {checkpoint.date()} "
                  f"({len(df_train_i):,} matches) -> generated features for {len(df_window)} matches")

    proba = np.vstack(all_probs)
    index = np.concatenate(all_index)
    result = pd.DataFrame({'p_home': proba[:, 0], 'p_draw': proba[:, 1], 'p_away': proba[:, 2]}, index=index)

    n_missing = len(df) - len(result)
    print(f"\n📊 Generated {goal_source} Dixon-Coles features for {len(result):,}/{len(df):,} matches "
          f"({n_missing:,} matches from the first {burn_in_years} season(s) have no prior history, left NaN)")

    return result
