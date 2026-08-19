import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from .common import LABEL_TO_IDX
from .calibration import evaluate_poisson_probs


def compute_elo_walk_forward(df, k_factor=20, base_rating=1500, home_advantage=100):
    # sort_values (no reset_index!) keeps df_master's original row index intact,
    # just reordered by date -- needed so elo_home_pre/elo_away_pre/elo_diff can
    # later be merged back onto the same rows other models use (e.g. for a
    # correlation check against Logistic Regression / Dixon-Coles). enumerate()
    # gives the 0-based position needed to write into the plain numpy arrays,
    # kept separate from the (preserved) original DataFrame index.
    df = df.sort_values('date')
    ratings = {}  # keyed by (league_code, team) -- leagues never share matches
    pre_home = np.empty(len(df))
    pre_away = np.empty(len(df))

    for pos, row in enumerate(df.itertuples()):
        home_key = (row.league_code, row.home_team)
        away_key = (row.league_code, row.away_team)
        r_home = ratings.get(home_key, base_rating)
        r_away = ratings.get(away_key, base_rating)

        pre_home[pos] = r_home
        pre_away[pos] = r_away

        e_home = 1 / (1 + 10 ** ((r_away - (r_home + home_advantage)) / 400))
        e_away = 1 - e_home

        if row.ft_result == 'H':
            s_home, s_away = 1.0, 0.0
        elif row.ft_result == 'A':
            s_home, s_away = 0.0, 1.0
        else:
            s_home, s_away = 0.5, 0.5

        ratings[home_key] = r_home + k_factor * (s_home - e_home)
        ratings[away_key] = r_away + k_factor * (s_away - e_away)

    df = df.copy()
    df['elo_home_pre'] = pre_home
    df['elo_away_pre'] = pre_away
    df['elo_diff'] = df['elo_home_pre'] - df['elo_away_pre']
    return df, ratings


def elo_diff_to_probabilities(elo_diff_train, y_train, elo_diff_test):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(elo_diff_train.reshape(-1, 1))
    model = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=1000)
    model.fit(X_train, y_train)

    X_test = scaler.transform(elo_diff_test.reshape(-1, 1))
    return model.predict_proba(X_test)


def show_elo_standings(df_elo, ratings, top_n=5):
    print(f"\n🏆 Final Elo standings (top {top_n} per league):")
    for league in sorted(df_elo['league_code'].unique()):
        league_name = df_elo.loc[df_elo['league_code'] == league, 'league_name'].iloc[0]
        league_ratings = {team: r for (lg, team), r in ratings.items() if lg == league}
        top = sorted(league_ratings.items(), key=lambda x: -x[1])[:top_n]
        print(f"\n  {league_name}:")
        for team, rating in top:
            print(f"    {team:28s} {rating:.0f}")


def run_elo_analysis(df, test_year=2024, train_years=4, k_factor=20, base_rating=1500,
                      home_advantage=100, n_bins=10):
    earliest_year = pd.to_datetime(df['date']).min().year
    print(f"🏆 Computing Elo (k={k_factor}, base={base_rating}, home_adv={home_advantage}), "
          f"continuous walk-forward from {earliest_year} onward, per league...")
    df_elo, final_ratings = compute_elo_walk_forward(
        df, k_factor=k_factor, base_rating=base_rating, home_advantage=home_advantage
    )

    dates = pd.to_datetime(df_elo['date'])
    train_mask = ((dates.dt.year >= test_year - train_years) & (dates.dt.year < test_year)).values
    test_mask = (dates.dt.year == test_year).values

    y = df_elo['ft_result'].map(LABEL_TO_IDX).values
    elo_diff = df_elo['elo_diff'].values

    print(f"📅 Calibrating elo_diff -> H/D/A on {train_mask.sum()} training matches "
          f"({test_year-train_years}-{test_year-1}), testing on {test_mask.sum()} ({test_year})")
    proba_test = elo_diff_to_probabilities(elo_diff[train_mask], y[train_mask], elo_diff[test_mask])
    y_test = y[test_mask]

    result = evaluate_poisson_probs(y_test, proba_test, "Elo Rating (walk-forward)", n_bins=n_bins)

    elo_probs_df = pd.DataFrame(
        {'p_home': proba_test[:, 0], 'p_draw': proba_test[:, 1], 'p_away': proba_test[:, 2]},
        index=df_elo.index[test_mask],
    )

    show_elo_standings(df_elo, final_ratings)

    return result, elo_probs_df, df_elo
