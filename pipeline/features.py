from .dixon_coles import generate_poisson_features
from .elo import compute_elo_walk_forward


def build_enriched_feature_set(df, feature_cols, leakage_and_id_cols,
                                half_life_days=365, refit_frequency_days=60,
                                k_factor=20, home_advantage=100):
    print(f"{'='*60}\nGenerating Dixon-Coles (goals) features across full history\n{'='*60}")
    dc_goals = generate_poisson_features(
        df, goal_source='goals', half_life_days=half_life_days, refit_frequency_days=refit_frequency_days
    ).add_prefix('dc_goals_')

    print(f"\n{'='*60}\nGenerating Dixon-Coles (xG) features across full history\n{'='*60}")
    dc_xg = generate_poisson_features(
        df, goal_source='xg', half_life_days=half_life_days, refit_frequency_days=refit_frequency_days
    ).add_prefix('dc_xg_')

    print(f"\n{'='*60}\nGenerating Elo features (single pass, whole history)\n{'='*60}")
    df_elo_full, _ = compute_elo_walk_forward(df, k_factor=k_factor, home_advantage=home_advantage)
    elo_cols = df_elo_full[['elo_home_pre', 'elo_away_pre', 'elo_diff']]

    df_enriched = df.join(dc_goals, how='left').join(dc_xg, how='left').join(elo_cols, how='left')

    enriched_feature_cols = [c for c in df_enriched.columns if c not in leakage_and_id_cols]
    added_cols = [c for c in enriched_feature_cols if c not in feature_cols]
    print(f"\n✅ Feature set: {len(feature_cols)} original + {len(added_cols)} new = {len(enriched_feature_cols)} total")
    print(f"   New columns: {added_cols}")

    return df_enriched, enriched_feature_cols
