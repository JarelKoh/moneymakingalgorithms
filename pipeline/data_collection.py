import asyncio
import aiohttp
import pandas as pd
import numpy as np


### gets main data
async def fetch_understat_league_data(session, league_code, season):
    url = f"https://understat.com/getLeagueData/{league_code}/{season}"
    headers = {
        "X-Requested-With": "XMLHttpRequest",
        "Referer": f"https://understat.com/league/{league_code}/{season}",
    }
    async with session.get(url, headers=headers) as r:
        r.raise_for_status()
        data = await r.json(content_type=None)
        return data["dates"]


def create_matches_dataframe(fixtures):
    matches = []

    for match in fixtures:
        # Helper function to safely convert to number
        def safe_number(value, default=0):
            if value is None or value == '':
                return default
            try:
                return float(value)
            except (ValueError, TypeError):
                return default

        # Helper function to safely convert to int
        def safe_int(value, default=None):
            if value is None or value == '':
                return default
            try:
                return int(float(value))
            except (ValueError, TypeError):
                return default

        match_data = {
            # Basic info
            'match_id': match.get('id'),
            'date': match.get('datetime'),
            'is_result': match.get('isResult'),

            # Home team
            'home_team_id': match.get('h', {}).get('id'),
            'home_team': match.get('h', {}).get('title'),
            'home_short': match.get('h', {}).get('short_title'),
            'home_goals': safe_int(match.get('goals', {}).get('h')),
            'home_xg': safe_number(match.get('xG', {}).get('h')),

            # Away team
            'away_team_id': match.get('a', {}).get('id'),
            'away_team': match.get('a', {}).get('title'),
            'away_short': match.get('a', {}).get('short_title'),
            'away_goals': safe_int(match.get('goals', {}).get('a')),
            'away_xg': safe_number(match.get('xG', {}).get('a')),

            # Predictions/forecast
            'forecast_home_win': safe_number(match.get('forecast', {}).get('w')),
            'forecast_draw': safe_number(match.get('forecast', {}).get('d')),
            'forecast_away_win': safe_number(match.get('forecast', {}).get('l')),
        }

        matches.append(match_data)

    df = pd.DataFrame(matches)

    # Convert date to datetime
    df['date'] = pd.to_datetime(df['date'])

    # Add derived columns (only for completed matches)
    df['total_goals'] = df['home_goals'].fillna(0) + df['away_goals'].fillna(0)
    df['total_xg'] = df['home_xg'] + df['away_xg']
    df['goal_difference'] = df['home_goals'].fillna(0) - df['away_goals'].fillna(0)

    # Ground truth result, derived directly from Understat's own final score
    # (no football-data.co.uk needed for this)
    df['ft_result'] = np.where(df['goal_difference'] > 0, 'H',
                        np.where(df['goal_difference'] < 0, 'A', 'D'))

    # Sort by date
    df = df.sort_values('date').reset_index(drop=True)

    return df


### Adds rolling features


def add_rolling_xg_features(df, windows=[3, 5, 10]):
    df = df.copy()
    df = df.sort_values('date').reset_index(drop=True)

    # Initialize new columns
    for window in windows:
        df[f'home_xg_avg_{window}'] = None
        df[f'home_xga_avg_{window}'] = None
        df[f'away_xg_avg_{window}'] = None
        df[f'away_xga_avg_{window}'] = None

    # Get unique teams
    home_teams = set(df['home_team'].dropna())
    away_teams = set(df['away_team'].dropna())
    all_teams = home_teams.union(away_teams)

    print(f"🔄 Calculating rolling xG for {len(all_teams)} teams...")

    # For each match, calculate rolling averages
    for idx, match in df.iterrows():
        match_date = match['date']
        home_team = match['home_team']
        away_team = match['away_team']

        # Get historical matches before this match for home team
        home_team_history = df[
            (df['date'] < match_date) &
            ((df['home_team'] == home_team) | (df['away_team'] == home_team)) &
            (df['is_result'] == True)  # Only completed matches
        ].copy()

        # Get historical matches before this match for away team
        away_team_history = df[
            (df['date'] < match_date) &
            ((df['home_team'] == away_team) | (df['away_team'] == away_team)) &
            (df['is_result'] == True)  # Only completed matches
        ].copy()

        # Calculate rolling averages for different windows
        for window in windows:
            # HOME TEAM rolling averages
            if len(home_team_history) > 0:
                recent_home = home_team_history.tail(window)

                # Calculate xG for (goals scored equivalent)
                home_xg_values = []
                home_xga_values = []

                for _, hist_match in recent_home.iterrows():
                    if hist_match['home_team'] == home_team:
                        # Team was playing at home
                        home_xg_values.append(hist_match['home_xg'])
                        home_xga_values.append(hist_match['away_xg'])
                    else:
                        # Team was playing away
                        home_xg_values.append(hist_match['away_xg'])
                        home_xga_values.append(hist_match['home_xg'])

                if home_xg_values:
                    df.loc[idx, f'home_xg_avg_{window}'] = sum(home_xg_values) / len(home_xg_values)
                    df.loc[idx, f'home_xga_avg_{window}'] = sum(home_xga_values) / len(home_xga_values)

            # AWAY TEAM rolling averages
            if len(away_team_history) > 0:
                recent_away = away_team_history.tail(window)

                # Calculate xG for (goals scored equivalent)
                away_xg_values = []
                away_xga_values = []

                for _, hist_match in recent_away.iterrows():
                    if hist_match['home_team'] == away_team:
                        # Team was playing at home
                        away_xg_values.append(hist_match['home_xg'])
                        away_xga_values.append(hist_match['away_xg'])
                    else:
                        # Team was playing away
                        away_xg_values.append(hist_match['away_xg'])
                        away_xga_values.append(hist_match['home_xg'])

                if away_xg_values:
                    df.loc[idx, f'away_xg_avg_{window}'] = sum(away_xg_values) / len(away_xg_values)
                    df.loc[idx, f'away_xga_avg_{window}'] = sum(away_xga_values) / len(away_xga_values)

        # Progress indicator
        if idx % 50 == 0:
            print(f"  Processed {idx}/{len(df)} matches...")

    print(f"✅ Rolling xG features added!")
    return df


### Adds league positions
def initialize_team_stats(teams):
    team_stats = {}
    for team in teams:
        team_stats[team] = {
            'games_played': 0,
            'wins': 0,
            'draws': 0,
            'losses': 0,
            'goals_for': 0,
            'goals_against': 0,
            'points': 0,
            'goal_difference': 0
        }
    return team_stats


def update_team_stats(team_stats, home_team, away_team, home_goals, away_goals):
    # Determine match result
    if home_goals > away_goals:
        # Home win
        team_stats[home_team]['wins'] += 1
        team_stats[home_team]['points'] += 3
        team_stats[away_team]['losses'] += 1
    elif home_goals < away_goals:
        # Away win
        team_stats[away_team]['wins'] += 1
        team_stats[away_team]['points'] += 3
        team_stats[home_team]['losses'] += 1
    else:
        # Draw
        team_stats[home_team]['draws'] += 1
        team_stats[home_team]['points'] += 1
        team_stats[away_team]['draws'] += 1
        team_stats[away_team]['points'] += 1

    # Update games played and goals
    team_stats[home_team]['games_played'] += 1
    team_stats[away_team]['games_played'] += 1

    team_stats[home_team]['goals_for'] += home_goals
    team_stats[home_team]['goals_against'] += away_goals

    team_stats[away_team]['goals_for'] += away_goals
    team_stats[away_team]['goals_against'] += home_goals

    # Update goal difference
    team_stats[home_team]['goal_difference'] = (
        team_stats[home_team]['goals_for'] - team_stats[home_team]['goals_against']
    )
    team_stats[away_team]['goal_difference'] = (
        team_stats[away_team]['goals_for'] - team_stats[away_team]['goals_against']
    )

    return team_stats


def calculate_league_table(team_stats):
    # Convert to list for sorting
    table_data = []
    for team, stats in team_stats.items():
        table_data.append((team, stats))

    # Sort by EPL rules: Points DESC, Goal Difference DESC, Goals For DESC, Team Name ASC
    table_data.sort(key=lambda x: (
        -x[1]['points'],           # Points (descending)
        -x[1]['goal_difference'],  # Goal difference (descending)
        -x[1]['goals_for'],        # Goals for (descending)
        x[0]                       # Team name (ascending)
    ))

    # Assign positions
    league_table = {}
    for position, (team, stats) in enumerate(table_data, 1):
        league_table[team] = {
            'position': position,
            'points': stats['points'],
            'games_played': stats['games_played'],
            'goal_difference': stats['goal_difference'],
            'goals_for': stats['goals_for'],
            'goals_against': stats['goals_against']
        }

    return league_table


def add_league_positions(df):
    df = df.copy()
    df = df.sort_values('date').reset_index(drop=True)

    # Get all unique teams
    home_teams = set(df['home_team'].dropna())
    away_teams = set(df['away_team'].dropna())
    all_teams = home_teams.union(away_teams)

    print(f"🏆 Calculating league positions for {len(all_teams)} teams...")
    print(f"📊 Processing {len(df)} matches chronologically...")

    # Initialize team stats
    team_stats = initialize_team_stats(all_teams)

    # Initialize new columns
    df['home_team_position'] = None
    df['away_team_position'] = None
    df['position_difference'] = None
    df['home_team_points'] = None
    df['away_team_points'] = None

    # Process each match chronologically
    for idx, match in df.iterrows():
        home_team = match['home_team']
        away_team = match['away_team']

        # Calculate league table as it stands BEFORE this match
        current_table = calculate_league_table(team_stats)

        # Get positions before the match (only if teams have played games)
        if team_stats[home_team]['games_played'] > 0:
            df.loc[idx, 'home_team_position'] = current_table[home_team]['position']
            df.loc[idx, 'home_team_points'] = current_table[home_team]['points']

        if team_stats[away_team]['games_played'] > 0:
            df.loc[idx, 'away_team_position'] = current_table[away_team]['position']
            df.loc[idx, 'away_team_points'] = current_table[away_team]['points']

        # Calculate position difference (if both teams have positions)
        if (df.loc[idx, 'home_team_position'] is not None and
            df.loc[idx, 'away_team_position'] is not None):
            df.loc[idx, 'position_difference'] = (
                df.loc[idx, 'home_team_position'] - df.loc[idx, 'away_team_position']
            )

        # Update team stats AFTER recording positions (only for completed matches)
        if match['is_result'] and pd.notna(match['home_goals']) and pd.notna(match['away_goals']):
            team_stats = update_team_stats(
                team_stats,
                home_team,
                away_team,
                int(match['home_goals']),
                int(match['away_goals'])
            )

        # Progress indicator
        if idx % 50 == 0:
            print(f"  Processed {idx}/{len(df)} matches...")

    print(f"✅ League positions added!")

    # Show sample of final league table
    final_table = calculate_league_table(team_stats)
    print(f"\n📋 Final League Table (sample):")
    sorted_teams = sorted(final_table.items(), key=lambda x: x[1]['position'])
    for team, stats in sorted_teams[:5]:  # Top 5
        print(f"  {stats['position']:2d}. {team:20s} - {stats['points']:2d} pts, GD: {stats['goal_difference']:+3d}")

    return df


### Adding momentum Analysis
def calculate_opponent_strength(opponent_position, goal_difference, total_teams=20):
    if pd.isna(opponent_position):
        return 0.5  # Default mid-table strength for early season

    if goal_difference >= 0:
        # Positive result: reward beating strong teams more
        # Strong opponent (1st place) = high weight, weak opponent (20th) = low weight
        strength_factor = (total_teams + 1 - opponent_position) / total_teams
    else:
        # Negative result: penalize losing to weak teams more
        # Weak opponent (20th place) = high weight, strong opponent (1st) = low weight
        strength_factor = opponent_position / total_teams

    return strength_factor


def add_weighted_form_features(df, windows=[5]):
    df = df.copy()
    df = df.sort_values('date').reset_index(drop=True)

    # Initialize new columns for each window with proper float dtype
    for window in windows:
        df[f'home_weighted_gd_{window}'] = np.nan
        df[f'home_avg_weighted_gd_{window}'] = np.nan
        df[f'home_strength_of_schedule_{window}'] = np.nan
        df[f'home_gd_vs_expectation_{window}'] = np.nan

        df[f'away_weighted_gd_{window}'] = np.nan
        df[f'away_avg_weighted_gd_{window}'] = np.nan
        df[f'away_strength_of_schedule_{window}'] = np.nan
        df[f'away_gd_vs_expectation_{window}'] = np.nan

    # Get unique teams
    home_teams = set(df['home_team'].dropna())
    away_teams = set(df['away_team'].dropna())
    all_teams = home_teams.union(away_teams)

    print(f"⚽ Calculating weighted form for {len(all_teams)} teams...")

    # For each match, calculate weighted form features
    for idx, match in df.iterrows():
        match_date = match['date']
        home_team = match['home_team']
        away_team = match['away_team']

        # Get historical matches before this match for both teams
        for team_type, team_name in [('home', home_team), ('away', away_team)]:
            team_history = df[
                (df['date'] < match_date) &
                ((df['home_team'] == team_name) | (df['away_team'] == team_name)) &
                (df['is_result'] == True) &  # Only completed matches
                (pd.notna(df['home_goals'])) & (pd.notna(df['away_goals']))  # Valid goal data
            ].copy()

            # Calculate weighted form for different windows
            for window in windows:
                if len(team_history) > 0:
                    recent_matches = team_history.tail(window)

                    weighted_gds = []
                    opponent_strengths = []
                    raw_gds = []

                    for _, hist_match in recent_matches.iterrows():
                        # Ensure we have valid goal data
                        try:
                            home_goals = float(hist_match['home_goals'])
                            away_goals = float(hist_match['away_goals'])
                        except (ValueError, TypeError):
                            continue  # Skip matches with invalid goal data

                        # Determine if team was home or away, and get goal difference and opponent
                        if hist_match['home_team'] == team_name:
                            # Team was playing at home
                            goal_diff = home_goals - away_goals
                            opponent_position = hist_match['away_team_position']
                        else:
                            # Team was playing away
                            goal_diff = away_goals - home_goals
                            opponent_position = hist_match['home_team_position']

                        # Calculate opponent strength and weighted goal difference
                        opponent_strength = calculate_opponent_strength(opponent_position, goal_diff)
                        weighted_gd = goal_diff * opponent_strength

                        weighted_gds.append(weighted_gd)
                        opponent_strengths.append(opponent_strength)
                        raw_gds.append(goal_diff)

                    if weighted_gds:  # If we have data
                        # Calculate metrics
                        total_weighted_gd = float(sum(weighted_gds))
                        avg_weighted_gd = float(total_weighted_gd / len(weighted_gds))
                        avg_opponent_strength = float(sum(opponent_strengths) / len(opponent_strengths))

                        # Expected goal difference (0 against average opponent strength)
                        # Simplified: assume 0 GD is expected against any opponent
                        expected_gd = 0.0
                        actual_avg_gd = float(sum(raw_gds) / len(raw_gds))
                        gd_vs_expectation = actual_avg_gd - expected_gd

                        # Store results with explicit float conversion
                        df.loc[idx, f'{team_type}_weighted_gd_{window}'] = total_weighted_gd
                        df.loc[idx, f'{team_type}_avg_weighted_gd_{window}'] = avg_weighted_gd
                        df.loc[idx, f'{team_type}_strength_of_schedule_{window}'] = avg_opponent_strength
                        df.loc[idx, f'{team_type}_gd_vs_expectation_{window}'] = gd_vs_expectation

        # Progress indicator
        if idx % 50 == 0:
            print(f"  Processed {idx}/{len(df)} matches...")

    # Ensure all new columns are proper float dtype
    for window in windows:
        numeric_cols = [
            f'home_weighted_gd_{window}', f'home_avg_weighted_gd_{window}',
            f'home_strength_of_schedule_{window}', f'home_gd_vs_expectation_{window}',
            f'away_weighted_gd_{window}', f'away_avg_weighted_gd_{window}',
            f'away_strength_of_schedule_{window}', f'away_gd_vs_expectation_{window}'
        ]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    print(f"✅ Weighted form features added!")
    return df


### adding xgd momentum analysis
def calculate_opponent_strength_xgd(opponent_position, xg_difference, total_teams=20):
    if pd.isna(opponent_position):
        return 0.5  # Default mid-table strength for early season

    if xg_difference >= 0:
        # Positive xGD: reward dominating strong teams more
        strength_factor = (total_teams + 1 - opponent_position) / total_teams
    else:
        # Negative xGD: penalize being dominated by weak teams more
        strength_factor = opponent_position / total_teams

    return strength_factor


def add_weighted_xgd_features(df, windows=[5]):
    df = df.copy()
    df = df.sort_values('date').reset_index(drop=True)

    # Initialize new columns for each window with proper float dtype
    for window in windows:
        df[f'home_weighted_xgd_{window}'] = np.nan
        df[f'home_avg_weighted_xgd_{window}'] = np.nan
        df[f'home_xg_strength_of_schedule_{window}'] = np.nan
        df[f'home_xgd_vs_expectation_{window}'] = np.nan

        df[f'away_weighted_xgd_{window}'] = np.nan
        df[f'away_avg_weighted_xgd_{window}'] = np.nan
        df[f'away_xg_strength_of_schedule_{window}'] = np.nan
        df[f'away_xgd_vs_expectation_{window}'] = np.nan

    # Get unique teams
    home_teams = set(df['home_team'].dropna())
    away_teams = set(df['away_team'].dropna())
    all_teams = home_teams.union(away_teams)

    print(f"⚽ Calculating weighted xGD form for {len(all_teams)} teams...")

    # For each match, calculate weighted xGD form features
    for idx, match in df.iterrows():
        match_date = match['date']
        home_team = match['home_team']
        away_team = match['away_team']

        # Get historical matches before this match for both teams
        for team_type, team_name in [('home', home_team), ('away', away_team)]:
            team_history = df[
                (df['date'] < match_date) &
                ((df['home_team'] == team_name) | (df['away_team'] == team_name)) &
                (df['is_result'] == True) &  # Only completed matches
                (pd.notna(df['home_xg'])) & (pd.notna(df['away_xg']))  # Valid xG data
            ].copy()

            # Calculate weighted xGD form for different windows
            for window in windows:
                if len(team_history) > 0:
                    recent_matches = team_history.tail(window)

                    weighted_xgds = []
                    opponent_strengths = []
                    raw_xgds = []

                    for _, hist_match in recent_matches.iterrows():
                        # Ensure we have valid xG data
                        try:
                            home_xg = float(hist_match['home_xg'])
                            away_xg = float(hist_match['away_xg'])
                        except (ValueError, TypeError):
                            continue  # Skip matches with invalid xG data

                        # Determine if team was home or away, and get xGD and opponent
                        if hist_match['home_team'] == team_name:
                            # Team was playing at home
                            xg_diff = home_xg - away_xg
                            opponent_position = hist_match['away_team_position']
                        else:
                            # Team was playing away
                            xg_diff = away_xg - home_xg
                            opponent_position = hist_match['home_team_position']

                        # Calculate opponent strength and weighted xGD
                        opponent_strength = calculate_opponent_strength_xgd(opponent_position, xg_diff)
                        weighted_xgd = xg_diff * opponent_strength

                        weighted_xgds.append(weighted_xgd)
                        opponent_strengths.append(opponent_strength)
                        raw_xgds.append(xg_diff)

                    if weighted_xgds:  # If we have data
                        # Calculate metrics
                        total_weighted_xgd = float(sum(weighted_xgds))
                        avg_weighted_xgd = float(total_weighted_xgd / len(weighted_xgds))
                        avg_opponent_strength = float(sum(opponent_strengths) / len(opponent_strengths))

                        # Expected xGD (0 against any opponent strength)
                        expected_xgd = 0.0
                        actual_avg_xgd = float(sum(raw_xgds) / len(raw_xgds))
                        xgd_vs_expectation = actual_avg_xgd - expected_xgd

                        # Store results with explicit float conversion
                        df.loc[idx, f'{team_type}_weighted_xgd_{window}'] = total_weighted_xgd
                        df.loc[idx, f'{team_type}_avg_weighted_xgd_{window}'] = avg_weighted_xgd
                        df.loc[idx, f'{team_type}_xg_strength_of_schedule_{window}'] = avg_opponent_strength
                        df.loc[idx, f'{team_type}_xgd_vs_expectation_{window}'] = xgd_vs_expectation

        # Progress indicator
        if idx % 50 == 0:
            print(f"  Processed {idx}/{len(df)} matches...")

    # Ensure all new columns are proper float dtype
    for window in windows:
        numeric_cols = [
            f'home_weighted_xgd_{window}', f'home_avg_weighted_xgd_{window}',
            f'home_xg_strength_of_schedule_{window}', f'home_xgd_vs_expectation_{window}',
            f'away_weighted_xgd_{window}', f'away_avg_weighted_xgd_{window}',
            f'away_xg_strength_of_schedule_{window}', f'away_xgd_vs_expectation_{window}'
        ]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    print(f"✅ Weighted xGD form features added!")
    return df


# Configuration for multiple leagues (Understat league codes -> display names)
LEAGUES_CONFIG = {
    'epl': {'understat': 'epl', 'name': 'Premier League'},
    'la_liga': {'understat': 'la_liga', 'name': 'La Liga'},
    'bundesliga': {'understat': 'bundesliga', 'name': 'Bundesliga'},
    'serie_a': {'understat': 'serie_a', 'name': 'Serie A'},
    'ligue_1': {'understat': 'ligue_1', 'name': 'Ligue 1'}
}

SEASONS = [2020, 2021, 2022, 2023, 2024]  # Adjust as needed


async def process_single_league_complete(league_key, seasons):
    config = LEAGUES_CONFIG[league_key]
    understat_code = config['understat']
    league_name = config['name']

    print(f"\n🏆 PROCESSING {league_name.upper()}")
    print("="*60)

    try:
        processed_seasons = []

        async with aiohttp.ClientSession() as session:
            for season in seasons:
                print(f"\n📅 Processing {league_name} {season} season...")

                try:
                    # Step 1: Get raw season data
                    print(f"  📥 Fetching raw data...")
                    fixtures = await fetch_understat_league_data(session, understat_code, season)

                    df_season = create_matches_dataframe(fixtures)
                    df_season['season'] = season
                    df_season['league_code'] = league_key
                    df_season['league_name'] = league_name
                    print(f"    ✅ {len(df_season)} matches fetched")

                    # Step 2: Add all features within this season
                    print(f"  ⚽ Adding rolling xG features...")
                    df_with_xg = add_rolling_xg_features(df_season, windows=[3, 5, 10])

                    print(f"  🏆 Adding league positions...")
                    df_with_positions = add_league_positions(df_with_xg)

                    print(f"  📈 Adding weighted form features...")
                    df_with_form = add_weighted_form_features(df_with_positions, windows=[5])

                    print(f"  📊 Adding weighted xGD features...")
                    df_complete = add_weighted_xgd_features(df_with_form, windows=[5])

                    # Step 3: Clean up early season matches for this season only
                    original_count = len(df_complete)
                    df_clean = df_complete.dropna(subset=['home_team_position', 'away_team_position'])
                    removed_count = original_count - len(df_clean)

                    print(f"  🧹 Removed {removed_count} early season matches")
                    print(f"  ✅ {season} complete: {len(df_clean)} matches with features")

                    processed_seasons.append(df_clean)

                except Exception as e:
                    print(f"  ❌ Failed {season}: {e}")
                    continue

        if not processed_seasons:
            print(f"❌ No seasons processed for {league_name}")
            return None

        # Step 4: NOW combine all processed seasons for this league
        print(f"\n🔗 Combining {len(processed_seasons)} processed seasons for {league_name}...")
        df_league_complete = pd.concat(processed_seasons, ignore_index=True)
        df_league_complete = df_league_complete.sort_values('date').reset_index(drop=True)

        print(f"✅ {league_name} complete: {len(df_league_complete)} total matches with full features")

        season_breakdown = df_league_complete.groupby('season').size()
        print(f"   Season breakdown: {dict(season_breakdown)}")

        return df_league_complete

    except Exception as e:
        print(f"❌ Error processing {league_name}: {e}")
        return None


async def process_all_leagues_understat(leagues_to_process, seasons):
    print("🚀 PROCESSING ALL LEAGUES - UNDERSTAT DATA")
    print("="*80)

    league_dataframes = {}

    for league_key in leagues_to_process:
        df_league = await process_single_league_complete(league_key, seasons)

        if df_league is not None:
            league_dataframes[league_key] = df_league
            print(f"✅ {LEAGUES_CONFIG[league_key]['name']}: {len(df_league)} matches stored")
        else:
            print(f"❌ {LEAGUES_CONFIG[league_key]['name']}: Failed to process")

    return league_dataframes


def combine_all_league_dataframes(league_dataframes):
    print(f"\n🔗 COMBINING ALL LEAGUE DATAFRAMES")
    print("="*50)

    if not league_dataframes:
        raise ValueError("No league dataframes to combine!")

    combined_frames = []
    for league_key, df in league_dataframes.items():
        league_name = LEAGUES_CONFIG[league_key]['name']
        print(f"📊 {league_name}: {len(df)} matches")
        combined_frames.append(df)

    df_master = pd.concat(combined_frames, ignore_index=True)
    df_master = df_master.sort_values(['league_code', 'date']).reset_index(drop=True)

    print(f"\n✅ MASTER DATASET CREATED")
    print(f"   Total matches: {len(df_master):,}")
    print(f"   Leagues: {df_master['league_code'].nunique()}")
    print(f"   Date range: {df_master['date'].min()} to {df_master['date'].max()}")
    print(f"   Seasons: {sorted(df_master['season'].unique())}")

    return df_master


def analyze_master_dataset(df_master):
    print(f"\n📊 MASTER DATASET ANALYSIS")
    print("="*60)

    print(f"📈 Dataset Overview:")
    print(f"   Total matches: {len(df_master):,}")
    print(f"   Total columns: {len(df_master.columns)}")
    print(f"   Memory usage: {df_master.memory_usage(deep=True).sum() / 1024**2:.1f} MB")

    print(f"\n🏆 League Coverage:")
    for league in df_master['league_code'].unique():
        league_data = df_master[df_master['league_code'] == league]
        league_name = league_data['league_name'].iloc[0]
        seasons = sorted(league_data['season'].unique())
        print(f"   {league_name:15s}: {len(league_data):,} matches, seasons {seasons}")

    print(f"\n⚽ Result Distribution (ft_result, derived from Understat goals):")
    print(df_master['ft_result'].value_counts())

    print(f"\n🔍 Data Quality Check:")
    missing_data = df_master.isnull().sum()
    high_missing = missing_data[missing_data > len(df_master) * 0.1]

    if len(high_missing) > 0:
        print(f"   Columns with >10% missing data:")
        for col, missing_count in high_missing.items():
            pct = (missing_count / len(df_master)) * 100
            print(f"     {col}: {missing_count:,} missing ({pct:.1f}%)")
    else:
        print("   ✅ All columns have <10% missing data")

    return df_master


# MAIN EXECUTION FUNCTION
async def create_understat_master_dataset(leagues_to_process=None, seasons=None):
    if leagues_to_process is None:
        leagues_to_process = ['epl', 'la_liga', 'bundesliga', 'serie_a', 'ligue_1']

    if seasons is None:
        seasons = [2020, 2021, 2022, 2023, 2024]

    print("🚀 CREATING UNDERSTAT MASTER DATASET")
    print("="*80)
    print(f"Leagues: {[LEAGUES_CONFIG[l]['name'] for l in leagues_to_process]}")
    print(f"Seasons: {seasons}")

    league_dataframes = await process_all_leagues_understat(leagues_to_process, seasons)
    df_master = combine_all_league_dataframes(league_dataframes)
    df_master = analyze_master_dataset(df_master)

    output_filename = f'understat_master_dataset_{len(leagues_to_process)}leagues.csv'
    df_master.to_csv(output_filename, index=False)
    print(f"\n💾 Master dataset saved to: {output_filename}")

    return df_master
