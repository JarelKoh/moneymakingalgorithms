import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, accuracy_score, classification_report

RESULT_LABELS = ['H', 'D', 'A']
LABEL_TO_IDX = {label: i for i, label in enumerate(RESULT_LABELS)}

# Identifiers, in-match-derived stats (which would leak the outcome we're
# trying to predict), and the target itself -- everything else (rolling xG,
# league position, weighted form/xGD) is a feature.
LEAKAGE_AND_ID_COLS = [
    'match_id', 'date', 'is_result',
    'home_team_id', 'home_team', 'home_short',
    'away_team_id', 'away_team', 'away_short',
    'home_goals', 'away_goals', 'home_xg', 'away_xg',
    'total_goals', 'total_xg', 'goal_difference',
    'forecast_home_win', 'forecast_draw', 'forecast_away_win',
    'season', 'league_code', 'league_name',
    'ft_result',
]


def get_feature_cols(df, exclude=LEAKAGE_AND_ID_COLS):
    return [c for c in df.columns if c not in exclude]


class MatchOutcomePredictor:
    def __init__(self, df, feature_cols):
        self.df = df.copy()
        self.feature_cols = feature_cols
        self.results = {}

    def prepare_data(self):
        X = self.df[self.feature_cols].fillna(self.df[self.feature_cols].median())
        y = self.df['ft_result'].map(LABEL_TO_IDX).values
        return X, y

    def train_logistic(self, X_train, y_train):
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_train)
        model = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=1000, C=1.0)
        model.fit(X_scaled, y_train)
        return model, scaler

    def evaluate(self, model_name, y_true, proba):
        pred = proba.argmax(axis=1)
        acc = accuracy_score(y_true, pred)
        ll = log_loss(y_true, proba, labels=[0, 1, 2])
        print(f"\n📊 {model_name}")
        print(f"   Accuracy: {acc:.3f}  |  Log loss: {ll:.3f}")
        print(classification_report(y_true, pred, target_names=RESULT_LABELS, zero_division=0))
        return {'model_name': model_name, 'accuracy': acc, 'log_loss': ll}

    def train_and_evaluate(self, X_train, X_test, y_train, y_test):
        results = {}
        log_model, scaler = self.train_logistic(X_train, y_train)
        proba_log = log_model.predict_proba(scaler.transform(X_test))
        results['logistic'] = self.evaluate("Multinomial Logistic Regression", y_test, proba_log)
        self.results = results
        return results

    def single_year_validation(self, test_year, train_years):
        X, y = self.prepare_data()
        dates = pd.to_datetime(self.df['date'])

        test_mask = dates.dt.year == test_year
        train_mask = (dates.dt.year >= test_year - train_years) & (dates.dt.year < test_year)

        if train_mask.sum() == 0 or test_mask.sum() == 0:
            print(f"❌ Insufficient data for train={test_year-train_years}-{test_year-1}, test={test_year}")
            return None

        print(f"📅 Train: {test_year-train_years}-{test_year-1} ({train_mask.sum()} matches)")
        print(f"📅 Test: {test_year} ({test_mask.sum()} matches)")

        return self.train_and_evaluate(X[train_mask], X[test_mask], y[train_mask], y[test_mask])


def run_lr_analysis(df, feature_cols, test_year=2024, train_years=4):
    predictor = MatchOutcomePredictor(df, feature_cols)

    print(f"🎯 MATCH OUTCOME PREDICTION")
    print(f"📋 Features: {len(feature_cols)}  |  Target: ft_result (H/D/A)")
    print("=" * 60)

    return predictor.single_year_validation(test_year, train_years)
