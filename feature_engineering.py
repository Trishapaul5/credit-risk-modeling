"""
Advanced Feature Engineering for Credit Risk Modeling (Updated)
"""
import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_classif
import logging
import config
import joblib

logging.basicConfig(level=config.LOG_LEVEL)
logger = logging.getLogger(__name__)


class CreditFeatureEngineer:
    """Create domain-specific features for credit risk assessment"""

    def __init__(self):
        self.financial_health_stats = {}
        self.selected_features = []
        self.categorical_maps = {}
        self.original_features = []

    def _encode_categoricals(self, df):
        """
        Internal method to encode categorical features to numeric codes
        to enable feature engineering and selection.
        """
        df = df.copy()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns

        for col in categorical_cols:
            if col in self.categorical_maps:
                # Apply existing mapping
                mapping = self.categorical_maps[col]
                df[col] = df[col].map(mapping).fillna(-1) # -1 for unseen categories
            else:
                # Create and store new mapping
                codes, uniques = pd.factorize(df[col])
                df[col] = codes
                self.categorical_maps[col] = {label: i for i, label in enumerate(uniques)}
        return df

    def fit(self, X_train, y_train, n_features=50, selection_method='mutual_info'):
        """Learn transformations and select features based on training data"""
        logger.info("Fitting feature engineer on training data...")
        self.original_features = X_train.columns.tolist()

        # 1. Encode categoricals to allow numeric feature engineering
        X_train_encoded = self._encode_categoricals(X_train)

        # 2. Engineer features from the now fully numeric data
        X_train_eng = self._engineer_all_features(X_train_encoded)

        # 3. Learn normalization stats for financial_health_score
        financial_cols = ['annual_inc', 'dti', 'revol_util']
        existing_fin_cols = [col for col in financial_cols if col in X_train_eng.columns]
        if existing_fin_cols:
            self.financial_health_stats['mean'] = X_train_eng[existing_fin_cols].mean()
            self.financial_health_stats['std'] = X_train_eng[existing_fin_cols].std()

        # 4. Feature selection
        if n_features and y_train is not None:
            self.select_top_features(X_train_eng, y_train, n_features, selection_method)
        else:
            self.selected_features = X_train_eng.columns.tolist()

    def transform(self, df):
        """Apply all feature engineering steps to a dataframe"""
        # Ensure df has all original columns, even if some are missing in new data
        for col in self.original_features:
            if col not in df.columns:
                df[col] = np.nan # Or a suitable default

        df_encoded = self._encode_categoricals(df[self.original_features])
        df_eng = self._engineer_all_features(df_encoded)

        # Apply feature selection
        if self.selected_features:
            for col in self.selected_features:
                if col not in df_eng:
                    df_eng[col] = 0
            return df_eng[self.selected_features]
        return df_eng

    def _engineer_all_features(self, df):
        """Internal method to apply all feature creation steps on numeric data"""
        df = self.create_financial_ratios(df)
        df = self.create_risk_indicators(df)
        df = self.create_interaction_features(df)
        df = self.create_aggregated_features(df)
        df = self.create_binned_features(df)
        return df.replace([np.inf, -np.inf], 0).fillna(0)

    # All `create_*` methods are now guaranteed to receive numeric data
    def create_financial_ratios(self, df):
        df = df.copy()
        if 'revol_bal' in df.columns and 'revol_util' in df.columns:
            df['credit_limit'] = df.apply(lambda x: x['revol_bal'] / (x['revol_util'] / 100 + 1e-6), axis=1)
        if 'loan_amnt' in df.columns and 'annual_inc' in df.columns:
            df['loan_to_income'] = df['loan_amnt'] / (df['annual_inc'] + 1)
        return df

    def create_risk_indicators(self, df):
        df = df.copy()
        if 'pub_rec' in df.columns: df['has_derogatory'] = (df['pub_rec'] > 0).astype(int)
        if 'credit_score' in df.columns: df['credit_tier'] = pd.cut(df['credit_score'], bins=[0, 600, 650, 700, 750, 850], labels=False, include_lowest=True)
        return df

    def create_interaction_features(self, df):
        df = df.copy()
        if 'credit_score' in df.columns and 'loan_amnt' in df.columns: df['credit_score_x_loan'] = df['credit_score'] * df['loan_amnt']
        return df

    def create_binned_features(self, df):
        df = df.copy()
        if 'annual_inc' in df.columns: df['income_bin'] = pd.cut(df['annual_inc'], bins=5, labels=False)
        return df

    def create_aggregated_features(self, df):
        df = df.copy()
        financial_cols = ['annual_inc', 'dti', 'revol_util']
        existing_fin_cols = [col for col in financial_cols if col in df.columns]

        if not existing_fin_cols: return df

        if not self.financial_health_stats: # If fit was not called
            mean_vals = df[existing_fin_cols].mean()
            std_vals = df[existing_fin_cols].std()
        else:
            mean_vals = self.financial_health_stats['mean']
            std_vals = self.financial_health_stats['std']

        df_norm = (df[existing_fin_cols] - mean_vals) / (std_vals + 1e-6)
        df['financial_health_score'] = df_norm.mean(axis=1)
        return df

    def select_top_features(self, X, y, n_features, method):
        logger.info(f"Selecting top {n_features} features using {method}...")
        scores = mutual_info_classif(X, y, random_state=config.RANDOM_STATE)
        feature_scores = pd.Series(scores, index=X.columns).sort_values(ascending=False)
        self.selected_features = feature_scores.head(n_features).index.tolist()
        logger.info(f"Selected {len(self.selected_features)} features. Top 10: {self.selected_features[:10]}")

    def save(self, filepath):
        joblib.dump(self, filepath)
        logger.info(f"Feature engineer saved to {filepath}")

    @staticmethod
    def load(filepath):
        return joblib.load(filepath)
