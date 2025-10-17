"""
Data loading and preprocessing for Credit Risk Modeling (Updated)
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import logging
import config
import joblib
from pathlib import Path

logging.basicConfig(level=config.LOG_LEVEL)
logger = logging.getLogger(__name__)

class CreditDataLoader:
    """
    Handles data loading, splitting, and final numeric scaling.
    NOTE: This class assumes categorical encoding is handled upstream
    by the CreditFeatureEngineer.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.numeric_features = []
        self.impute_values = {}

    def load_data(self, use_real_data=False, sample_frac=1.0):
        """Load data, either from a real source or by generating synthetic data"""
        if use_real_data:
            logger.info("Loading credit card dataset...")
            try:
                df = pd.read_csv(config.DATASET_URL)
                if sample_frac < 1.0:
                    df = df.sample(frac=sample_frac, random_state=config.RANDOM_STATE)
                df.rename(columns={'Class': 'loan_status'}, inplace=True)
            except Exception as e:
                logger.error(f"Error loading real dataset: {e}. Falling back to synthetic data.")
                df = self._generate_synthetic_data(n_samples=int(100000 * sample_frac))
        else:
            df = self._generate_synthetic_data(n_samples=int(100000 * sample_frac))

        logger.info(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        logger.info(f"Default rate: {df['loan_status'].mean():.2%}")
        return df

    def _generate_synthetic_data(self, n_samples=100000):
        """Generate synthetic loan data for demonstration"""
        logger.info(f"Generating synthetic loan dataset with {n_samples} samples...")
        np.random.seed(config.RANDOM_STATE)
        data = {
            'loan_amnt': np.random.normal(15000, 8000, n_samples).clip(1000, 40000),
            'funded_amnt': np.random.normal(14500, 7800, n_samples).clip(1000, 40000),
            'int_rate': np.random.normal(12, 5, n_samples).clip(5, 30),
            'installment': np.random.normal(450, 250, n_samples).clip(50, 1500),
            'annual_inc': np.random.lognormal(10.5, 0.8, n_samples).clip(10000, 500000),
            'dti': np.random.normal(18, 8, n_samples).clip(0, 45),
            'open_acc': np.random.poisson(10, n_samples).clip(0, 40),
            'pub_rec': np.random.poisson(0.2, n_samples).clip(0, 10),
            'revol_bal': np.random.normal(15000, 12000, n_samples).clip(0, 100000),
            'revol_util': np.random.normal(55, 25, n_samples).clip(0, 100),
            'total_acc': np.random.poisson(20, n_samples).clip(2, 80),
            'mort_acc': np.random.poisson(1.5, n_samples).clip(0, 15),
            'pub_rec_bankruptcies': np.random.binomial(1, 0.05, n_samples),
            'credit_score': np.random.normal(680, 75, n_samples).clip(300, 850),
            'emp_length': np.random.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], n_samples),
            'term': np.random.choice([36, 60], n_samples, p=[0.7, 0.3]),
            'grade': np.random.choice(['A', 'B', 'C', 'D', 'E', 'F', 'G'], n_samples, p=[0.15, 0.25, 0.25, 0.20, 0.10, 0.04, 0.01]),
            'home_ownership': np.random.choice(['RENT', 'MORTGAGE', 'OWN'], n_samples, p=[0.45, 0.45, 0.10]),
            'verification_status': np.random.choice(['Verified', 'Source Verified', 'Not Verified'], n_samples, p=[0.3, 0.35, 0.35]),
            'purpose': np.random.choice(['debt_consolidation', 'credit_card', 'home_improvement', 'other', 'major_purchase', 'small_business'], n_samples, p=[0.35, 0.25, 0.15, 0.15, 0.05, 0.05])
        }
        df = pd.DataFrame(data)
        default_prob = ((df['dti'] > 25) * 0.15 + (df['pub_rec'] > 0) * 0.20 + (df['pub_rec_bankruptcies'] == 1) * 0.25 + (df['credit_score'] < 600) * 0.30 + (df['revol_util'] > 80) * 0.15 + (df['grade'].isin(['E', 'F', 'G'])) * 0.20 + (df['annual_inc'] < 30000) * 0.10 + np.random.normal(0, 0.05, n_samples)).clip(0, 1)
        df['loan_status'] = (np.random.random(n_samples) < default_prob).astype(int)
        return df

    def split_data(self, df, target_col='loan_status'):
        """Split data into train, validation, and test sets"""
        logger.info("Splitting data into train/val/test sets...")
        X = df.drop(columns=[target_col])
        y = df[target_col]
        X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y)
        val_size_adjusted = config.VALIDATION_SIZE / (1 - config.TEST_SIZE)
        X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_size_adjusted, random_state=config.RANDOM_STATE, stratify=y_temp)
        logger.info(f"Train set: {X_train.shape[0]} samples, Val set: {X_val.shape[0]}, Test set: {X_test.shape[0]}")
        return X_train, X_val, X_test, y_train, y_val, y_test

    def fit(self, X_train):
        """Fit the scaler on the engineered, numeric training data"""
        logger.info("Fitting data loader (scaler) on training data...")
        df = X_train.copy()

        # Identify all features as numeric (post-engineering)
        self.numeric_features = df.columns.tolist()

        # Learn imputation values (median) from training data
        self.impute_values = df.median()

        # Fit scaler
        self.scaler.fit(df)

    def transform(self, df):
        """Impute and scale numeric features"""
        df = df.copy()

        # Impute using stored values
        df.fillna(self.impute_values, inplace=True)

        # Scale features
        df_scaled = pd.DataFrame(self.scaler.transform(df), index=df.index, columns=self.numeric_features)

        return df_scaled

    def save(self, filepath):
        """Save the fitted data loader object"""
        joblib.dump(self, filepath)
        logger.info(f"Data loader saved to {filepath}")

    @staticmethod
    def load(filepath):
        """Load a saved data loader object"""
        loader = joblib.load(filepath)
        logger.info(f"Data loader loaded from {filepath}")
        return loader
