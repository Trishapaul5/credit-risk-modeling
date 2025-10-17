"""
Model Training with Imbalanced Learning Techniques
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, matthews_corrcoef,
    confusion_matrix
)
from imblearn.over_sampling import SMOTE
import joblib
import logging
import config
from pathlib import Path

logging.basicConfig(level=config.LOG_LEVEL)
logger = logging.getLogger(__name__)

class CreditRiskModelTrainer:
    """Train and evaluate credit risk models"""
    
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        
    def apply_resampling(self, X_train, y_train, strategy='smote'):
        """Apply resampling strategy to handle imbalanced data"""
        if strategy is None or strategy.lower() == 'none':
            logger.info("No resampling applied")
            return X_train, y_train
        
        logger.info(f"Applying {strategy} resampling...")
        logger.info(f"Before resampling - Class distribution: {np.bincount(y_train)}")
        
        if strategy == 'smote':
            resampler = SMOTE(random_state=config.RANDOM_STATE, n_jobs=-1)
        else:
            raise ValueError(f"Unknown resampling strategy: {strategy}")
        
        X_resampled, y_resampled = resampler.fit_resample(X_train, y_train)
        
        logger.info(f"After resampling - Class distribution: {np.bincount(y_resampled)}")
        return X_resampled, y_resampled
    
    def train_logistic_regression(self, X_train, y_train, **kwargs):
        logger.info("Training Logistic Regression...")
        model = LogisticRegression(
            random_state=config.RANDOM_STATE,
            max_iter=1000,
            class_weight='balanced',
            C=1.0,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        return model
    
    def train_random_forest(self, X_train, y_train, **kwargs):
        logger.info("Training Random Forest...")
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            class_weight='balanced',
            random_state=config.RANDOM_STATE,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        return model

    def train_xgboost(self, X_train, y_train, X_val, y_val, **kwargs):
        logger.info("Training XGBoost...")
        scale_pos_weight = (y_train == 0).sum() / ((y_train == 1).sum() + 1e-6)
        model = xgb.XGBClassifier(
            n_estimators=1000,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            random_state=config.RANDOM_STATE,
            eval_metric='auc',
            n_jobs=-1
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[xgb.callback.EarlyStopping(rounds=50, save_best=True)],
            verbose=False
        )
        return model

    def train_lightgbm(self, X_train, y_train, X_val, y_val, **kwargs):
        logger.info("Training LightGBM...")
        model = lgb.LGBMClassifier(
            n_estimators=1000,
            learning_rate=0.05,
            is_unbalance=True,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
            verbose=-1
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric='auc',
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
        )
        return model

    def evaluate_model(self, model, X, y, dataset_name='Test'):
        y_pred = model.predict(X)
        y_pred_proba = model.predict_proba(X)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, zero_division=0),
            'recall': recall_score(y, y_pred, zero_division=0),
            'f1': f1_score(y, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y, y_pred_proba),
            'avg_precision': average_precision_score(y, y_pred_proba),
            'mcc': matthews_corrcoef(y, y_pred)
        }
        
        cm = confusion_matrix(y, y_pred)
        logger.info(f"\n{dataset_name} Set Metrics:")
        for key, value in metrics.items():
            logger.info(f"{key.capitalize()}: {value:.4f}")
        logger.info(f"\nConfusion Matrix:\n{cm}")
        
        return metrics, cm, y_pred_proba
    
    def calculate_business_metrics(self, y_true, y_pred, y_pred_proba):
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        total_profit = (tn * config.PROFIT_PER_LOAN) - (fp * 0) # No profit/loss on rejected good loans
        total_cost = (fn * config.DEFAULT_COST) + (tp * 0) # No cost for correctly predicted defaults
        net_profit = total_profit - total_cost
        
        business_metrics = {
            'net_profit': net_profit,
            'expected_loss': (y_pred_proba * config.DEFAULT_COST).sum(),
            'roi': (net_profit / (total_cost + 1e-6)) * 100
        }
        logger.info("\nBusiness Metrics:")
        for key, value in business_metrics.items():
             logger.info(f"{key.capitalize()}: ${value:,.2f}" if key != 'roi' else f"ROI: {value:.2f}%")
        return business_metrics

    def train_all_models(self, X_train, y_train, X_val, y_val, resampling_strategy='none', tune_hyperparams=False):
        X_train_res, y_train_res = self.apply_resampling(X_train, y_train, resampling_strategy)
        
        models_to_train = {
            'logistic_regression': self.train_logistic_regression,
            'random_forest': self.train_random_forest,
            'xgboost': self.train_xgboost,
            'lightgbm': self.train_lightgbm
        }
        
        for name, func in models_to_train.items():
            try:
                model = func(X_train=X_train_res, y_train=y_train_res, X_val=X_val, y_val=y_val)
                key = f"{name}_{resampling_strategy}"
                self.models[key] = model
                metrics, cm, _ = self.evaluate_model(model, X_val, y_val, 'Validation')
                self.results[key] = {'model': model, 'metrics': metrics, 'cm': cm}
            except Exception as e:
                logger.error(f"Error training {name}: {e}")
        
        return self.models, self.results

    def save_model(self, model, filename):
        """Save trained model, ensuring the filename is correct."""
        # Corrected: Use Path objects to handle file paths cleanly
        filepath = Path(config.MODEL_DIR) / filename
        joblib.dump(model, filepath)
        logger.info(f"Model saved to {filepath}")

