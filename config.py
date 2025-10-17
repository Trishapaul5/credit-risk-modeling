"""
Configuration file for Credit Risk Modeling Project
"""

import os

# Project Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
PLOTS_DIR = os.path.join(RESULTS_DIR, 'plots')

# Create directories if they don't exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODEL_DIR, RESULTS_DIR, PLOTS_DIR]:
    os.makedirs(directory, exist_ok=True)

# Dataset Configuration
DATASET_URL = 'https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv'
# Alternative: Lending Club dataset
# LENDING_CLUB_URL = 'https://www.kaggle.com/datasets/wordsforthewise/lending-club'

# Feature Engineering
NUMERIC_FEATURES = [
    'loan_amnt', 'funded_amnt', 'int_rate', 'installment',
    'annual_inc', 'dti', 'open_acc', 'pub_rec', 'revol_bal',
    'revol_util', 'total_acc', 'mort_acc', 'pub_rec_bankruptcies'
]

CATEGORICAL_FEATURES = [
    'term', 'grade', 'sub_grade', 'emp_length', 'home_ownership',
    'verification_status', 'purpose', 'addr_state', 'initial_list_status',
    'application_type'
]

# Business Metrics
DEFAULT_COST = 500  # Loss per default
PROFIT_PER_LOAN = 50  # Profit per successful loan
INTEREST_RATE_AVG = 0.12  # 12% average interest

# Model Configuration
RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.15

# Resampling strategies to compare
RESAMPLING_STRATEGIES = {
    'none': None,
    'smote': 'SMOTE',
    'adasyn': 'ADASYN',
    'borderline_smote': 'BorderlineSMOTE',
    'smoteenn': 'SMOTEENN'
}

# Model hyperparameters
MODELS_CONFIG = {
    'logistic_regression': {
        'C': [0.001, 0.01, 0.1, 1, 10],
        'penalty': ['l1', 'l2'],
        'solver': ['liblinear', 'saga'],
        'max_iter': [1000]
    },
    'random_forest': {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'class_weight': ['balanced', 'balanced_subsample']
    },
    'xgboost': {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 5, 7, 9],
        'learning_rate': [0.01, 0.05, 0.1],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0],
        'scale_pos_weight': [1, 5, 10]
    },
    'lightgbm': {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.05, 0.1],
        'num_leaves': [31, 50, 70],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0],
        'is_unbalance': [True]
    }
}

# Risk Grade Thresholds
RISK_GRADES = {
    'A': {'threshold': 0.05, 'label': 'Low Risk', 'action': 'Approve'},
    'B': {'threshold': 0.15, 'label': 'Medium Risk', 'action': 'Manual Review'},
    'C': {'threshold': 0.30, 'label': 'High Risk', 'action': 'Additional Collateral'},
    'D': {'threshold': 1.00, 'label': 'Very High Risk', 'action': 'Reject'}
}

# Evaluation Metrics
METRICS = [
    'accuracy', 'precision', 'recall', 'f1', 'roc_auc',
    'average_precision', 'matthews_corrcoef'
]

# Cross-validation
CV_FOLDS = 5
STRATIFIED_CV = True

# Logging
LOG_LEVEL = 'INFO'
LOG_FILE = os.path.join(RESULTS_DIR, 'credit_risk_model.log')