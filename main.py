"""
Main Execution Script for Credit Risk Modeling Project

This script orchestrates the complete ML pipeline:
1. Data Loading & Preprocessing
2. Feature Engineering
3. Model Training with Multiple Algorithms
4. Model Evaluation & Comparison
5. Model Interpretation
6. Business Impact Analysis
"""
import numpy as np
import pandas as pd
import logging
from pathlib import Path
import time
import config

# Import updated custom modules
from data_loader import CreditDataLoader
from feature_engineering import CreditFeatureEngineer
from model_trainer import CreditRiskModelTrainer
from model_interpreter import ModelInterpreter

# Setup logging
logging.basicConfig(
    level=config.LOG_LEVEL,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.LOG_FILE, mode='w'), # Overwrite log file each run
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class CreditRiskPipeline:
    """Complete ML pipeline for credit risk modeling"""

    def __init__(self, use_real_data=False, sample_frac=1.0):
        self.use_real_data = use_real_data
        self.sample_frac = sample_frac
        self.results = {}

    def run_pipeline(self,
                     resampling_strategies=['none', 'smote'],
                     tune_hyperparams=False,
                     generate_reports=True):
        """
        Run complete ML pipeline

        Args:
            resampling_strategies: List of resampling strategies to try
            tune_hyperparams: Whether to perform hyperparameter tuning
            generate_reports: Whether to generate interpretation reports
        """
        start_time = time.time()
        logger.info("="*80 + "\nCREDIT RISK MODELING - ML PIPELINE STARTED\n" + "="*80)

        # Step 1: Load and Split Data (Prevents data leakage)
        logger.info("\n[STEP 1/6] Loading and Splitting Data...")
        loader = CreditDataLoader()
        df = loader.load_data(use_real_data=self.use_real_data, sample_frac=self.sample_frac)
        # Keep original data for feature engineering
        X_train_orig, X_val_orig, X_test_orig, y_train, y_val, y_test = loader.split_data(df)

        self.results['data_shapes'] = {
            'train': X_train_orig.shape, 'val': X_val_orig.shape, 'test': X_test_orig.shape
        }

        # Step 2: Fit Preprocessors and Engineer Features
        logger.info("\n[STEP 2/6] Fitting Preprocessors and Engineering Features...")
        
        # Fit feature engineer ONLY on training data
        feature_engineer = CreditFeatureEngineer()
        feature_engineer.fit(X_train_orig, y_train, n_features=50)
        
        # Transform all datasets using the fitted feature engineer
        X_train_eng = feature_engineer.transform(X_train_orig)
        X_val_eng = feature_engineer.transform(X_val_orig)
        X_test_eng = feature_engineer.transform(X_test_orig)
        
        # Fit data loader (scaler/encoder) ONLY on engineered training data
        loader.fit(X_train_eng)
        
        # Transform all engineered datasets
        X_train_final = loader.transform(X_train_eng)
        X_val_final = loader.transform(X_val_eng)
        X_test_final = loader.transform(X_test_eng)

        self.results['n_features'] = {
            'original': X_train_orig.shape[1],
            'engineered': X_train_final.shape[1]
        }
        self.results['selected_features'] = feature_engineer.selected_features

        # Step 3: Train Models
        logger.info("\n[STEP 3/6] Training Models...")
        all_models = {}
        all_results = {}
        for strategy in resampling_strategies:
            logger.info(f"\n-- Trying resampling strategy: {strategy} --")
            trainer = CreditRiskModelTrainer()
            models, results = trainer.train_all_models(
                X_train_final, y_train, X_val_final, y_val,
                resampling_strategy=strategy,
                tune_hyperparams=tune_hyperparams
            )
            all_models.update(models)
            all_results.update(results)

        # Step 4: Select Best Model
        logger.info("\n[STEP 4/6] Selecting Best Model...")
        best_model_key = max(all_results, key=lambda k: all_results[k]['metrics']['roc_auc'])
        best_model = all_results[best_model_key]['model']
        best_score = all_results[best_model_key]['metrics']['roc_auc']
        logger.info(f"Best Model: {best_model_key} with ROC-AUC: {best_score:.4f}")

        # Step 5: Final Evaluation & Saving Artifacts
        logger.info("\n[STEP 5/6] Final Evaluation and Saving Artifacts...")
        trainer = CreditRiskModelTrainer() # New instance for clarity
        test_metrics, test_cm, y_test_proba = trainer.evaluate_model(
            best_model, X_test_final, y_test, dataset_name='Test'
        )
        y_test_pred = best_model.predict(X_test_final)
        business_metrics = trainer.calculate_business_metrics(y_test, y_test_pred, y_test_proba)

        self.results.update({
            'best_model_name': best_model_key, 'best_model': best_model,
            'test_metrics': test_metrics, 'test_confusion_matrix': test_cm,
            'business_metrics': business_metrics
        })

        logger.info("\nSaving all production artifacts...")
        trainer.save_model(best_model, "best_credit_risk_model.pkl")
        loader.save(Path(config.MODEL_DIR) / "data_loader.pkl")
        feature_engineer.save(Path(config.MODEL_DIR) / "feature_engineer.pkl")

        # Step 6: Interpretation Reports
        if generate_reports:
            logger.info("\n[STEP 6/6] Generating Interpretation Reports...")
            interpreter = ModelInterpreter(best_model, X_train_final)
            optimal_threshold = interpreter.generate_interpretation_report(
                X_test_final, y_test, y_test_proba
            )
            self.results['optimal_threshold'] = optimal_threshold

        # Final Reporting
        self._generate_comparison_report(all_results)
        self._generate_final_summary(time.time() - start_time)
        logger.info("\n" + "="*80 + "\nCREDIT RISK MODELING - PIPELINE COMPLETED SUCCESSFULLY\n" + "="*80)
        return self.results

    def _generate_comparison_report(self, all_results):
        # (This function remains the same)
        logger.info("\n" + "="*80 + "\nMODEL COMPARISON REPORT\n" + "="*80)
        comparison_data = []
        for model_key, result in all_results.items():
            metrics = result['metrics']
            row = {'Model': model_key}
            row.update({m.capitalize(): f"{v:.4f}" for m, v in metrics.items()})
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data).sort_values('Roc_auc', ascending=False)
        logger.info("\n" + comparison_df.to_string(index=False))
        comparison_df.to_csv(Path(config.RESULTS_DIR) / 'model_comparison.csv', index=False)
        logger.info(f"\nComparison report saved to {config.RESULTS_DIR}/model_comparison.csv")

    def _generate_final_summary(self, execution_time):
        # (This function remains the same, but simplified for brevity)
        logger.info("\n" + "="*80 + "\nFINAL SUMMARY REPORT\n" + "="*80)
        logger.info(f"Execution Time: {execution_time:.2f} seconds")
        logger.info(f"Best Model: {self.results['best_model_name']}")
        logger.info("\nTest Set Performance:")
        for metric, value in self.results['test_metrics'].items():
            logger.info(f"  - {metric.upper()}: {value:.4f}")
        logger.info("\nBusiness Impact (on test set):")
        bm = self.results['business_metrics']
        logger.info(f"  - Net Profit: ${bm['net_profit']:,.2f}")
        logger.info(f"  - ROI: {bm['roi']:.2f}%")

def main():
    """Main execution function"""
    # --- Configuration ---
    USE_REAL_DATA = False
    SAMPLE_FRAC = 0.3
    RESAMPLING_STRATEGIES = ['none', 'smote']
    TUNE_HYPERPARAMS = False
    GENERATE_REPORTS = True
    
    pipeline = CreditRiskPipeline(use_real_data=USE_REAL_DATA, sample_frac=SAMPLE_FRAC)
    results = pipeline.run_pipeline(
        resampling_strategies=RESAMPLING_STRATEGIES,
        tune_hyperparams=TUNE_HYPERPARAMS,
        generate_reports=GENERATE_REPORTS
    )

    print("\n" + "="*80)
    print("PIPELINE EXECUTION COMPLETE!")
    print(f"Best Model: {results['best_model_name']}")
    print(f"Test ROC-AUC: {results['test_metrics']['roc_auc']:.4f}")
    print(f"Projected Net Profit (on test set): ${results['business_metrics']['net_profit']:,.2f}")
    print(f"Find all outputs in the '{config.RESULTS_DIR}' and '{config.MODEL_DIR}' directories.")
    print("="*80)

if __name__ == "__main__":
    main()
