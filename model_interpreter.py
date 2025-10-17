"""
Model Interpretation and Visualization
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
import logging
import config
from pathlib import Path

logging.basicConfig(level=config.LOG_LEVEL)
logger = logging.getLogger(__name__)

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)


class ModelInterpreter:
    """Interpret and visualize model predictions"""
    
    def __init__(self, model, X_train=None):
        self.model = model
        self.X_train = X_train
        self.explainer = None
        
    def create_shap_explainer(self):
        """Create SHAP explainer for model interpretation"""
        logger.info("Creating SHAP explainer...")
        
        try:
            # For tree-based models
            if hasattr(self.model, 'get_booster'):  # XGBoost
                self.explainer = shap.TreeExplainer(self.model)
            elif hasattr(self.model, 'estimators_'):  # Random Forest
                self.explainer = shap.TreeExplainer(self.model)
            else:  # Linear models
                if self.X_train is not None:
                    # Sample for efficiency
                    sample_size = min(100, len(self.X_train))
                    background = self.X_train.sample(n=sample_size, random_state=config.RANDOM_STATE)
                    self.explainer = shap.KernelExplainer(self.model.predict_proba, background)
                else:
                    logger.warning("X_train not provided, SHAP explainer creation skipped")
                    return None
            
            logger.info("SHAP explainer created successfully")
            return self.explainer
            
        except Exception as e:
            logger.error(f"Error creating SHAP explainer: {e}")
            return None
    
    def plot_feature_importance(self, X, feature_names=None, top_n=20, save_path=None):
        """Plot feature importance"""
        logger.info("Plotting feature importance...")
        
        if feature_names is None:
            feature_names = X.columns if hasattr(X, 'columns') else [f'Feature_{i}' for i in range(X.shape[1])]
        
        # Get feature importance
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            importances = np.abs(self.model.coef_[0])
        else:
            logger.warning("Model doesn't have feature_importances_ or coef_ attribute")
            return
        
        # Create dataframe
        feature_imp = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False).head(top_n)
        
        # Plot
        plt.figure(figsize=(10, 8))
        sns.barplot(data=feature_imp, y='feature', x='importance', palette='viridis')
        plt.title(f'Top {top_n} Feature Importances', fontsize=16, fontweight='bold')
        plt.xlabel('Importance Score', fontsize=12)
        plt.ylabel('Features', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Feature importance plot saved to {save_path}")
        
        plt.show()
        
        return feature_imp
    
    def plot_shap_summary(self, X, save_path=None, plot_type='dot'):
        """Plot SHAP summary"""
        logger.info("Creating SHAP summary plot...")
        
        if self.explainer is None:
            self.create_shap_explainer()
        
        if self.explainer is None:
            logger.warning("SHAP explainer not available")
            return
        
        try:
            # Calculate SHAP values
            shap_values = self.explainer.shap_values(X)
            
            # For binary classification, get positive class SHAP values
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            
            # Plot
            plt.figure(figsize=(10, 8))
            shap.summary_plot(shap_values, X, plot_type=plot_type, show=False)
            plt.title('SHAP Summary Plot', fontsize=16, fontweight='bold', pad=20)
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"SHAP summary plot saved to {save_path}")
            
            plt.show()
            
            return shap_values
            
        except Exception as e:
            logger.error(f"Error creating SHAP summary plot: {e}")
            return None
    
    def plot_shap_waterfall(self, X, instance_idx=0, save_path=None):
        """Plot SHAP waterfall for a single prediction"""
        logger.info(f"Creating SHAP waterfall plot for instance {instance_idx}...")
        
        if self.explainer is None:
            self.create_shap_explainer()
        
        if self.explainer is None:
            logger.warning("SHAP explainer not available")
            return
        
        try:
            # Calculate SHAP values for single instance
            shap_values = self.explainer.shap_values(X.iloc[[instance_idx]])
            
            # For binary classification
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            
            # Create explanation object
            explanation = shap.Explanation(
                values=shap_values[0],
                base_values=self.explainer.expected_value if not isinstance(self.explainer.expected_value, list) 
                            else self.explainer.expected_value[1],
                data=X.iloc[instance_idx].values,
                feature_names=X.columns.tolist()
            )
            
            # Plot
            plt.figure(figsize=(10, 6))
            shap.plots.waterfall(explanation, show=False)
            plt.title(f'SHAP Waterfall Plot - Instance {instance_idx}', fontsize=16, fontweight='bold')
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"SHAP waterfall plot saved to {save_path}")
            
            plt.show()
            
        except Exception as e:
            logger.error(f"Error creating SHAP waterfall plot: {e}")
    
    def plot_roc_curve(self, y_true, y_pred_proba, save_path=None):
        """Plot ROC curve"""
        logger.info("Plotting ROC curve...")
        
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
        from sklearn.metrics import roc_auc_score
        auc_score = roc_auc_score(y_true, y_pred_proba)
        
        plt.figure(figsize=(10, 8))
        plt.plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {auc_score:.4f})')
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
        plt.fill_between(fpr, tpr, alpha=0.3)
        
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curve - Credit Risk Model', fontsize=16, fontweight='bold')
        plt.legend(loc='lower right', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC curve saved to {save_path}")
        
        plt.show()
        
        return fpr, tpr, thresholds
    
    def plot_precision_recall_curve(self, y_true, y_pred_proba, save_path=None):
        """Plot Precision-Recall curve"""
        logger.info("Plotting Precision-Recall curve...")
        
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
        from sklearn.metrics import average_precision_score
        ap_score = average_precision_score(y_true, y_pred_proba)
        
        plt.figure(figsize=(10, 8))
        plt.plot(recall, precision, linewidth=2, label=f'PR Curve (AP = {ap_score:.4f})')
        plt.fill_between(recall, precision, alpha=0.3)
        
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curve - Credit Risk Model', fontsize=16, fontweight='bold')
        plt.legend(loc='upper right', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Precision-Recall curve saved to {save_path}")
        
        plt.show()
        
        return precision, recall, thresholds
    
    def plot_confusion_matrix(self, y_true, y_pred, save_path=None):
        """Plot confusion matrix"""
        logger.info("Plotting confusion matrix...")
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                   xticklabels=['No Default', 'Default'],
                   yticklabels=['No Default', 'Default'])
        
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        
        # Add percentages
        total = cm.sum()
        for i in range(2):
            for j in range(2):
                percentage = cm[i, j] / total * 100
                plt.text(j+0.5, i+0.7, f'({percentage:.1f}%)', 
                        ha='center', va='center', fontsize=10, color='gray')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")
        
        plt.show()
    
    def plot_threshold_analysis(self, y_true, y_pred_proba, save_path=None):
        """Analyze model performance across different thresholds"""
        logger.info("Performing threshold analysis...")
        
        thresholds = np.linspace(0, 1, 100)
        metrics = {
            'precision': [],
            'recall': [],
            'f1': [],
            'profit': []
        }
        
        for threshold in thresholds:
            y_pred = (y_pred_proba >= threshold).astype(int)
            
            from sklearn.metrics import precision_score, recall_score, f1_score
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            
            # Calculate profit
            cm = confusion_matrix(y_true, y_pred)
            tn, fp, fn, tp = cm.ravel()
            profit = (tn * config.PROFIT_PER_LOAN + 
                     tp * config.PROFIT_PER_LOAN * 0.5 - 
                     fp * config.DEFAULT_COST * 0.3 - 
                     fn * config.DEFAULT_COST)
            
            metrics['precision'].append(precision)
            metrics['recall'].append(recall)
            metrics['f1'].append(f1)
            metrics['profit'].append(profit)
        
        # Plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot 1: Classification Metrics
        ax1.plot(thresholds, metrics['precision'], label='Precision', linewidth=2)
        ax1.plot(thresholds, metrics['recall'], label='Recall', linewidth=2)
        ax1.plot(thresholds, metrics['f1'], label='F1-Score', linewidth=2)
        ax1.set_xlabel('Threshold', fontsize=12)
        ax1.set_ylabel('Score', fontsize=12)
        ax1.set_title('Classification Metrics vs Threshold', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Profit Analysis
        ax2.plot(thresholds, metrics['profit'], linewidth=2, color='green')
        optimal_idx = np.argmax(metrics['profit'])
        optimal_threshold = thresholds[optimal_idx]
        optimal_profit = metrics['profit'][optimal_idx]
        
        ax2.axvline(optimal_threshold, color='red', linestyle='--', 
                   label=f'Optimal Threshold: {optimal_threshold:.3f}')
        ax2.scatter(optimal_threshold, optimal_profit, color='red', s=100, zorder=5)
        ax2.set_xlabel('Threshold', fontsize=12)
        ax2.set_ylabel('Total Profit ($)', fontsize=12)
        ax2.set_title('Profit Analysis vs Threshold', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Threshold analysis saved to {save_path}")
        
        plt.show()
        
        logger.info(f"Optimal threshold: {optimal_threshold:.4f}")
        logger.info(f"Maximum profit: ${optimal_profit:,.2f}")
        
        return optimal_threshold, metrics
    
    def plot_risk_distribution(self, y_pred_proba, y_true, save_path=None):
        """Plot distribution of predicted probabilities by class"""
        logger.info("Plotting risk distribution...")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Histogram
        ax1.hist(y_pred_proba[y_true == 0], bins=50, alpha=0.6, label='No Default', color='green')
        ax1.hist(y_pred_proba[y_true == 1], bins=50, alpha=0.6, label='Default', color='red')
        ax1.set_xlabel('Predicted Default Probability', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title('Distribution of Risk Scores', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # Box plot
        data_to_plot = [y_pred_proba[y_true == 0], y_pred_proba[y_true == 1]]
        ax2.boxplot(data_to_plot, labels=['No Default', 'Default'], patch_artist=True,
                   boxprops=dict(facecolor='lightblue', alpha=0.7),
                   medianprops=dict(color='red', linewidth=2))
        ax2.set_ylabel('Predicted Default Probability', fontsize=12)
        ax2.set_title('Risk Score Distribution by Actual Class', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Risk distribution plot saved to {save_path}")
        
        plt.show()
    
    def assign_risk_grades(self, y_pred_proba):
        """Assign risk grades based on predicted probabilities"""
        logger.info("Assigning risk grades...")
        
        risk_grades = []
        for prob in y_pred_proba:
            if prob < config.RISK_GRADES['A']['threshold']:
                risk_grades.append('A')
            elif prob < config.RISK_GRADES['B']['threshold']:
                risk_grades.append('B')
            elif prob < config.RISK_GRADES['C']['threshold']:
                risk_grades.append('C')
            else:
                risk_grades.append('D')
        
        return np.array(risk_grades)
    
    def plot_risk_grade_distribution(self, risk_grades, y_true=None, save_path=None):
        """Plot distribution of risk grades"""
        logger.info("Plotting risk grade distribution...")
        
        fig, axes = plt.subplots(1, 2 if y_true is not None else 1, figsize=(14, 6))
        
        if y_true is None:
            axes = [axes]
        
        # Overall distribution
        grade_counts = pd.Series(risk_grades).value_counts().sort_index()
        colors = ['green', 'yellow', 'orange', 'red']
        axes[0].bar(grade_counts.index, grade_counts.values, color=colors[:len(grade_counts)])
        axes[0].set_xlabel('Risk Grade', fontsize=12)
        axes[0].set_ylabel('Number of Loans', fontsize=12)
        axes[0].set_title('Overall Risk Grade Distribution', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # Add percentages
        total = len(risk_grades)
        for i, (grade, count) in enumerate(grade_counts.items()):
            percentage = count / total * 100
            axes[0].text(i, count, f'{count}\n({percentage:.1f}%)', 
                        ha='center', va='bottom', fontsize=10)
        
        # Distribution by actual class
        if y_true is not None:
            grade_df = pd.DataFrame({
                'Risk Grade': risk_grades,
                'Actual': y_true
            })
            
            cross_tab = pd.crosstab(grade_df['Risk Grade'], grade_df['Actual'], normalize='index') * 100
            cross_tab.plot(kind='bar', stacked=True, ax=axes[1], 
                          color=['green', 'red'], alpha=0.7)
            axes[1].set_xlabel('Risk Grade', fontsize=12)
            axes[1].set_ylabel('Percentage (%)', fontsize=12)
            axes[1].set_title('Default Rate by Risk Grade', fontsize=14, fontweight='bold')
            axes[1].legend(['No Default', 'Default'], fontsize=10)
            axes[1].grid(True, alpha=0.3, axis='y')
            axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Risk grade distribution plot saved to {save_path}")
        
        plt.show()
    
    def generate_interpretation_report(self, X_test, y_test, y_pred_proba, output_dir=None):
        """Generate comprehensive interpretation report"""
        logger.info("Generating interpretation report...")
        
        if output_dir is None:
            output_dir = Path(config.PLOTS_DIR)
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate all plots
        y_pred = (y_pred_proba >= 0.5).astype(int)
        
        self.plot_feature_importance(
            X_test, 
            save_path=output_dir / 'feature_importance.png'
        )
        
        self.plot_roc_curve(
            y_test, y_pred_proba,
            save_path=output_dir / 'roc_curve.png'
        )
        
        self.plot_precision_recall_curve(
            y_test, y_pred_proba,
            save_path=output_dir / 'pr_curve.png'
        )
        
        self.plot_confusion_matrix(
            y_test, y_pred,
            save_path=output_dir / 'confusion_matrix.png'
        )
        
        optimal_threshold, _ = self.plot_threshold_analysis(
            y_test, y_pred_proba,
            save_path=output_dir / 'threshold_analysis.png'
        )
        
        self.plot_risk_distribution(
            y_pred_proba, y_test,
            save_path=output_dir / 'risk_distribution.png'
        )
        
        # Risk grades
        risk_grades = self.assign_risk_grades(y_pred_proba)
        self.plot_risk_grade_distribution(
            risk_grades, y_test,
            save_path=output_dir / 'risk_grade_distribution.png'
        )
        
        # SHAP analysis (sample for efficiency)
        sample_size = min(1000, len(X_test))
        X_sample = X_test.sample(n=sample_size, random_state=config.RANDOM_STATE)
        
        self.plot_shap_summary(
            X_sample,
            save_path=output_dir / 'shap_summary.png'
        )
        
        logger.info(f"Interpretation report saved to {output_dir}")
        
        return optimal_threshold


if __name__ == "__main__":
    # Test interpretation
    from data_loader import load_and_prepare_data
    from feature_engineering import engineer_features
    from model_trainer import CreditRiskModelTrainer
    
    # Load and prepare data
    X_train, X_val, X_test, y_train, y_val, y_test, loader = load_and_prepare_data(
        use_real_data=False, sample_frac=0.1
    )
    
    X_train_eng, X_val_eng, X_test_eng, engineer, selected = engineer_features(
        X_train, X_val, X_test, y_train, select_features=True, n_features=30
    )
    
    # Train model
    trainer = CreditRiskModelTrainer()
    models, results = trainer.train_all_models(
        X_train_eng, y_train, X_val_eng, y_val,
        resampling_strategy='smote'
    )
    
    best_model, best_name = trainer.select_best_model()
    
    # Get predictions
    y_pred_proba = best_model.predict_proba(X_test_eng)[:, 1]
    
    # Create interpreter
    interpreter = ModelInterpreter(best_model, X_train_eng)
    
    # Generate report
    optimal_threshold = interpreter.generate_interpretation_report(
        X_test_eng, y_test, y_pred_proba
    )
    
    print(f"\n=== Interpretation Complete ===")
    print(f"Optimal threshold: {optimal_threshold:.4f}")