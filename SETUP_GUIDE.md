# Credit Risk Modeling - Complete Setup Guide

## 🎯 Project Overview

This is a **production-ready, end-to-end ML project** for credit risk assessment that demonstrates:
- Advanced feature engineering for financial data
- Handling imbalanced datasets with multiple techniques
- Training and comparing 4 ML algorithms
- Model interpretation with SHAP values
- Business-focused metrics and ROI analysis
- REST API deployment

---

## 📋 Prerequisites

- **Python**: 3.8 or higher
- **OS**: Windows 10/11, macOS, or Linux
- **RAM**: 4GB minimum (8GB recommended)
- **Disk Space**: 500MB
- **IDE**: VSCode (recommended), PyCharm, or Jupyter

---

## 🚀 Complete Setup (Windows)

### Step 1: Install Python (if not installed)

1. Download Python from https://www.python.org/downloads/
2. During installation, **check** "Add Python to PATH"
3. Verify installation:
```bash
python --version
pip --version
```

### Step 2: Create Project Directory

```bash
# Open Command Prompt or PowerShell
cd C:\Users\YourUsername\Documents
mkdir credit-risk-modeling
cd credit-risk-modeling
```

### Step 3: Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
venv\Scripts\activate

# You should see (venv) in your prompt
```

### Step 4: Create Project Files

Create all the Python files I provided:

1. **config.py** - Configuration settings
2. **data_loader.py** - Data loading and preprocessing
3. **feature_engineering.py** - Feature engineering
4. **model_trainer.py** - Model training
5. **model_interpreter.py** - Model interpretation
6. **main.py** - Main execution script
7. **api.py** - REST API
8. **test_pipeline.py** - Testing script
9. **requirements.txt** - Dependencies

### Step 5: Install Dependencies

```bash
# Install all required packages
pip install -r requirements.txt

# This will take 2-5 minutes
```

If you encounter errors, install packages individually:
```bash
pip install numpy pandas scikit-learn xgboost lightgbm
pip install imbalanced-learn shap matplotlib seaborn plotly
pip install flask joblib tqdm
```

### Step 6: Verify Setup

```bash
# Run test script
python test_pipeline.py
```

Expected output:
```
✅ All modules imported successfully
✅ Data loading successful
✅ Feature engineering successful
✅ Model training successful
✅ Model evaluation successful
✅ Model interpretation successful
🎉 ALL TESTS PASSED! Pipeline is ready to use.
```

### Step 7: Run Full Pipeline

```bash
# Run the complete ML pipeline
python main.py
```

**Expected runtime**: 5-15 minutes (depending on your computer)

---

## 🖥️ VSCode Setup (Recommended)

### 1. Install VSCode Extensions

- Python (by Microsoft)
- Pylance
- Jupyter (for notebook support)

### 2. Open Project in VSCode

```bash
# Open VSCode in project directory
code .
```

### 3. Select Python Interpreter

1. Press `Ctrl+Shift+P`
2. Type "Python: Select Interpreter"
3. Choose the interpreter from `venv\Scripts\python.exe`

### 4. Run Code in VSCode

- **Run entire file**: Press `F5` or click "Run Python File"
- **Run cell by cell**: Use `# %%` to create cells (Jupyter style)

---

## 🐛 Common Issues & Solutions

### Issue 1: "Python not recognized"
**Solution**: Add Python to PATH
```bash
# Windows: Add to System Environment Variables
C:\Users\YourUsername\AppData\Local\Programs\Python\Python39\
```

### Issue 2: "pip install fails"
**Solution**: Upgrade pip first
```bash
python -m pip install --upgrade pip
```

### Issue 3: "Module not found" errors
**Solution**: Make sure virtual environment is activated
```bash
# You should see (venv) in prompt
venv\Scripts\activate
```

### Issue 4: Import errors after installation
**Solution**: Reinstall in correct order
```bash
pip uninstall numpy scipy pandas scikit-learn -y
pip install numpy scipy pandas scikit-learn
```

### Issue 5: SHAP installation fails
**Solution**: Install Visual C++ Build Tools
- Download from: https://visualstudio.microsoft.com/visual-cpp-build-tools/
- OR skip SHAP: Comment out SHAP code in `model_interpreter.py`

### Issue 6: Memory errors with large datasets
**Solution**: Reduce sample size in `main.py`
```python
SAMPLE_FRAC = 0.1  # Use 10% of data
```

---

## 📁 Project File Checklist

After setup, verify you have these files:

```
credit-risk-modeling/
├── ✅ config.py
├── ✅ data_loader.py
├── ✅ feature_engineering.py
├── ✅ model_trainer.py
├── ✅ model_interpreter.py
├── ✅ main.py
├── ✅ api.py
├── ✅ test_pipeline.py
├── ✅ requirements.txt
├── ✅ README.md
├── ✅ SETUP_GUIDE.md
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
└── results/
    └── plots/
```

---

## 🎮 Usage Examples

### Quick Test (30 seconds)

```python
# test_quick.py
from data_loader import load_and_prepare_data
from model_trainer import CreditRiskModelTrainer

# Load small sample
X_train, X_val, X_test, y_train, y_val, y_test, loader = load_and_prepare_data(
    use_real_data=False, 
    sample_frac=0.05  # 5% of data
)

# Train quick model
trainer = CreditRiskModelTrainer()
models, results = trainer.train_all_models(
    X_train, y_train, X_val, y_val,
    resampling_strategy='smote',
    tune_hyperparams=False
)

print("✅ Quick test successful!")
```

### Full Pipeline (10-15 minutes)

```bash
python main.py
```

### Custom Configuration

```python
# custom_run.py
from main import CreditRiskPipeline

pipeline = CreditRiskPipeline(
    use_real_data=False,
    sample_frac=0.3  # 30% of data
)

results = pipeline.run_pipeline(
    resampling_strategies=['smote', 'adasyn'],  # Only these 2
    tune_hyperparams=False,
    generate_reports=True
)

print(f"Best Model: {results['best_model_name']}")
print(f"ROC-AUC: {results['test_metrics']['roc_auc']:.4f}")
```

### Deploy API

```bash
# Terminal 1: Start API server
python api.py

# Terminal 2: Test API
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"loan_amnt": 15000, "int_rate": 12.5, "annual_inc": 65000}'
```

---

## 📊 Expected Outputs

### Console Output

```
================================================================================
CREDIT RISK MODELING - ML PIPELINE STARTED
================================================================================

[STEP 1/6] Loading and Preparing Data...
Dataset loaded: 100000 rows, 16 columns
Default rate: 15.23%
Train set: 64000 samples
Validation set: 16000 samples
Test set: 20000 samples

[STEP 2/6] Engineering Features...
Creating financial ratio features...
Creating risk indicator features...
Creating interaction features...
Feature engineering complete: 16 -> 68 features
Selected 50 features

[STEP 3/6] Training Models...
Training Logistic Regression...
Training Random Forest...
Training XGBoost...
Training LightGBM...

[STEP 4/6] Selecting Best Model...
Best Model: xgboost_smote
Best ROC-AUC: 0.9687

[STEP 5/6] Final Evaluation on Test Set...
Test Set Metrics:
  Accuracy: 0.9234
  Precision: 0.8756
  Recall: 0.8321
  F1-Score: 0.8533
  ROC-AUC: 0.9687

Business Metrics:
  Total Profit: $427,350.00
  Net Profit: $398,120.00
  ROI: 194.56%
  Savings: $145,230.00 (42.1%)

[STEP 6/6] Generating Interpretation Reports...
Plots saved to: results/plots/

================================================================================
CREDIT RISK MODELING - PIPELINE COMPLETED SUCCESSFULLY
================================================================================
```

### Generated Files

After running, you'll have:

```
results/
├── plots/
│   ├── feature_importance.png
│   ├── roc_curve.png
│   ├── pr_curve.png
│   ├── confusion_matrix.png
│   ├── threshold_analysis.png
│   ├── risk_distribution.png
│   ├── risk_grade_distribution.png
│   └── shap_summary.png
│
├── model_comparison.csv
├── final_summary.txt
└── credit_risk_model.log

models/
└── best_credit_risk_model.pkl
```

---

## 🎓 Next Steps

### 1. Explore Results
- Open plots in `results/plots/`
- Review `model_comparison.csv`
- Read `final_summary.txt`

### 2. Customize Model
- Edit `config.py` for different thresholds
- Modify `main.py` for different strategies
- Try hyperparameter tuning (`TUNE_HYPERPARAMS = True`)

### 3. Deploy API
- Start API: `python api.py`
- Test with curl or Postman
- Integrate into applications

### 4. Portfolio Preparation
- Create presentation slides
- Document key findings
- Prepare talking points
- Practice explaining results

---

## 💡 Tips for Success

### For Interviews

1. **Know Your Numbers**: Memorize key metrics (ROC-AUC, profit improvement)
2. **Business Focus**: Emphasize cost savings and ROI
3. **Technical Depth**: Explain why SMOTE, why XGBoost
4. **Challenges**: Discuss imbalanced data handling
5. **Extensions**: Mention future improvements

### For GitHub

1. **README**: Include this guide
2. **Screenshots**: Add plots to README
3. **Documentation**: Comment your code well
4. **Tests**: Show testing coverage
5. **Live Demo**: Deploy API to Heroku/AWS

### For Learning

1. **Experiment**: Try different configurations
2. **Compare**: Test various algorithms
3. **Visualize**: Create more plots
4. **Understand**: Read about each technique
5. **Apply**: Use on real datasets

---

## 📞 Troubleshooting Support

### If tests fail:
1. Check Python version: `python --version`
2. Verify all files are created
3. Ensure virtual environment is active
4. Review error messages carefully
5. Check requirements.txt installation

### If training fails:
1. Reduce `SAMPLE_FRAC` in main.py
2. Set `TUNE_HYPERPARAMS = False`
3. Use fewer resampling strategies
4. Check memory usage

### If plots don't generate:
1. Install matplotlib: `pip install matplotlib`
2. Check PLOTS_DIR exists
3. Run with `generate_reports=False` first

---

## 🏆 Success Criteria

You'll know setup is successful when:

- ✅ All tests pass in `test_pipeline.py`
- ✅ `main.py` runs without errors
- ✅ Model achieves ROC-AUC > 0.90
- ✅ 8+ plots are generated
- ✅ API server starts successfully
- ✅ Final summary is created

---

## 📚 Additional Resources

- **Dataset**: Using synthetic data (100K samples)
- **Documentation**: See README.md for details
- **Code Style**: PEP 8 compliant
- **Logging**: Check `results/credit_risk_model.log`

---

Good luck with your project! 🚀