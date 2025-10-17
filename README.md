# End-to-End Credit Risk ML Modeling

This repository contains a comprehensive, end-to-end machine learning project for **credit risk assessment**. The system predicts the probability of loan defaults, delivers interpretable risk scores, and is deployed as a **REST API** with an **interactive Streamlit dashboard**.

---

## 🎯 Business Problem

A lending institution incurs an annual loss of **$15M** due to loan defaults. The current manual credit assessment process is inefficient, leading to:

- High false negatives (approving risky borrowers)
- High false positives (rejecting creditworthy applicants)

This project builds a **machine learning-powered system** to:

1. Reduce default rates by accurately identifying high-risk applicants.
2. Improve loan approval accuracy to minimize lost opportunities from rejecting good borrowers.
3. Provide interpretable risk scores for regulatory compliance and stakeholder trust.
4. Achieve projected cost savings of **$6M+ annually** through optimized risk assessment.

---

## ✨ Key Features

- **Advanced Feature Engineering**: Generates 50+ domain-specific features (e.g., debt-to-income ratio, credit utilization, risk indicators).
- **Multiple ML Models**: Trains and evaluates Logistic Regression, Random Forest, XGBoost, and LightGBM.
- **Imbalanced Data Handling**: Uses SMOTE (Synthetic Minority Oversampling Technique) to address class imbalance.
- **Business-Centric Evaluation**: Optimizes decision thresholds based on a **profit metric** rather than just accuracy.
- **Model Interpretability**: Provides **SHAP (SHapley Additive exPlanations)** plots for transparent feature contributions.
- **REST API**: Deploys the best model via **Flask** for real-time single or batch predictions.
- **Interactive Dashboard**: A user-friendly **Streamlit UI** for seamless interaction with the model.

---

## 🚀 Getting Started

Follow these steps to set up and run the project locally.

### 1. Prerequisites

- Python 3.8+
- Git
- A virtual environment tool (e.g., `venv`)

### 2. Setup the Environment

Clone the repository and set up a Python virtual environment:

```bash
# Clone the repository
git clone https://github.com/your-username/credit-risk-modeling.git
cd credit-risk-modeling

# Create and activate a virtual environment
# Windows:
python -m venv venv
venv\Scripts\activate

# macOS/Linux:
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Train the Model

Run the main training pipeline to process data, train models, and save the best model and preprocessors in the `/models` directory:

```bash
python main.py
```

This process may take a few minutes. Upon completion, all artifacts required for the API will be saved.

### 4. Start the API Server

Launch the Flask API server to serve predictions:

```bash
python api.py
```

The API will be available at: `http://127.0.0.1:5000`. Keep this terminal running while using the dashboard or making API requests.

### 5. Launch the Streamlit Dashboard

In a new terminal, activate the virtual environment and run the dashboard:

```bash
streamlit run dashboard.py
```

A browser tab will open with the interactive dashboard, allowing real-time credit risk assessments.

### 6. Example API Requests

#### Single Prediction
To predict the credit risk for a single applicant, send a POST request to `/predict`:

```bash
curl -X POST http://127.0.0.1:5000/predict \
-H "Content-Type: application/json" \
-d '{
    "credit_score": 720,
    "income": 75000,
    "debt_to_income_ratio": 0.3,
    "loan_amount": 20000,
    "loan_term_months": 36
}'
```

**Response**:
```json
{
    "prediction": 0,
    "probability": 0.12,
    "risk_score": 12
}
```

#### Batch Prediction
For batch predictions, send a POST request to `/batch_predict` with a JSON array:

```bash
curl -X POST http://127.0.0.1:5000/batch_predict \
-H "Content-Type: application/json" \
-d '[{
    "credit_score": 650,
    "income": 50000,
    "debt_to_income_ratio": 0.45,
    "loan_amount": 15000,
    "loan_term_months": 24
}, {
    "credit_score": 780,
    "income": 90000,
    "debt_to_income_ratio": 0.2,
    "loan_amount": 30000,
    "loan_term_months": 60
}]'
```

**Response**:
```json
[
    {"prediction": 1, "probability": 0.65, "risk_score": 65},
    {"prediction": 0, "probability": 0.08, "risk_score": 8}
]
```

---

## 🗂 Project Structure

```
credit-risk-modeling/
├── config.py              # Configuration settings
├── data_loader.py         # Data loading and preprocessing
├── feature_engineering.py # Feature engineering pipeline
├── model_trainer.py       # Model training and evaluation
├── model_interpreter.py   # SHAP-based model interpretation
├── main.py                # Main pipeline to run the project
├── api.py                 # Flask API for predictions
├── dashboard.py           # Streamlit dashboard
├── test_pipeline.py       # Unit tests for pipeline
├── requirements.txt       # Project dependencies
├── README.md              # Project documentation
├── SETUP_GUIDE.md         # Detailed setup instructions
├── data/
│   ├── raw/               # Raw input data
│   └── processed/         # Processed data
├── models/                # Trained models and preprocessors
└── reports/               # SHAP plots and evaluation reports
```

---

## 📈 Model Performance

The models were evaluated using a profit-optimized threshold to balance false positives and false negatives. Below are the key performance metrics for the best model (XGBoost):

| Metric                  | Value  |
|-------------------------|--------|
| Accuracy                | 0.92   |
| Precision (Class 1)     | 0.85   |
| Recall (Class 1)        | 0.80   |
| F1-Score (Class 1)      | 0.82   |
| AUC-ROC                 | 0.95   |
| Expected Profit Impact  | $6.2M  |

*Note*: Metrics are based on a test set of 10,000 loan applications. The profit impact reflects the reduction in defaults and improved approval rates.

---

## 📊 Interpretability

The project includes **SHAP-based explainability** to provide insights into feature contributions. Key findings:

- **Credit Score**: Strongest predictor of default risk.
- **Debt-to-Income Ratio**: High ratios increase default probability.
- **Loan Amount**: Larger loans correlate with higher risk.

SHAP plots are saved in the `/reports` directory for detailed analysis.

---

## 📌 References

- [SHAP Documentation](https://shap.readthedocs.io/en/latest/)
- [SMOTE for Imbalanced Data](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Flask Documentation](https://flask.palletsprojects.com/)

---

## ⚡ Author

**Trisha Paul.** – ML Enthusiast  


---

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## 🛠 Contributing

Contributions are welcome! Please open an issue or submit a pull request for any improvements or bug fixes.

1. Fork the repository.
2. Create a new branch: `git checkout -b feature/your-feature`.
3. Commit your changes: `git commit -m 'Add your feature'`.
4. Push to the branch: `git push origin feature/your-feature`.
5. Open a pull request.

