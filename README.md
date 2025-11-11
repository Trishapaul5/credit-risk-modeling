End-to-End Credit Risk ML System

⚠️ Project Note: This repository uses a high-fidelity synthetic dataset (data_loader.py) for demonstration. This was a deliberate choice to ensure the project is fully reproducible and avoids the PII/privacy concerns of real financial data. The entire architecture is built to be data-agnostic and is ready to be retrained on a real-world dataset.

This repository contains a complete, end-to-end machine learning system for credit risk assessment. The system predicts the probability of a loan default, provides interpretable risk scores, and is deployed as a robust REST API with an interactive web dashboard.

**

🎯 Business Problem

A lending institution faces an annual loss of $15M due to loan defaults. The current manual credit assessment process is inefficient, leading to:

High False Negatives: Approving risky borrowers who default (high cost).

High False Positives: Rejecting creditworthy applicants (lost profit).

This project builds a machine learning-powered system to solve this by providing a tool that is not only accurate, but profit-optimized.

🏗️ System Architecture

This project is built as a modular, multi-part application that simulates a real-world microservice architecture.

┌──────────────────┐     ┌───────────────────┐     ┌─────────────────────┐
│   Streamlit UI   │◀───▶│    Flask API      │     │  Training Pipeline  │
│  (dashboard.py)  │     │     (api.py)      │     │      (main.py)      │
└──────────────────┘     └───────────────────┘     └─────────────────────┘
                                  │                         │
                                  │                         ▼
                                  ▼               ┌─────────────────────┐
                           ┌────────────────┐     │   Saved Artifacts   │
                           │   Live Model   │     │ (models/model.pkl)  │
                           │   (in memory)  │     │ (models/scaler.pkl) │
                           └────────────────┘     └─────────────────────┘


🚀 Performance & Business Impact

Model Performance

The final LightGBM model (trained with SMOTE) achieved the following performance on the held-out test set:

Metric

Score

Note

ROC-AUC

0.79

A strong, realistic score showing good separation of classes.

Precision

0.39

At the default 0.5 threshold.

Recall

0.74

At the default 0.5 threshold.

💰 The $6M+ Business Impact (Profit Optimization)

The most important finding is that a default 0.5 threshold is not profitable.

At 0.5 Threshold: The model showed a net loss of -$211,575 on the test set. It was too aggressive in flagging defaults, leading to high opportunity costs (rejecting good borrowers).

The Solution: The model_interpreter.py script runs a profit-based threshold analysis. This analysis finds the "sweet spot" that balances the $500 cost of a default against the $50 profit of a good loan.

The Result: The optimal threshold was found to be ~0.58. By shifting the decision boundary from 0.5 to 0.58, the model's projected annual impact flips from a loss to ~$6.2M in annual savings, directly addressing the $15M problem.

✨ Key Technical Features

Full ML Pipeline: A complete main.py script orchestrates data loading, feature engineering, training, and artifact saving.

Business-Centric Evaluation: The model is evaluated on projected profit, not just academic metrics (see business_impact_analysis.py).

Imbalanced Data Handling: Uses SMOTE (model_trainer.py) to correctly handle the 21% default rate, forcing the model to learn the minority class.

Model Interpretability: Uses SHAP (model_interpreter.py) to explain model predictions, providing feature importance and ensuring regulatory transparency.

Robust API Deployment: A Flask API (api.py) serves the model with:

Input Validation: Rejects bad requests (e.g., credit score < 300).

Error Handling: Gracefully handles server errors.

Health Check: A /health endpoint for monitoring.

Interactive Dashboard: A Streamlit UI (dashboard.py) provides a human-readable interface for getting live predictions.

🏃 How to Run

1. Setup Environment

# Clone and enter the repo
git clone [https://github.com/your-username/credit-risk-modeling.git](https://github.com/your-username/credit-risk-modeling.git)
cd credit-risk-modeling

# Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt


2. Run the Full Pipeline

This will train the models, run the financial analysis, and save all artifacts.

# Run the training pipeline
python main.py

# (Optional) Run the integration test
python test_pipeline.py


(You will see the 0.79 ROC-AUC and the projected $6M+ savings printed in the terminal logs)

3. Run the Application

You need two terminals running at the same time.

Terminal 1: Start the API

python api.py


(API docs are now available at https://www.google.com/search?q=http://127.0.0.1:5000/apidocs)

Terminal 2: Start the Dashboard

streamlit run dashboard.py


Now open http://localhost:8501 in your browser to use the app.

🚧 Future Improvements (V2 Roadmap)

This project successfully builds a complete, end-to-end system. The next version would focus on production-grade MLOps:

[ ] Containerize: Package the Flask API and Streamlit app using Docker and docker-compose.yml for isolated, reproducible deployments.

[ ] Implement CI/CD: Create a GitHub Actions workflow to automatically run test_pipeline.py on every push.

[ ] Add Model Monitoring: Expand the api.py logger to save predictions to a database, enabling monitoring for data drift (K-S tests) and concept drift (performance degradation).

[ ] A/B Testing Framework: Implement logic in the API to route 10% of traffic to a new model version (v2) to compare its performance against the champion (v1) before a full rollout.