"""
Flask API for serving the Credit Risk Model.

This API exposes endpoints to predict loan default probability for single
and batch applications. It loads a trained model and all necessary
preprocessing artifacts to ensure consistent data transformation.
"""
from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import logging
import config

# Import the custom classes that are now required for the pipeline
from data_loader import CreditDataLoader
from feature_engineering import CreditFeatureEngineer

app = Flask(__name__)

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Globals for Production Artifacts ---
model = None
data_loader = None
feature_engineer = None


def load_artifacts():
    """
    Load all necessary artifacts for the prediction pipeline.
    This includes the trained model, the data loader (for scaling/encoding),
    and the feature engineer.
    """
    global model, data_loader, feature_engineer
    try:
        model_path = Path(config.MODEL_DIR) / "best_credit_risk_model.pkl"
        model = joblib.load(model_path)

        loader_path = Path(config.MODEL_DIR) / "data_loader.pkl"
        data_loader = CreditDataLoader.load(loader_path)

        engineer_path = Path(config.MODEL_DIR) / "feature_engineer.pkl"
        feature_engineer = CreditFeatureEngineer.load(engineer_path)

        logger.info("✅ All production artifacts loaded successfully.")
        return True
    except FileNotFoundError as e:
        logger.error(f"❌ Artifact not found: {e}. Please run main.py to train and save artifacts.")
        return False
    except Exception as e:
        logger.error(f"❌ An error occurred while loading artifacts: {e}")
        return False


def prediction_pipeline(data: pd.DataFrame) -> np.ndarray:
    """
    Run the full preprocessing and prediction pipeline on raw input data.

    Args:
        data: A pandas DataFrame with raw feature data.

    Returns:
        A numpy array of default probabilities.
    """
    # Step 1: Apply feature engineering (e.g., creating financial ratios)
    # The `feature_engineer` object already knows which features to select.
    df_eng = feature_engineer.transform(data)

    # Step 2: Apply preprocessing (scaling, one-hot encoding)
    # The `data_loader` object has the fitted scaler and encoder.
    df_final = data_loader.transform(df_eng)

    # Step 3: Make prediction
    probabilities = model.predict_proba(df_final)[:, 1]
    return probabilities


def assign_risk_grade(probability: float):
    """Assign risk grade, label, and action based on default probability."""
    if probability < config.RISK_GRADES['A']['threshold']:
        return 'A', config.RISK_GRADES['A']['label'], config.RISK_GRADES['A']['action']
    elif probability < config.RISK_GRADES['B']['threshold']:
        return 'B', config.RISK_GRADES['B']['label'], config.RISK_GRADES['B']['action']
    elif probability < config.RISK_GRADES['C']['threshold']:
        return 'C', config.RISK_GRADES['C']['label'], config.RISK_GRADES['C']['action']
    else:
        return 'D', config.RISK_GRADES['D']['label'], config.RISK_GRADES['D']['action']


# --- API Endpoints ---

@app.route('/')
def home():
    """API home page with endpoint information."""
    return jsonify({
        'message': 'Credit Risk Prediction API',
        'version': '1.0',
        'endpoints': {
            '/predict': 'POST - Predict credit risk for a single loan application.',
            '/batch_predict': 'POST - Batch predictions for multiple applications.',
            '/health': 'GET - Check API health and status of artifacts.'
        }
    })


@app.route('/health')
def health():
    """Health check endpoint to verify that all components are loaded."""
    artifacts_loaded = all(x is not None for x in [model, data_loader, feature_engineer])
    return jsonify({
        'status': 'healthy' if artifacts_loaded else 'degraded',
        'artifacts_loaded': artifacts_loaded,
        'timestamp': pd.Timestamp.now().isoformat()
    })


@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint for predicting a single loan application."""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No input data provided'}), 400

        # Convert single JSON object to DataFrame
        df = pd.DataFrame([data])

        # Use the full prediction pipeline
        probability = prediction_pipeline(df)[0]
        prediction_label = 'Default' if probability >= 0.5 else 'No Default'

        # Get risk grade and other metadata
        grade, label, action = assign_risk_grade(probability)
        expected_loss = probability * config.DEFAULT_COST

        response = {
            'default_probability': float(probability),
            'prediction': prediction_label,
            'risk_grade': grade,
            'risk_label': label,
            'recommended_action': action,
            'expected_loss': round(float(expected_loss), 2),
            'confidence': float(max(probability, 1 - probability))
        }
        return jsonify(response)

    except Exception as e:
        logger.error(f"Error during single prediction: {e}", exc_info=True)
        return jsonify({'error': 'An internal error occurred during prediction.'}), 500


@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Endpoint for predicting a batch of loan applications."""
    try:
        data = request.get_json()
        if not data or 'applications' not in data or not isinstance(data['applications'], list):
            return jsonify({'error': 'Invalid input. Expecting a JSON object with an "applications" list.'}), 400

        applications = data['applications']
        if not applications:
            return jsonify({'error': 'The "applications" list is empty.'}), 400

        df = pd.DataFrame(applications)

        # Use the full prediction pipeline
        probabilities = prediction_pipeline(df)
        predictions = (probabilities >= 0.5).astype(int)

        # Process results for each application
        results = []
        for idx, prob in enumerate(probabilities):
            grade, label, action = assign_risk_grade(prob)
            results.append({
                'application_id': idx,
                'default_probability': float(prob),
                'prediction': 'Default' if predictions[idx] == 1 else 'No Default',
                'risk_grade': grade,
                'risk_label': label,
                'recommended_action': action,
                'expected_loss': round(float(prob * config.DEFAULT_COST), 2)
            })

        # Generate summary statistics for the batch
        summary = {
            'total_applications': len(results),
            'predicted_defaults': int(predictions.sum()),
            'average_default_probability': float(probabilities.mean()),
            'total_expected_loss': round(float((probabilities * config.DEFAULT_COST).sum()), 2),
            'risk_grade_distribution': pd.Series([r['risk_grade'] for r in results]).value_counts().to_dict()
        }

        return jsonify({'predictions': results, 'summary': summary})

    except Exception as e:
        logger.error(f"Error during batch prediction: {e}", exc_info=True)
        return jsonify({'error': 'An internal error occurred during batch prediction.'}), 500


if __name__ == '__main__':
    # Load artifacts when the application starts
    if load_artifacts():
        logger.info("🚀 Starting Credit Risk API server...")
        # IMPORTANT: For production, use a proper WSGI server like Gunicorn or Waitress
        # and ensure debug is set to False.
        app.run(host='0.0.0.0', port=5000, debug=False)
    else:
        logger.error("🚫 API server failed to start due to missing artifacts.")
