import joblib
import os

def load_serialized_assets(models_dir):
    """
    Loads all serialized artifacts required for inference:
    - Random Forest model
    - StandardScaler
    - Safe LabelEncoders
    - Category risk score dictionary & global fallback
    """
    model_path = os.path.join(models_dir, 'random_forest_model.joblib')
    scaler_path = os.path.join(models_dir, 'scaler.joblib')
    encoders_path = os.path.join(models_dir, 'label_encoders.joblib')
    risk_map_path = os.path.join(models_dir, 'category_risk_map.joblib')

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}. Please run train_and_save.py first.")
    
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    encoders = joblib.load(encoders_path)
    category_risk_info = joblib.load(risk_map_path)

    return {
        'model': model,
        'scaler': scaler,
        'encoders': encoders,
        'category_risk_info': category_risk_info
    }
