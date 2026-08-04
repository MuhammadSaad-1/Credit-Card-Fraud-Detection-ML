import pandas as pd
from src.feature_engineering import engineer_features, select_final_features

def predict_transaction(raw_input_dict, assets):
    """
    Predicts whether a single transaction is fraudulent or legitimate.

    Parameters:
    - raw_input_dict (dict): Raw transaction input values.
    - assets (dict): Dictionary containing loaded 'model', 'scaler', 'encoders', 'category_risk_info'.

    Returns:
    - dict: Result containing prediction (0 or 1), probability score, and human-readable label.
    """
    model = assets['model']
    scaler = assets['scaler']
    encoders = assets['encoders']
    category_risk_info = assets['category_risk_info']

    # Convert single dict into a 1-row DataFrame
    df = pd.DataFrame([raw_input_dict])

    # Apply feature engineering
    df_engineered = engineer_features(df, category_risk_info=category_risk_info, encoders=encoders)
    
    # Select the 13 final features
    X = select_final_features(df_engineered)

    # Standard scale
    X_scaled = scaler.transform(X)

    # Predict
    prediction = int(model.predict(X_scaled)[0])
    probabilities = model.predict_proba(X_scaled)[0]
    fraud_prob = float(probabilities[1])

    label = "Fraudulent" if prediction == 1 else "Legitimate"

    return {
        "prediction": prediction,
        "probability": fraud_prob,
        "label": label,
        "confidence_percentage": round(fraud_prob * 100 if prediction == 1 else (1 - fraud_prob) * 100, 2)
    }
