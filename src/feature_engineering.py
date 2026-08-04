import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from src.utils import haversine, SafeLabelEncoder

FINAL_FEATURE_COLS = [
    'amt', 'age', 'trans_hour', 'trans_day_of_week', 'trans_month',
    'gender_encoded', 'category_encoded', 'state_encoded',
    'is_night', 'is_weekend', 'log_amt', 'amt_per_age', 'category_risk_score'
]

def fit_label_encoders(df, cat_cols=['gender', 'category', 'state', 'job', 'merchant']):
    """
    Fits standard LabelEncoders on training dataset and returns SafeLabelEncoder dictionary.
    """
    encoders = {}
    for col in cat_cols:
        if col in df.columns:
            le = LabelEncoder()
            le.fit(df[col].astype(str))
            encoders[col] = SafeLabelEncoder(le, default_value=0)
    return encoders

def build_category_risk_map(df):
    """
    Builds a fraud risk map (mean target value per category) from training data.
    Also computes the global default risk score for unseen categories.
    """
    category_fraud_risk = df.groupby('category')['is_fraud'].mean().to_dict()
    global_default_risk = float(df['is_fraud'].mean())
    return {
        'risk_map': category_fraud_risk,
        'global_default': global_default_risk
    }

def engineer_features(df, category_risk_info=None, encoders=None):
    """
    Transforms raw columns into engineered features matching the model training pipeline.
    """
    df = df.copy()

    # Datetime features
    if 'trans_date_trans_time' in df.columns and 'dob' in df.columns:
        df['trans_date_trans_time'] = pd.to_datetime(df['trans_date_trans_time'])
        df['dob'] = pd.to_datetime(df['dob'])
        df['age'] = (df['trans_date_trans_time'] - df['dob']).dt.days // 365
        df['trans_hour'] = df['trans_date_trans_time'].dt.hour
        df['trans_day_of_week'] = df['trans_date_trans_time'].dt.dayofweek
        df['trans_month'] = df['trans_date_trans_time'].dt.month
    
    # Distance
    if all(col in df.columns for col in ['lat', 'long', 'merch_lat', 'merch_long']):
        df['distance_km'] = haversine(df['lat'], df['long'], df['merch_lat'], df['merch_long'])
    else:
        df['distance_km'] = 0.0

    # Categorical Encoding
    if encoders is not None:
        for col, safe_encoder in encoders.items():
            if col in df.columns:
                df[f'{col}_encoded'] = safe_encoder.transform_series(df[col].astype(str))
    
    # Time & Amount Features
    if 'trans_hour' in df.columns:
        df['is_night'] = df['trans_hour'].apply(lambda x: 1 if (x >= 22 or x <= 5) else 0)
    if 'trans_day_of_week' in df.columns:
        df['is_weekend'] = df['trans_day_of_week'].apply(lambda x: 1 if x >= 5 else 0)

    if 'amt' in df.columns:
        df['log_amt'] = np.log1p(df['amt'])
        if 'age' in df.columns:
            df['amt_per_age'] = df['amt'] / (df['age'] + 1)

    # Category Risk Score with Fallback for Unknown Categories
    if category_risk_info is not None and 'category' in df.columns:
        risk_map = category_risk_info.get('risk_map', {})
        global_default = category_risk_info.get('global_default', 0.0058)
        df['category_risk_score'] = df['category'].map(risk_map).fillna(global_default)
    elif 'category_risk_score' not in df.columns:
        df['category_risk_score'] = 0.0058

    return df

def select_final_features(df):
    """
    Selects and orders the 13 final features required for model input.
    """
    for col in FINAL_FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0.0
    return df[FINAL_FEATURE_COLS]
