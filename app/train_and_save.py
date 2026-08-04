import os
import sys
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.preprocessing import load_data, preprocess_data
from src.feature_engineering import (
    fit_label_encoders, build_category_risk_map, engineer_features, select_final_features
)

def train_and_save_model():
    print("=" * 60)
    print("Credit Card Fraud Detection - Model Training & Serialization")
    print("=" * 60)

    # 1. Resolve Dataset Path
    dataset_path = PROJECT_ROOT / "Dataset" / "fraudTrain.csv" / "fraudTrain.csv"
    if not dataset_path.exists():
        # Fallback search inside Dataset directory
        dataset_dir = PROJECT_ROOT / "Dataset"
        csv_files = list(dataset_dir.glob("**/*.csv"))
        if csv_files:
            dataset_path = csv_files[0]
            print(f"Found dataset file: {dataset_path}")
        else:
            raise FileNotFoundError(f"Could not find fraudTrain.csv inside {dataset_dir}")
    else:
        print(f"Loading dataset from: {dataset_path}")

    # 2. Load and Preprocess Data
    df = load_data(str(dataset_path))
    print(f"Dataset loaded. Initial shape: {df.shape}")

    df = preprocess_data(df)
    print(f"Shape after duplicate removal & datetime parsing: {df.shape}")

    # 3. Fit Encoders & Risk Map from raw training data
    print("Fitting encoders and building category risk map...")
    encoders = fit_label_encoders(df)
    category_risk_info = build_category_risk_map(df)

    # 4. Feature Engineering
    print("Engineering features...")
    df_eng = engineer_features(df, category_risk_info=category_risk_info, encoders=encoders)
    
    # Candidate feature matrix & target
    X_eng = select_final_features(df_eng)
    y_eng = df['is_fraud']

    # 5. Balancing Classes (RandomUnderSampler + SMOTE-Tomek)
    print("Balancing class distribution...")
    rus = RandomUnderSampler(sampling_strategy={0: 100000}, random_state=42)
    X_rus, y_rus = rus.fit_resample(X_eng, y_eng)

    smote_tomek = SMOTETomek(random_state=42)
    X_balanced, y_balanced = smote_tomek.fit_resample(X_rus, y_rus)
    print(f"Balanced dataset shape: {X_balanced.shape}")
    print("Class distribution after balancing:")
    print(pd.Series(y_balanced).value_counts())

    # 6. Train-Test Split & Scaling
    print("Performing 80-20 Train-Test Split and Standard Scaling...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_balanced, y_balanced, test_size=0.2, random_state=42, stratify=y_balanced
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # 7. Model Training (Random Forest)
    print("Training Random Forest Classifier (n_estimators=100, max_depth=15)...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train_scaled, y_train)

    train_acc = rf_model.score(X_train_scaled, y_train)
    print(f"Model Training Accuracy: {train_acc * 100:.2f}%")

    # 8. Save Model Artifacts
    models_dir = PROJECT_ROOT / "models"
    os.makedirs(models_dir, exist_ok=True)

    print(f"Saving serialized artifacts to: {models_dir}")
    joblib.dump(rf_model, models_dir / "random_forest_model.joblib")
    joblib.dump(scaler, models_dir / "scaler.joblib")
    joblib.dump(encoders, models_dir / "label_encoders.joblib")
    joblib.dump(category_risk_info, models_dir / "category_risk_map.joblib")

    print("Serialization completed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    train_and_save_model()
